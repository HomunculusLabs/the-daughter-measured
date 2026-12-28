"""Run first with dpy. No Daughter import, no choice based on Daughter scores."""
import sys
sys.dont_write_bytecode = True
import csv
import os
import json
import subprocess
import itertools
from datetime import datetime
from pathlib import Path
from design import (sha, HERE, WEIGHTS, LM, LMPIN, BANK, ALL, NOUN, FRAME,
                    KEYS, SUBJ, words)

FILES = ['PREREG.md','readings.md','fluency.cc','design.py','screen.py']
LOCK = '4160bb63f08764c5d3f27b7e600ed9aa558c49a5a158fea972755569d15dc905'

def run(args, lines):
    return subprocess.run(args, text=True, input='\n'.join(lines)+'\n',
                          check=True, capture_output=False, stdout=subprocess.PIPE).stdout.splitlines()

def main():
    os.environ['TMPDIR'] = str(HERE)
    print('D150 BEFORE Daughter: independent static Mandarin fluency screen',datetime.now().astimezone().isoformat())
    assert sha('PREREG.md')==LOCK and sha(LM)==LMPIN
    print('PREREG.md',LOCK,'LM',LM,LMPIN,'libIMECore',sha('/usr/lib/libIMECore.so'))
    print('LibIME: maximize word-score sum; 1-2 char words only, sentence start, no EOS.')
    print('Check intact intended question > reversed predicate AND broken time; aggregate 9/12 + 1/3 each cue, every frame. Unique subjects here 你他她; 妳 -> 你 here only.')
    vocab=set(json.loads((WEIGHTS/'config.json').read_text())['vocab'])-{'＊'}
    rows=[]
    for v,f,s,k in itertools.product(ALL+NOUN,FRAME,SUBJ,KEYS):
        start,time,tail=words(f,v,s,k)
        end=tail[2:]+('呢' if k=='W' else '嗎')
        original=start+time+v+end
        if v in ALL: assert set(original+'~呢嗎') <= vocab,original
        rev=start+time+v[::-1]+end
        cut=start+time[0]+v[0]+time[1]+v[1]+end
        assert len({original,rev,cut})==3 and sorted(original)==sorted(rev)==sorted(cut)
        rows.append((v,f,s,k,original,rev,cut))
    chars=sorted(set(''.join(''.join(r[4:]) for r in rows)))
    simp=run(['opencc','-c','t2s.json'],chars)
    assert len(simp)==len(chars) and all(len(ch)==1 for ch in simp)
    mapping=dict(zip(chars,simp)); mapping['妳']='你'
    print('OpenCC t2s per-char mapping + subject fold:',' '.join(c+'>'+j for c,j in mapping.items() if c!=j))
    assert len({mapping[c] for c in SUBJ})==3
    conv=str.maketrans(mapping)
    unique=sorted(set(q.translate(conv) for r in rows for q in r[4:]))
    out=Path('d150fluency').resolve()
    subprocess.run(['g++','-O1','-std=c++20','-I/usr/include/LibIME','-I/usr/include/Fcitx5/Utils',
                    'fluency.cc','-lIMECore','-lFcitx5Utils','-o',str(out)],check=True)
    try:
        resp=run([str(out)],unique)
    finally:
        out.unlink(missing_ok=True)
    assert len(resp)==len(unique)
    scored={}
    for t,line in zip(unique,resp):
        q,x,p=line.split('\t')
        assert t==q==p.replace('/','') and all(1<=len(piece)<=2 for piece in p.split('/'))
        scored[q]=(float(x),p)
    print('Unique strings with judge path, including foils and noun challenges:',len(scored))
    win={}
    with open('fluency.tsv','w',encoding='utf-8') as fp:
        w=csv.writer(fp,delimiter='\t',lineterminator='\n')
        w.writerow(['bank','predicate','frame','subject','cue','intact','reversed','split','simple_intact','simple_reversed','simple_split','score','rev_score','split_score','segmentation','rev_seg','split_seg','both_win','counted'])
        for v,f,s,k,t,r,c in rows:
            arm=next((b for b in BANK if v in BANK[b]),'noun')
            texts=[a.translate(conv) for a in (t,r,c)]
            scores,paths=zip(*(scored[text] for text in texts))
            both=scores[0]-max(scores[1:])>1e-6
            win[v,f,s,k]=int(both)
            if s=='妳': assert win[v,f,'你',k]==int(both)
            w.writerow([arm,v,f,s,k,t,r,c,*texts,*scores,*paths,int(both),int(s!='妳')])
    accepted={}
    for arm,vs in [*BANK.items(),('noun',NOUN)]:
        keep=[]
        for v in vs:
            passframes=[]; desc=[]
            for f in FRAME:
                n=[sum(win[v,f,s,k] for s in '你他她') for k in KEYS]
                passed=sum(n)>=9 and min(n)>=1
                passframes.append(passed)
                desc.append(f'{f}:{sum(n)}/12({"".join(map(str,n))})')
            print('SCREEN',arm,v,*desc,'QUALIFIES' if all(passframes) else 'FAIL')
            if all(passframes): keep.append(v)
        print(f'QUALIFY {arm}: {len(keep)}/{len(vs)}',*keep)
        if arm!='noun': accepted[arm]=keep[:12]
    elig=[v for vs in accepted.values() for v in vs]
    selected=[(v,f,s,k) for v,f,s,k in win if v in elig and s!='妳']
    print('Selected fluency wins (unique subject spellings for judge):',f'{sum(win[x] for x in selected)}/{len(selected)}')
    print('SUMMARY predicate screens: proposed',len(ALL),'selected',len(elig),'distinct planned question strings before fold',len(ALL)*len(FRAME)*len(SUBJ)*len(KEYS))
    print('LOCKED bank sizes:',*(f'{b}={len(vs)}' for b,vs in accepted.items()),'minimum met',min(map(len,accepted.values()))>=8)
    for b,vs in accepted.items(): print('LOCKED',b,*vs)
    digests={f:sha(f) for f in FILES+['fluency.tsv']}
    Path('locked.json').write_text(json.dumps({'accepted':accepted,'files':digests,'judge':LMPIN},indent=2,ensure_ascii=False)+'\n')
    for f,h in digests.items(): print('SHA',f,h)
    print('SHA locked.json',sha('locked.json'))
    print('Independent local fluency decisions made before any Daughter measurement; not human speaker judgments.')

if __name__=='__main__': main()
