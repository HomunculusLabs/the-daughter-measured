"""Rebuild the full screen from the preregistered banks; use a local executable only."""
import csv, hashlib, json, os, subprocess, re
from pathlib import Path
from itertools import product
from collections import defaultdict
from datetime import datetime
source=Path('../20261227-burn-D150')
anchor=Path('../20261225-burn-D99')
weights=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(name): return (source/name).read_text()
def index(name,cols):
    out={}
    with (source/name).open() as fh:
        for row in csv.DictReader(fh,delimiter='\t'):
            key=tuple(row[k] for k in cols.split())
            assert key not in out, key
            out[key]=row
    return out
pre=read('PREREG.md')
output=read('output.txt')
def after(a,b): return pre.split(a,1)[1].split(b,1)[0].strip()
banks={b:after('- '+b+': ','\n').split() for b in 'AH'}
nouns=after('nominal tails ',' (judge only').split()
vs=sum(banks.values(),[])
owner={v:b for b,values in banks.items() for v in values}
owner.update(dict.fromkeys(nouns,'noun'))
subjects='你妳他她'
# order for the verifier is baseline, nearby, demonstrative, wh.
keys='BCNW'
cues={'D':('今天','明天','那天','哪天'),'F':('今天','昨天','那天','哪天'),'Y':('今年','去年','那年','哪年')}
def build(v,f,s,k):
    cue=cues[f][keys.index(k)]
    return '~'+s+(cue+v if f=='D' else '是'+cue+v+'的')
old='聽歌 寫詩 看花 念字 開門 買酒 穿衣 點燈'.split()
def chain():
    print('D150-v same-model audit; own design generators, local judge and stock forward. No source-run imports.')
    print('Verifier prereg SHA256',sha('PREREG.md'))
    assert sha('PREREG.md')=='f4a3262eab4f2d66bff494dfe53e4b838f95f7cce74ab629f63d045b1918494b'
    print('START SHA256',sha(weights))
    assert sha(weights)==expected
    files={p.name:sha(p) for p in source.iterdir()}
    assert files['PREREG.md']=='4160bb63f08764c5d3f27b7e600ed9aa558c49a5a158fea972755569d15dc905'
    for f,h in files.items():
        if f in ['brief.md','output.txt']: assert h in read('checks.txt')
        elif f not in ['check_receipts.py','checks.txt','screen.txt','lexcheck.txt','index_line.txt','followups.json']: assert h in output, f
    for item in ['screen.txt','lexcheck.txt']: assert read(item).strip() in output
    for name,val in json.loads(read('locked.json'))['files'].items(): assert files[name]==val
    for text,destination in [(pre.partition('\n## Implementation log')[0],pre),(output.partition('=== ARITHMETIC REPLAY')[0],read('POSTHOC.md'))]:
        h=hashlib.sha256(text.encode()).hexdigest(); assert h in destination; print('Pre-addition digest OK',h)
    order=['readings.md','PREREG.md','fluency.tsv','locked.json','SUPPLEMENT.md','lexical.tsv','analyze.py','scores.tsv','POSTHOC.md','output.txt','brief.md','checks.txt']
    # Timestamp consistency only, not proof of remote chronological priority.
    print('Receipt sequence', ' '.join(f+':'+datetime.fromtimestamp((source/f).stat().st_mtime).astimezone().isoformat() for f in order))
    times=[(source/f).stat().st_mtime_ns for f in order]
    assert times==sorted(times)
    print('D150 PREREG',files['PREREG.md'],'lock',files['locked.json'],'scores.tsv',files['scores.tsv'])
    print('D150 output.txt',files['output.txt'],'brief.md',files['brief.md'])
    assert len({v[0] for v in vs})==len(vs)==28 and len(set(owner))==36
    assert all(len(v)==2 and '- '+v+':' in read('readings.md') for v in vs)
    a=(anchor/'PREREG.md').read_text(); orderverbs='寄信 買花 留酒 帶水 念詩 寫字 唱曲 點燈'
    assert ' '.join(old) in a and orderverbs in a and not set(vs).intersection(old+orderverbs.split())
    assert not (anchor.with_name(anchor.name+'-v')/'brief.md').exists()
    print('Distinct initial characters, no D99 predicate reuse, all prescore contextual readings present.')
    return files

def screen():
    lm='/usr/lib/libime/zh_CN.lm'; dic=Path('/usr/share/opencc/jieba_dict/jieba.dict.utf8')
    lock=json.loads(read('locked.json'))
    assert sha(lm)==lock['judge'] and sha(lm) in pre and sha(dic) in output and sha('/usr/lib/libIMECore.so') in output
    print('Judge and lexical data verified:',sha(lm),sha(dic))
    rows=index('fluency.tsv','predicate frame subject cue'); n=len(rows)
    assert set(rows)==set(product(owner,cues,subjects,keys))
    chars=sorted(set('嗎呢'+''.join(build(*x)[1:] for x in rows)))
    cin='\n'.join(chars)+'\n'
    mapping=subprocess.check_output(['opencc','-c','t2s.json'],input=cin,text=True).splitlines()
    conv=dict(zip(chars,mapping,strict=True)); conv['妳']='你'
    simp=lambda x: ''.join(conv[c] for c in x)
    seqs={}
    for (v,f,s,k),r in rows.items():
        assert r['bank']==owner[v] and int(r['counted'])==(s!='妳')
        good=build(v,f,s,k)[1:]+('呢' if k=='W' else '嗎')
        j=3 if f=='D' else 4
        def swap(i): return good[:i]+good[i+1]+good[i]+good[i+2:]
        txt=[good,swap(j),swap(j-1)]
        assert len(set(txt))==3
        for i,(which,seg,score) in enumerate(zip(('intact','reversed','split'),('segmentation','rev_seg','split_seg'),('score','rev_score','split_score'))):
            path=r[seg]; item=simp(txt[i]); val=float(r[score]); assert txt[i]==r[which] and item==r['simple_'+which]==path.replace('/','')
            assert all(1<=len(t)<=2 for t in path.split('/')) and seqs.setdefault(item,(path,val))==(path,val)
    # pkg-config need not contain a .pc for libIME. Link the installed system library directly.
    exe=Path('judge.bin').absolute()
    try:
        subprocess.run(['g++','-std=c++20','-O1','-I/usr/include/Fcitx5/Utils','-I/usr/include/LibIME','judge.cc','-o',str(exe),'-lIMECore','-lFcitx5Utils'],env=dict(os.environ,TMPDIR=str(Path.cwd())),check=True)
        res=subprocess.check_output([str(exe)],text=True,input=''.join(path+'\n' for path,val in seqs.values()))
    finally:
        exe.unlink(missing_ok=True)
    vals={item:float(x) for item,x in map(str.split,res.splitlines())}
    assert vals.keys()==seqs.keys()
    worst=max(abs(vals[t]-seqs[t][1]) for t in seqs); assert worst<1e-9
    wins={}
    for z,r in rows.items():
        a,b,c=[vals[r['simple_'+f]] for f in ['intact','reversed','split']]
        wins[z]=a>max(b,c)+1e-6
        assert int(r['both_win'])==wins[z]
    def keep(v):
        ok=True; receipt=[]
        for f in cues:
            totals=[sum(wins[v,f,s,k] for s in '你他她') for k in 'WBCN']
            ok &= min(totals)>0 and sum(totals)>=9
            receipt.append(f'{f}:{sum(totals)}/12('+''.join(map(str,totals))+')')
        assert ' '.join(['SCREEN',owner[v],v]+receipt+['QUALIFIES' if ok else 'FAIL']) in output
        return ok
    good={b:list(filter(keep,bank))[:12] for b,bank in banks.items()}; noun_ok=list(filter(keep,nouns))
    assert good==lock['accepted'] and min(map(len,good.values()))>=8
    choice=sum(good.values(),[]); main=[x for x in wins if x[0] in choice and x[2]!='妳']
    print('Independent mask search:',len(vals),'distinct static LM maxima and original best paths verified; max score rounding error',worst,'fluency.tsv',n,'rows checked')
    print('Predicates retained',len(choice),'of',len(vs), 'A',len(good['A']),'H',len(good['H']),good,'wins after folding 妳→你',f'{sum(wins[x] for x in main)}/{len(main)}','misses', [build(*x) for x in main if not wins[x]])
    print('Adversarial nouns',f'{len(noun_ok)}/{len(nouns)}','pass:',*noun_ok,'=> not an acceptability or slot certificate.')
    lex=index('lexical.tsv','item'); assert set(lex)=={(v,) for v in owner}
    needed={simp(v)[:length] for v in owner for length in (1,2)}; tags=defaultdict(set)
    with dic.open() as fh:
        for line in fh:
            parts=line.strip().split()
            if len(parts)==3 and parts[0] in needed: tags[parts[0]].add(parts[2])
    exact=[]
    for (v,),r in lex.items():
        y=simp(v); assert y==r['simplified']
        for token,tagcol,verbcol in [(y,'tag','exact_verb'),(y[0],'initial_tag','initial_verb')]:
            assert r[tagcol]==(','.join(sorted(tags[token])) or '-')
            isverb=any(w.startswith('v') for w in tags[token]); assert isverb==int(r[verbcol])
            if len(token)==2 and isverb and v in choice: exact.append(v)
    print('Jieba POS rows checked',len(lex),'accepted exact verbs',len(exact),*exact)
    return good,exact
