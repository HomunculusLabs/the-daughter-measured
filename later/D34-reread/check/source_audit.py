"""Digest checks, then reconstruct the join from poem identities, not from labels or the file being tested."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from datetime import datetime
from collections import Counter
from dataclasses import dataclass
from itertools import product
import csv, hashlib, json, re
import torch

work=Path(__file__).resolve().parent
assert Path.cwd()==work
old=work.parent/'20261224-wave4-D34'
new=work.parent/'20261225-burn-D34-reread'
weight=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
wt='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
pr='c1469aa0c82a625762c0acc1f0dc916e33fd1ecebd17b8147662ca1dcfb3da86'
readers=['Opus','Astra']; arms=['ON','CUT']

def digest(b): return hashlib.sha256(b).hexdigest()
def file(f): return digest(f.read_bytes())
def read(f): return f.read_text(encoding='utf-8')
def get(f): return json.loads(read(f))

def seals():
    report=read(new/'output.txt'); initial=read(new/'output-first.txt'); notes=read(new/'NOTES.md')
    make,marks,guesses=[get(new/(name+'.lock')) for name in ('make','grades','guesses')]
    assert wt==file(weight)==make['weights'] and report.count(wt)==2
    assert file(new/'PREREG.md')==pr==make['prereg']
    print('PREREG.md verification',file(work/'PREREG.md'),'reread',pr)
    print('Weights before audit',wt)
    assert file(new/'blind.py')==make['blind_code'] and file(new/'book.txt')==make['book_sha256'] and file(new/'key.json')==make['key_sha256']
    assert make['pairs']==marks['pairs']==guesses['guesses']==180 and marks['marks']==360
    assert marks['previous']==file(new/'make.lock') and guesses['previous']==file(new/'grades.lock')
    assert file(new/'guesses.txt')==guesses['guesses_sha256']
    assert set(marks['files'])=={f'read{i:03d}.txt' for i in range(1,181,20)}
    for block,h in marks['files'].items(): assert file(new/block)==h
    for name,signature in make['inputs'].items():
        assert file(old/name)==signature and f'SOURCE {old.name} {name} {signature}' in report
        if name!='output.txt': assert f'{name} `{signature}`' in read(old/'PREREG.md')
    assert len(make['inputs'])==8
    print('All original source hashes match lock; sheet files, ratings, guesses and generator script also match original PREREG.')
    for name,data in zip(['make.lock','grades.lock','guesses.lock'],[make,marks,guesses]):
        f=new/name; ts=datetime.fromisoformat(data['time']).timestamp()
        assert 0 <= f.stat().st_mtime-ts < 2 and f'COMMIT {name} {file(f)} {data["time"]}' in report
        print('Seal:',data['time'],name,file(f))
    files=['PREREG.md','blind.py','key.json','book.txt','make.lock',*sorted(marks['files']),'grades.lock','cues.py','guesses.txt','guesses.lock','comparison.tsv','output.txt','brief.md']
    m=[(new/name).stat().st_mtime_ns for name in files]
    assert all(a<=b for a,b in zip(m,m[1:]))
    assert make['time']<marks['time']<guesses['time']<re.search('analysis ([^\\n]+)',initial)[1]
    print('Local file times ordered:', ' -> '.join(files))
    print('The seals and code support sequencing but cannot establish a negative about file access.')
    for name in ['PREREG.md','blind.py','book.txt','key.json','guesses.txt','cues.py','analyze.py']:
        assert f'SHA256 {name} {file(new/name)}' in report
    for name in ['output-first.txt','comparison.tsv']:
        assert file(new/name) in notes
    assert file(new/'comparison.tsv') in initial and file(new/'comparison.tsv') in report
    assert initial[initial.index('SOURCE '):initial.index('Deviations:')].strip()==report[report.index('SOURCE '):report.index('EXPLORATORY ONLY:')].strip()
    assert file(new/'output.txt') in read(new/'verify.txt')
    print('Original vs post-diagnostic computed results identical; exploratory results separate; pre-lock cue correction #112 in notes.')
    print('Reread output.txt',file(new/'output.txt'),'comparison.tsv',file(new/'comparison.tsv'))
    replay=read(work/'replay.txt'); assert 'unchanged; PASS' in replay and file(work/'replay.jsonl') in replay
    print(replay.rstrip())
    return report

@dataclass(frozen=True)
class Record:
    scores:tuple                 # ON, CUT
    pref:int                    # 0 ON, 1 CUT (check no ties in the raw votes)
    why:str
    guess:int
    first:int
    def fields(self):
        return [*map(str,self.scores),arms[self.pref],self.why,arms[self.guess],arms[self.first]]

@dataclass(frozen=True)
class Pair:
    seed:int
    sheet:int
    oldid:int
    newid:int
    show:tuple                   # ON, CUT
    reader:tuple                 # old, new
    note:str

def decode(first,marks,winner,why,guess,labels):
    assert winner in labels and guess in labels and why in ('s','r','h')
    a,b=map(int,marks); assert a in range(3) and b in range(3)
    pref=labels.index(winner)^first
    vals=(b,a) if first else (a,b)
    assert vals[pref]==max(vals)
    return Record(vals,pref,why,labels.index(guess)^first,first)

def original():
    history=[json.loads(x) for x in read(work/'replay.jsonl').splitlines()]
    lookup={(z['sheet'],h):(z['seed'],idx) for z in history if z['used'] for idx,h in enumerate(z['hashes'])}
    assert len(lookup)==360 and len(history)==318
    # Independently recover the ON or CUT identity of each stanza from replay hashes.
    ref={}; texts={}; raw=read(old/'output.txt')
    assert raw.count(wt)>=2 and 'P3 passes (reads well, CUT minus ON, stays above -0.15: True; preference not wholly below 0.5: True): True' in raw
    for k,n,s in [(1,120,340034),(2,60,340035)]:
        blocks=read(old/f'sheet{k}.txt').rstrip('\n').split('\n\n')
        ratings=[x.split() for x in read(old/f'ratings{k}.txt').splitlines() if x.strip()]
        hints=[x.split() for x in read(old/f'guess{k}.txt').splitlines() if x.strip()]
        assert len(blocks)==len(ratings)==len(hints)==n
        ordered=[z['seed'] for z in history if z['sheet']==k and z['used']]
        gen=torch.Generator().manual_seed(s); perm=torch.randperm(n,generator=gen).tolist(); firsts=torch.randint(2,(n,),generator=gen).tolist()
        pool=[''.join(x) for x in product('abcdefghjkmnpqrstuvwxyz',repeat=2)]
        tags=[pool[i] for i in torch.randperm(len(pool),generator=gen).tolist()]
        unblind=raw.partition(f'SHEET {k} UNBLINDED')[2].splitlines()[2:2+3*n]; assert len(unblind)==3*n
        for ix,(block,score,hint) in enumerate(zip(blocks,ratings,hints)):
            j=ix+1; number,t1,t2=block.split('\n'); assert number=='#'+str(j)
            assert score[0]==hint[0]==str(j) and len(score)==5 and len(hint)==2
            labels,poems=zip(*(x.split('  ',1) for x in [t1,t2]))
            assert list(labels)==tags[2*ix:2*j]
            (seed,first),(seed2,other)=[lookup[k,digest(t.encode())] for t in poems]
            assert seed==seed2==ordered[perm[ix]] and first==firsts[ix] and first!=other
            assert seed not in ref and poems[0][:40]!=poems[1][:40]
            r=decode(first,score[2:4],score[1],score[-1],hint[1],labels)
            ref[seed]=(k,j,r)
            assert unblind[3*ix]==f'#{j} seed {seed}  preferred: {arms[r.pref]}  reason: {r.why}  guess: '+('right' if r.guess else 'wrong')
            for pos,text in enumerate(poems):
                arm=pos^first
                assert unblind[3*ix+pos+1]==f'  {arms[arm]:3} {r.scores[arm]}  {text}'
                assert text not in texts; texts[text]=(seed,arm)
        print(f'D34 sheet {k} seed order, screen, tag order, pairing, votes, guesses and unblinded lines confirmed from regeneration for {n} pairs.')
    return ref,texts

def fresh():
    ref,texts=original(); page=read(new/'book.txt').splitlines()
    assert len(page)==360
    grades=[line.split(maxsplit=5) for f in sorted(new.glob('read???.txt')) for line in read(f).splitlines()]
    hints=[]
    for row in read(new/'guesses.txt').splitlines():
        label,*letters=row.split(); assert int(label)==len(hints)+1 and all(len(t)==5 for t in letters) and len(letters)==4
        hints.extend(''.join(letters))
    assert len(hints)==len(grades)==180
    # Derive both readers' labels without trusting key.json or comparison.tsv.
    out=[]; cue_hits=[]
    for i,(grade,hint) in enumerate(zip(grades,hints),1):
        num,a,b,w,reason,note=grade; assert int(num)==i and note.strip()
        p,q=page[2*i-2:2*i]; assert p[:6]==f'{i:03} A ' and q[:6]=='    B '
        p,q=p[6:],q[6:]; (seed,first),(seed2,other)=texts.pop(p),texts.pop(q)
        assert seed==seed2 and other!=first
        k,j,r=ref.pop(seed); assert k==(1 if i<=120 else 2)
        if k==1: assert all(c not in p+q for c in ' ~⏎')
        else: assert p[0]==q[0]=='~' and len(p)==len(q)==81
        nr=decode(first,(a,b),w,reason,hint,'AB')
        out.append(Pair(seed,k,j,i,(q,p) if first else (p,q),(r,nr),note))
        cue_hits.append(any(s in p or s in q for s in re.findall(r'[一-鿿]{2,}',note)))
    assert not texts and not ref and len(set(x.note for x in out))==180
    print(f'JOIN: 180/180 unique pairs; 360/360 displayed texts exactly match. All scores on 0/1/2 rubric, preferences never lower, all guesses A/B; no missing, tie or duplicate notes.')
    print('Mnemonic with at least one verbatim CJK run of length >=2:',sum(cue_hits),'of',len(cue_hits),'(not a grading check); others:',[j for j,hit in enumerate(cue_hits,1) if not hit])
    key=get(new/'key.json')
    with open(new/'comparison.tsv',encoding='utf-8',newline='') as f: tsv=list(csv.reader(f,delimiter='\t'))
    assert tsv[0]==['id','sheet','number','seed']+[name+'_'+x for name in readers for x in ['ON','CUT','choice','reason','guess','first']]+['note']
    assert len(key)==len(tsv)-1==len(out)
    for pair,assignment,row in zip(out,key,tsv[1:]):
        a,b=pair.reader; idx=b.first
        assert assignment==dict(id=pair.newid,number=pair.oldid,seed=pair.seed,sheet=pair.sheet,A=arms[idx],B=arms[1-idx])
        assert row==[str(x) for x in [pair.newid,pair.sheet,pair.oldid,pair.seed,*a.fields(),*b.fields(),pair.note]]
    print('All rows/fields of key.json and comparison.tsv verified AFTER reconstruction by content.')
    return out
