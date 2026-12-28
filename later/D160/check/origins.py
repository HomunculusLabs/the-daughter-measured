"""Verification for D160. Rebuild both sources without importing either worker."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
from itertools import chain
import gzip, json, csv, re, sys

root=Path('../20261227-burn-D160')
base=Path('../20261225-xmas-D68')
cut=Path('../20261225-burn-D68-reread.cut1')
prior=[cut, Path('../20261225-burn-D68-reread'), Path('../20261227-burn-D117')]
projects=Path('~/Projects')
models=[projects/'daughter-eim1/weights/daughter-eim1',projects/'daughter-furnished']
stock_sha='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
raw=(root/'output.txt').read_text()
cues=set('妹姊貓幸髮頭老白戲兮妳她女姐')
signs=set('~。！？，␣⏎')
arm=['stock','fork']
def digest(f):return sha256(f.read_bytes()).hexdigest()
def j(f):return json.loads(f.read_bytes())
def receipt(t):
    assert t in raw, ('not receipted in output',t)
    print(t)
def tables(dir,filename):return list(csv.DictReader((dir/filename).read_text().splitlines(),delimiter='\t'))

def hashes():
    result=[digest(x/'model.safetensors') for x in models]
    assert result[0]==stock_sha
    for a,val in zip(arm,result):
        assert val in raw
        print(a,'sha256',val)
    return result

def input_check():
    old=digest(Path('PREREG.md'));print('D160-v PREREG',old);assert old=='ee10e88ff991abf07490b4e25b58e0a6295858bfb29a8b21895ed0160c13e0f7'
    sha=hashes()
    for f in [base/x for x in ('stock-poems.jsonl.gz','fork-poems.jsonl.gz','sheet-key.tsv','design.json')]+[p/'key.json' for p in prior]:
        receipt(f'{f} {digest(f)}')
    # Pre-draw registration and chains, including the earlier cut-study locks
    reg=(root/'PREREG.md').read_bytes()
    part=sha256(reg[:reg.index(b'\n## Stage B')]).hexdigest()
    assert part in reg.decode() and part in (root/'stageA.txt').read_text()
    assert digest(root/'stageA.txt') in reg.decode() and raw.startswith((root/'stageA.txt').read_text())
    print('D160 Stage A prefix',part,'frozen before Stage B by local receipts')
    for f in ['PREREG.md','analyze.py','estimates.py','ledger.tsv','draw.json','grade.lock','released.json','guess.lock']:
        assert digest(root/f) in raw; print('source',f,digest(root/f))
    for f in ['brief.md','index_line.txt','output.txt','followups.json']:
        if f!='followups.json':assert digest(root/f) in (root/'verify.txt').read_text()
        print('source',f,digest(root/f))
    chainlist=['stageA.txt','power.txt','PREREG.md','key.json','draw.json','grade.lock','released.json','guess.lock','output.txt','brief.md']
    times=[(root/f).stat().st_mtime_ns for f in chainlist];assert all(t<u for t,u in zip(times,times[1:]))
    assert (root/'unit.txt').stat().st_mtime_ns < (root/'grade.lock').stat().st_mtime_ns
    for f in ['unit.py','PREREG.md','analyze.py','estimates.py','draw.json']:assert digest(root/f) in (root/'unit.txt').read_text()
    for f in ['draw.json','grade.lock','released.json','guess.lock']:
        data=j(root/f)
        if f.endswith('lock'):assert data['codes']==[0]*4
        for path,dg in data['files'].items():
            file=root/path
            assert file.resolve().is_relative_to(root.resolve()) and not file.is_symlink() and digest(file)==dg
        print('sealed hashes match',f,data['time'],len(data['files']))
    meta=j(cut/'prep-lock.json'); assert meta['weights']==sha[0]
    for key,ds in meta.items():
        if key not in ['time','weights']:assert digest(cut/key)==ds
    prev=meta['time']
    for step in ['shield','guess','raw']:
        lk=j(cut/(step+'-lock.json'));assert prev<lk['time'];prev=lk['time']
        for key,ds in lk['hashes'].items():assert digest(cut/key)==ds
    print('cut1 prep + response locks OK')
    return sha

def archive():
    both=[];translate=str.maketrans({'\n':'⏎',' ':'␣'})
    for a,label in zip(arm,['stock (original weights)','fork (daughter-furnished, D68)']):
        byseed={}
        with gzip.open(base/(a+'-poems.jsonl.gz'),'rt') as f:
            for k,line in enumerate(f,68000001):
                x=json.loads(line);t=x['text']
                assert k==x['seed'] and x['label']==label and t[0]=='~' and len(t)==81 and not set('□⏎␣')&set(t)
                byseed[k]=t
        assert len(byseed)==40000
        both.append(byseed)
    pairs={k:(s,both[1][k]) for k,s in both[0].items() if s[:41]!=both[1][k][:41]}
    receipt(f'early first mismatch within 1..40: {len(pairs)} of {len(both[0])}')
    masks={};views={};flags={};printed={}
    for k,ab in pairs.items():
        s,f=[v.translate(translate) for v in ab];printed[k]=(s,f)
        slot={i for poem in (s,f) for i,x in enumerate(poem) if x in cues}
        masks[k]=sorted(slot); cells=[]
        for text in [s,f]:
            full=list(text);some=list(text)
            for i in slot:
                full[i]='□'
                if text[i] not in signs:some[i]='□'
            cells.extend([''.join(full),''.join(some)])
        assert not (set(''.join(cells))&cues)
        views[k]=cells;flags[k]=tuple(int(cells[i]!=cells[i+1]) for i in [0,2])
    assert {x for c in printed.values() for t in c for x in t if not '\u4e00'<=x<='\u9fff'}==signs
    # Extract numeric grade strings by the explicit starts of their runs, not line order.
    scores={};display={}
    for cond,n in [('shield',720),('raw',480)]:
        display[cond]={int(id):text for id,text in (r.split(' ',1) for r in (cut/f'{cond}.txt').read_text().splitlines())}
        sc={}
        for fn in cut.glob(cond+'[0-9][0-9].txt'):
            for line in fn.read_text().splitlines():
                id,digits,anchor=line.split();offset=int(id)
                assert anchor in display[cond][offset] and len(digits)==10
                for ix,grade in enumerate(digits,offset):
                    assert grade in '012' and ix not in sc; sc[ix]=int(grade)
        assert sorted(display[cond])==sorted(sc)==list(range(1,n+1));scores[cond]=sc
    rows=j(cut/'key.json')['rows'];assert len({r['id'] for r in rows})==len({r['seed'] for r in rows})==len(rows)==720
    assert sorted(r['rawid'] for r in rows if 'rawid' in r)==list(range(1,481))
    count=[]
    for a,lab in enumerate(arm):
        erased=Counter();affected=n=u=r=blank=0
        for row in rows:
            if row['arm']!=lab:continue
            key=row['seed'];pos=row['id']
            assert row['mask']==masks[key] and display['shield'][pos]==views[key][2*a]
            if row['source']=='supplement':
                assert not masks[key] and 'rawid' not in row
                continue
            assert row['source'] in ['overlap','fresh']
            clear=display['raw'][row['rawid']];assert clear==printed[key][a]
            n+=1;u+=scores['shield'][pos]==2;r+=scores['raw'][row['rawid']]==2
            lost=[s for s,t in zip(clear,display['shield'][pos]) if t=='□' and s in signs]
            affected+=bool(lost);erased.update(lost);blank+=len(masks[key])
        receipt(f'cut1 {lab} main n={n} blanks={blank} erased signs={erased.total()} affected poems={affected}/{n}')
        receipt(f'reads well union={u}/{n} full={r}/{n}');print('recount',lab,sorted(erased.items()))
        assert n==240;count.append((u,r))
    shift=[f-s for s,f in zip(*count)];target=(shift[1]-shift[0])/n
    receipt(f'cut1 fork minus stock: union={shift[0]*100/n:+.2f} pp full={shift[1]*100/n:+.2f} pp change={100*target:+.2f} pp')
    assert target==-19/240
    exclusions=[{int(r['seed']) for r in tables(base,'sheet-key.tsv')}]+[{r['seed'] for r in j(d/'key.json')['rows']} for d in prior]
    discard=set.union(*exclusions);assert discard<=pairs.keys()
    frame=sorted(pairs.keys()-discard)
    receipt(f'Previous D68, cut1, filed reread, D117 seeds {list(map(len,exclusions))} union {len(discard)} unused {len(frame)}')
    pop=[[i for i in frame if max(flags[i])==h] for h in (0,1)]
    hc=Counter(''.join(map(str,flags[i])) for i in frame);print('independent H flags',hc);assert str(sorted(hc.items())) in raw
    receipt(f'{len(pop[1])}/{len(frame)}={100*len(pop[1])/len(frame):.2f}%')
    for title,who in zip(['H0','H1','all'],[*pop,frame]):
        hits=[];l=len(who)
        for c in range(4):hits.append(sum(('□' in views[k][c])==(c>=2) for k in who))
        a,b=hits[0]+hits[2],hits[1]+hits[3];assert a==l
        receipt(f'{title} n={l} '+ ' '.join(f'{id} {w}/{l}' for id,w in zip(['SU','SP','FU','FP'],hits))+f'; U {a}/{2*l} {50*a/l:.2f}%, P {b}/{2*l} {50*b/l:.2f}%, gain {50*(b-a)/l:+.2f} pp')
    return pairs,views,flags,pop,target

def modelcheck(pairs,pick):
    sys.path.insert(0,str(Path('../../tools').resolve()))
    from common import load,Daughter
    import torch
    s=load(threads=1);f=Daughter.load(models[1])
    assert torch.get_num_threads()==1 and s.vocab==f.vocab and s.c==f.c and set(s.W)==set(f.W)
    assert all(w.device.type=='cpu' for m in [s,f] for w in m.W.values())
    assert {key for key in s.W if not torch.equal(s.W[key],f.W[key])}=={'bias'}
    diff=f.W['bias']-s.W['bias'];assert (diff>=0).all() and (diff==diff[0]).all()
    edits=j(base/'design.json')['edit'];idx=diff[0].nonzero().flatten().tolist();assert sorted(e['id'] for e in edits)==idx
    for e in edits:
        i=e['id'];assert s.vocab[i]==e['char'] and (s.W['bias'][:,i]==e['old']).all() and (f.W['bias'][:,i]==e['new']).all()
    receipt(f'CPU threads={torch.get_num_threads()}; {len(idx)} bias columns raised, no other differences. Old cues intersect actual edits: {len(cues & {s.vocab[i] for i in idx})}')
    ordered=sorted(pairs)
    for ids,reported in [(ordered[:3]+ordered[-3:],True),(pick,False)]:
        direct=sum(m.generate('~',80,temperature=.85,seed=k)==pairs[k][a] for a,m in enumerate([s,f]) for k in ids)
        assert direct==2*len(ids)
        if reported:receipt(f'direct stock/fork replay matches {direct} of {2*len(ids)} on seed pairs {ids}')
        else:print('additional replay of actual study selection:',ids,direct,'matches')
    assert (root/'poem.txt').read_text()=='Stock, seed 20261227, ~ prompt, T=0.85, 80 draws\n'+s.generate('~',80,temperature=.85,seed=20261227)+'\n'
    print('Ritual stock poem replay exact, 20261227, bare ~, 80, 0.85')
