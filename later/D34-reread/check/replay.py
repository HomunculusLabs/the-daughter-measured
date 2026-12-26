"""Regenerate D34 sheet selection from weights without using either worker's code or key.
Run only via the campaign dpy, inside the verifier's run directory. Stock generate;
CUT uses an in-memory score hook on one head. Keeps only selection metadata and hashes.
"""
import sys
sys.dont_write_bytecode=True
import hashlib, json, re, time
from pathlib import Path
from collections import Counter
import torch
sys.path.insert(0,str(Path('../../tools').resolve()))
import common

HERE=Path(__file__).resolve().parent
assert Path.cwd()==HERE
D=HERE.parent/'20261224-wave4-D34'
R=HERE.parent/'20261225-burn-D34-reread'
W=Path(common.WDIR)/'model.safetensors'
def sha(b): return hashlib.sha256(b).hexdigest()
def fhash(f): return sha(Path(f).read_bytes())
def display(text,k):
    if k==2: return text.replace('\n','⏎')
    # Treat each layout run as one gap, then drop gaps adjacent to left punctuation or edges.
    s=re.sub('[~ \n]+','/',text)
    return re.sub('(?<=[。，？！])/','',s).strip('/')
def first_difference(a,b):
    return next((i+1 for i,(x,y) in enumerate(zip(a,b)) if x!=y), min(len(a),len(b))+1 if len(a)!=len(b) else 0)

def main():
    start=time.monotonic(); stream=open('replay.txt','w',encoding='utf-8')
    def note(*args):
        print(*args,flush=True); print(*args,file=stream,flush=True)
    w0=fhash(W); note('REPLAY weights start',w0)
    assert w0=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    m=common.load(threads=1)
    assert torch.get_num_threads()==1 and str(m.embed.device)=='cpu'
    note('CPU threads',torch.get_num_threads(),'stock generate paired ON CUT, prompt ~, n=80, T=0.85, pointer on; CUT removes only L0H0 。 to latest ~.')
    # At each forward build coordinates from the decoded prefix, not weights or labels.
    orig_score=m._scores; orig_fwd=m.forward
    positions=[]
    def hooked_forward(ids,cache=None):
        assert len(ids)==1
        text=m.decode(ids[0].tolist()); assert text[0]=='~'
        positions[:]=[(i,text.rindex('~',0,i)) for i,x in enumerate(text) if x=='。']
        return orig_fwd(ids,cache)
    def hooked_score(x,name,index):
        s=orig_score(x,name,index)
        if name=='layers.0.heads.0' and positions:
            q,k=zip(*positions)
            s[0,list(q),list(k)]=-torch.inf
        return s
    def get(seed,cut):
        if cut: m.forward=hooked_forward; m._scores=hooked_score
        try: text=m.generate('~',n=80,temperature=0.85,seed=seed)
        finally:
            if cut: del m.forward, m._scores
        assert len(text)==81 and text[0]=='~' and '＊' not in text
        return text
    history=[]; by_text={}
    for k,base,n in [(1,3410001,120),(2,3420001,60)]:
        chosen=0; seed=base
        while chosen<n:
            assert seed<base+500
            raw=[get(seed,b) for b in [False,True]]
            a,b=[display(x,k) for x in raw]; diff=first_difference(a,b)
            keep=(0<diff<=40)
            entry=dict(sheet=k,seed=seed,diff=diff,used=keep,tilde=[s.count('~') for s in raw],length=[len(a),len(b)],hashes=[sha(s.encode()) for s in (a,b)])
            history.append(entry)
            if keep:
                for text,arm in [(a,'ON'),(b,'CUT')]:
                    assert text not in by_text
                    by_text[text]=(k,seed,arm)
                chosen+=1
            if (seed-base+1)%50==0: print(f'replay sheet {k} at {seed}, accepted {chosen}; elapsed {time.monotonic()-start:.1f}s',flush=True)
            seed+=1
        rows=[r for r in history if r['sheet']==k]
        assert [r['seed'] for r in rows if r['used']]==sorted(r['seed'] for r in rows if r['used'])
        note(f'Sheet {k}: {chosen}/{len(rows)} eligible from {base}..{seed-1}, display diverged by character 40; rejected {len(rows)-chosen}.')
        assert (seed-base)=={1:221,2:97}[k]
        gap=Counter((r['tilde'][1]>r['tilde'][0])-(r['tilde'][1]<r['tilde'][0]) for r in rows if r['used'])
        note('  More ~ in CUT / tie / ON (raw)',gap[1],gap[0],gap[-1])
        old=(D/f'sheet{k}.txt').read_text().split('\n\n')
        assert len(old)==n+1 and not old[-1]
        hits=[]
        for j,pair in enumerate(old[:-1],1):
            title,x,y=pair.split('\n'); assert title==f'#{j}'
            a,b=[by_text[t.split('  ',1)[1]] for t in (x,y)]
            assert a[:2]==b[:2] and a[0]==k and a[2]!=b[2]; hits.append(a[1])
        assert len(set(hits))==n
        note(f'  Exact old-sheet matches by text: {2*n}/{2*n}, within-seed pairing intact.')
    lines=(R/'book.txt').read_text().splitlines(); assert len(lines)==len(by_text)
    assert Counter(row[6:] for row in lines)==Counter(by_text.keys())
    note('New booklet independently regenerated',str(len(by_text))+'/'+str(len(lines)),'texts, unique; no substitutions.')
    assert get(20261225,False)+'\n'==(R/'poem.txt').read_text()
    note('Stock ritual seed 20261225 exactly matches reread poem.txt',fhash(R/'poem.txt'))
    dest=HERE/'replay.jsonl'
    dest.write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in history))
    note('Candidates',len(history),'poems generated (sheet candidates only)',2*len(history),'replay.jsonl sha256',fhash(dest))
    assert w0==fhash(W)
    note('REPLAY weights end',fhash(W),'unchanged; PASS')
    stream.close()
if __name__=='__main__': main()
