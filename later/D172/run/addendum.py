"""Run via dpy addendum.py after dpy analyze.py. D172: diagnostic only; not new verdicts."""
import sys
sys.dont_write_bytecode=True
import csv,gzip,json,io,itertools
from contextlib import redirect_stdout
from pathlib import Path
import analyze as a
from analyze import torch,SIZE,MODE,M,S,V,D,vis,sha,load
from audit import H,P,L,T,PART,WORDS

HEAD='\nD172 — 2026-12-27 post hoc addendum'

def spot(m,data,names):
    # Verify the saved per-path products with 15 separate flat strings per site, actual stock forward
    # and an independently calculated vocabulary-only readout from cached position-copy masses.
    panel=[json.loads(x)['X'] for x in Path('panel.jsonl').read_text().splitlines()]
    times=[0,SIZE//2-1,SIZE//2,SIZE-1]; n=0; err=0.
    for u,x in enumerate(times):
        for s,ch in enumerate(S):
            for k,mark in enumerate(M):
                vi=(k+u*2+s)%len(V); v=V[vi]; prefix=panel[x]+ch+mark+v+'的'
                letters=[w[0] for w in WORDS]+list(PART)
                ids=torch.tensor([m.encode(prefix+c) for c in letters]); cache={}
                y=m.forward(ids,cache)[:,-4:].exp()
                cp=torch.zeros_like(y).scatter_add_(2,ids[:,None,:].expand(-1,4,-1),cache['copy'][:,-4:])
                for j,p in enumerate((y.clone(),y-cp,y.pow(1/.85))):
                    p[:,:,1]=0; p/=p.sum(-1,keepdim=True)
                    q=p[0,2]
                    test={'entry':p[0,1,m.id['的']],'Pverb':p[0,0,m.id[v]]}
                    for k1,b in zip('HPTL',(H,P,T,L)): test['q'+k1]=q[m.encode(b)].sum()
                    test['qO']=1-sum(test['q'+t] for t in 'HPTL')
                    for z,w in enumerate(WORDS): test['q'+w]=q[m.id[w[0]]]*p[z,3,m.id[w[1]]]
                    test['qparticleH']=sum(q[m.id[w]]*p[z+len(WORDS),3,m.encode(H)].sum() for z,w in enumerate(PART))
                    for key,b in test.items():
                        err=max(err,abs(float(b)-float(data[j,x,s,k,vi,names.index(key)]))); n+=1
    print('PASS direct flat-path checks of archived columns vs stock + cache subtraction, comparisons',n,'max abs %.4g'%err)
    assert err<1e-9

def load_saved():
    with gzip.open('cells.tsv.gz','rt') as f:
        rows=csv.reader(f,delimiter='\t'); names=next(rows)[5:]; dest=torch.empty(3,SIZE,2,16,len(V),len(names),dtype=D)
        for j,mode in enumerate(MODE):
            for x in range(SIZE):
                cells=[]
                for s,t,v in itertools.product(S,M,V):
                    row=next(rows); assert row[:5]==[mode,str(x),s,vis(t),v]
                    cells.append([float(x) for x in row[5:]])
                dest[j,x]=torch.tensor(cells,dtype=D).reshape(2,16,len(V),len(names))
        assert next(rows,None) is None
    print('Saved rows reread',dest.numel()//len(names),'positions/labels match.')
    return dest,names

@torch.inference_mode()
def main(old):
    print(HEAD,': same cells; no verdict changes. Motivated by qH decline. Among continuations that are Han on the FIRST step after supplied 的, what still changes? No masking on the second step for compounds. Ratios formed per prompt. Same 99% paired background resamples; exploratory, not simultaneous.')
    print('addendum.py sha256',sha('addendum.py'))
    pre=a.pins('supplement start')
    assert all(h in old for h in pre.values()) and sha('cells.tsv.gz') in old and sha('panel.jsonl') in old
    m=load(threads=1); assert torch.get_num_threads()==1 and m.embed.dtype==D
    a.BOOT=a.resampler(); data,names=load_saved(); spot(m,data,names)
    def block(t): return data[...,names.index(t)]
    e=block('entry'); h=block('qH'); op=1-h-block('qP'); assert op.min()>0
    label=['T','時候','L','noun4','O']; values=torch.stack([block('q'+s)/op for s in label],-1)
    assert (values[...,[0,2,4]].sum(-1)-1).abs().max()<1e-11
    # Also summarize direction counts (point estimates) of already-registered comparisons, no added decision rules.
    y=torch.stack([e,e*h,h,block('q時候'),block('qL'),e*block('q時候'),e*block('qT'),e*block('qL')],-1)
    for j,mode in enumerate(MODE):
        def avg(t,g): return t[j,:,:,a.G[g]].mean((1,2))
        for key in a.G:
            print('Han',mode,key,'想',' '.join(k+'='+a.pct(z) for k,z in zip(label,avg(values,key)[:,0].mean(0))))
        for ref in a.REF:
            d=avg(values,'N')-avg(values,ref); result=a.summary(d)
            for v,out in zip(V,result): print('Han Δ',mode,ref,v,'pp',*[k+'='+a.ci(t) for k,t in zip(label,out)])
            r=avg(y,'N')-avg(y,ref); scores=a.summary(r); counts=(r.mean(0)>0).sum(0)
            print('Registered outcomes, point direction counts',mode,ref,'all',V,'increases',
                  *[f'{k}={int(c)}/{len(V)}' for c,k in zip(counts,['e','jH','qH','q時候','qL','j時候','jT','jL'])])
            print('joint up and supplied down, stops',mode,ref,'with both 99% marginal intervals on those sides',
                  f'{int(((scores[:,1,1]>0)&(scores[:,2,2]<0)).sum())}/{len(V)}')
            print('contrast at 想',mode,ref,'ΔjH minus Δj時候 pp',a.ci(a.summary(r[:,0,1]-r[:,0,5])),
                  'Δj時候/ΔjT',a.pct(r[:,0,5].mean()/r[:,0,6].mean()))
    print('EXPLORATORY additional extracts: all N+想的時候, plus every edge+S+N+想的 (regardless of next token); union in seed order, index at 想. ⏎ newline; ␣ space.')
    nt=ne=0
    with gzip.open(a.audit.ARCH,'rt') as f:
        for seed,line in enumerate(f,a.audit.FIRST):
            if seed<a.audit.FIRST+a.audit.CUT: continue
            p=json.loads(line)
            if '想的' not in p: continue
            for i in range(1,len(p)-1):
                if p[i-1] not in a.N or p[i:i+2]!='想的': continue
                exact=p.startswith('時候',i+2); edge=i>=3 and p[i-2] in S and p[i-3] in a.audit.EDGE
                nt+=exact; ne+=edge
                if exact or edge: print('extra extract',seed,i,'時候' if exact else 'other','edge' if edge else 'nonedge',vis(p[max(i-13,0):i+17]))
    print('recount N+想的時候',nt,'edge S N 想的',ne)
    assert (nt,ne)==(12,9)
    assert a.pins('supplement end')==pre
    print('PASS end addendum; analysis and preregistration unchanged.')

if __name__=='__main__':
    f=Path('output.txt'); prior=f.read_text().split(HEAD)[0]
    assert 'PASS pinned inputs and weights unchanged; complete' in prior
    with redirect_stdout(io.StringIO()) as s: main(prior)
    f.write_text(prior+s.getvalue())
