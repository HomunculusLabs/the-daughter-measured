"""Use full stock forward on every stored arm, plus live branch-and-replay of both crossed arms."""
import sys
sys.dont_write_bytecode=True
import os,time,itertools, math, statistics
from pathlib import Path
from collections import Counter,defaultdict
from fresh_natural import root, archive, txt, rows, split, flags, sha, first, json, gzip
sys.path.insert(0,str(Path('../../tools').resolve()))
from common import load,torch,WDIR
weight=Path(WDIR)/'model.safetensors'
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'

def batches(name):
    for pos, lines in itertools.groupby(rows(name),key=lambda d:d['position']):
        parts=list(lines)
        for part in range(0,len(parts),64):yield pos,parts[part:part+64]

def calibrate():
    print('stock START',sha(weight));assert sha(weight)==expected
    m=load(threads=1);torch.set_grad_enabled(False)
    print('threads',torch.get_num_threads(),'nice',os.nice(0),'device',m.embed.device,'dtype',m.embed.dtype)
    assert torch.get_num_threads()==1 and os.nice(0)>=15 and m.embed.device.type=='cpu'
    return m

def anchors(m):
    picks={i*289999//9 for i in range(10)}|{53000015-first,53000075-first}
    with gzip.open(archive,'rt') as f:
        for i,s in enumerate(f):
            if i in picks:assert m.generate('~',80,.85,first+i)==json.loads(s)
            if i>=max(picks):break
    assert m.generate('~',80,.85,20261225)==(root/'poem.txt').read_text()
    print('stock 0.85 replay original 10 of 10 plus natural and paired example source seeds',sorted(i+first for i in picks),'and ritual seed',20261225,'PASS')

def decision(p,lograce):
    # argmax(log pi - log Exp), common normalizing factors irrelevant
    v=p.clamp_min(0).log()/.85-lograce
    v[...,1]=-math.inf
    return v.argmax(-1)

def outcome(w,tail):
    line=next(split(tail),None)
    if line is None:return (0,)*7
    return (1,*map(int,flags(w,line[0],line[1])))

def hybrid(m,ids,p,c,sign_pos,g):
    # Reassign exactly the mass on the source sign slot. Re-use already computed
    # logits only as long as generated sequence is still identical to the stock arm.
    base=ids[0,sign_pos].item(); other=m.id['？']+m.id['。']-base
    assert ids[:,sign_pos].eq(base).all()
    def choose(prob,mass,race):
        q=prob.clone(); q[...,base]-=mass; q[...,other]+=mass
        assert q.min().item()>-1e-13
        return decision(q,race)
    candidate=choose(p,c[:,:,sign_pos],g); shared=(candidate==ids[:,sign_pos+1:]); changed=0; branches=0; outs=[]
    for r in range(len(ids)):
        n=int(shared[r].int().cumprod(0).sum()); t=m.decode(candidate[r,:n+1].tolist())
        if n<16:changed+=1
        if n<15 and next(split(t),None) is None:
            branches+=1
            while len(t)<16 and next(split(t),None) is None:
                cache={}; actual=torch.tensor([ids[r,:sign_pos+1].tolist()+m.encode(t)])
                lp=m.forward(actual,cache)[0,-1]; w=cache['copy'][0,-1,sign_pos]
                t+=m.vocab[int(choose(lp.exp(),w,g[r,len(t)]))]
        outs.append(t)
    return outs,changed,branches

def interval(z):
    mu=statistics.mean(z)*100;se=statistics.stdev(z)*100/len(z)**.5
    return f'{mu:+.3f} [{mu-1.96*se:+.3f}, {mu+1.96*se:+.3f}]',mu,se

def score(name,rs):
    def part(r,key):
        a=next(split(r[key]),None)
        return (a[0],a[1],r[key][:a[2]]) if a else (None,None,None)
    names=('complete','Q','diffQ','我','uptake','Iuptake','qsign'); totals=0
    arms=[(name+'_？vs。','q','d')]
    if name=='U':arms+=[('U_！vs。','ex','d'),('U_？vs！','q','ex'),('U_OFF_？vs。','qoff','doff'),('U_嗎？vs bare？','q','minusq'),('U_嗎。vs bare。','d','minusd')]
    for test,l,r in arms:
        data=[(outcome(d['source'],d[l]),outcome(d['source'],d[r])) for d in rs if r in d]
        for k,feat in enumerate(names):
            x=sum(a[k] for a,b in data); y=sum(b[k] for a,b in data); n=len(data)
            dx=[a[k]-b[k] for a,b in data]; ci,mu,se=interval(dx)
            line=f'{test} {feat} left={100*x/n:.3f}% ({x}) right={100*y/n:.3f}% ({y}) delta_pp {ci}'
            assert line in txt,line
            totals+=1
            if test=='U_？vs。' or feat in {'Q','qsign'}:print(n,line)
            if test=='U_？vs。' and feat=='Q':
                print('C',mu-1.96*se>3,'upper<3',mu+1.96*se<3,'discordant',Counter(dx),f'SE_pp={se:.3f} MDE80_pp={2.8*se:.3f}')
                # Exact paired sign-flip probability conditioned on number of changes, two tails.
                h=dx.count(1)+dx.count(-1);tail=min(dx.count(1),dx.count(-1));p=min(1.,2*sum(math.comb(h,j) for j in range(tail+1))/2**h)
                print('Exact sign reversal p for 0 not 3',p)
    print('paired arm and interval comparisons PASS',totals)
    if name=='S':return
    flips=Counter(); examples=[]; aligned=net=0
    for r in rs:
        w,s,p=part(r,'q'); v,t,u=part(r,'d');delta=int(s=='？')-int(t=='？');net+=delta
        if p==u and p is not None:
            aligned+=delta
            if delta>0 and t=='。':examples.append((r['seed'],r['source'],p+s,u+t))
        flips[('words_differ' if w!=v else 'words_same','closing_differs' if s!=t else 'closing_same')]+=1
    print('shared races net extra ？',net,'same generated prefix',aligned,'minimum flip',min(examples));assert repr(min(examples)) in txt
    print('post hoc discordance under this coupling (stripped first line, miss = None)',dict(flips))
    four=[[outcome(d['source'],d[k]) for k in ('q','qd','dq','d')] for d in rs]
    for j,key in enumerate(names):
        if key=='Iuptake':continue
        vv=[[y[j] for y in row] for row in four]
        rates=' '.join(f'{100*statistics.mean(col):.3f}%' for col in zip(*vv))
        read=[(a-c+b-d)*.5 for a,b,c,d in vv]; label=[(a-b+c-d)*.5 for a,b,c,d in vv]; full=[a-d for a,b,c,d in vv]
        assert all(x+y==z for x,y,z in zip(read,label,full))
        line=f'{key} {rates} total {interval(full)[0]} input {interval(read)[0]} slot {interval(label)[0]}'
        print(line); assert line in txt,line
    print('Crossed replay PASS')

def main():
    tm=time.time(); m=calibrate();anchors(m);rng=torch.Generator().manual_seed(98026)
    for name in ('U','S'):
        checked=Counter(); results=[];diffs=branches=0
        for pos,batch in batches(name):
            g=torch.empty(len(batch),16,384,dtype=torch.float64).exponential_(generator=rng).log()
            for arm,sign in [('q','？'),('d','。'),('ex','！'),('qoff','？'),('doff','。'),('minusq','？'),('minusd','。')]:
                keep=[r for r,row in enumerate(batch) if arm in row]
                if not keep:continue
                rr=[batch[i] for i in keep]; j=pos-int(arm.startswith('minus'))
                ids=torch.tensor([m.encode(d['prefix'][:j]+sign+d[arm]) for d in rr]); assert ids.shape[1]==j+17 and (ids!=1).all()
                cache={}; p=m.forward(ids,cache)[:,j:-1].exp(); cp=cache['copy'][:,j:-1]; race=g[keep]
                if arm.endswith('off'):
                    p=p.scatter_add(-1,ids[:,None,:].expand_as(cp),-cp)
                assert decision(p,race).eq(ids[:,j+1:]).all(),(name,arm,j)
                checked[arm]+=len(keep)
                if name=='U' and arm in {'q','d'}:
                    hyb,ch,br=hybrid(m,ids,p,cp,j,race);diffs+=ch;branches+=br
                    for d,v in zip(rr,hyb): d['qd' if arm=='q' else 'dq']=v
            results.extend(batch)
            if len(results)%500< len(batch):print('progress',name,len(results),'seconds',round(time.time()-tm,2))
        print(name,'stock replay all arms',dict(checked),'arms',sum(checked.values()),'draws',16*sum(checked.values()),'hybrid departures',diffs,'early forks',branches,'PASS')
        score(name,results)
    print('stock END',sha(weight),'seconds',round(time.time()-tm,2));assert sha(weight)==expected
    print('fresh pairs PASS')

if __name__=='__main__':
    with open('fresh_pairs.txt','w',buffering=1) as f:
        sys.stdout=f
        main()
