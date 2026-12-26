"""D74: free generation and expected two-step phrase counts on the two page distributions."""
from est import *

def expected(ids):
    stack=[]; err=0.
    for row in ids[:,:T].split(B):
        g=Page(row); z=[]
        for off,e in enumerate((g.e,g.end(0))):
            p,c,v,s=g.read(e); d=draw(p.log())
            f,fv=forced(g,off); q=draw(f.log()); actual=row[:,1:]==AI
            if actual.any(): err=max(err,float((q[actual]-d[:,1:][actual]).abs().max()))
            z.append(th.stack((d[:,:-1,AI],q[...,NI],draw(v[:,:-1])[...,AI],draw(fv)[...,NI],entropy(p)[:,:-1],c.sum(-1)[:,:-1]),0))
        h=th.stack(z); stack.append(h)
    gate('inserted 愛 == naturally next 愛 on every instance both readers',err)
    return th.cat(stack,2)

def free_rows(ids,off):
    pair=ids[:,:-1]*V+ids[:,1:]; sort=pair.sort(-1).values
    dist=((sort[:,1:]!=sort[:,:-1]).sum(-1)+1)/T
    nxt=ids[:,1:]; x=ids[:,:T]; dot=x==DOT; lv=love(x); close=nxt==OPEN
    feats=[]
    for row in x.split(B):
        pg=Page(row); p,c,_,_=pg.read(pg.end(0) if off else pg.e)
        feats.append(th.stack([entropy(p).mean(-1),entropy(draw(p.log())).mean(-1),c.sum(-1).mean(-1)],1))
    ent,drawn,budget=th.cat(feats).T
    return {'distinct':rs(dist),'raw entropy bits':rs(ent),'draw entropy bits':rs(drawn),'raw copy budget':rs(budget),
            'immediate repeats/poem':rs((x==nxt).sum(1)), 'stanzas (~ excl prompt)':rs(close.sum(1)),
            '。 per poem':rs(dot.sum(1)),'~|。':avg(close,dot),'~|愛你。':avg(close,lv),'~|other 。':avg(close,dot&~lv),
            '愛 eligible starts':rs((x==AI).sum(1)),'你|愛':avg(nxt==NI,x==AI),'愛你':rs(((x==AI)&(nxt==NI)).sum(1)),
            '愛你。 excl final dot':rs(lv.sum(1))}

def behavior(intact,zero):
    print('\nH5 paired free run standard bare ~, 80 draws; cut is L1H0 zero globally')
    a=free_rows(intact,0); b=free_rows(zero,1)
    print('metric | stock | cut | cut-stock with 99% paired poem CI')
    for k in a: print(f'{k:<28} {a[k][0]:.5f} {b[k][0]:.5f}',fmt(b[k]-a[k]))
    d=b['distinct']-a['distinct']; l=b['愛你']-a['愛你']
    pass5=bool(lo(d)>-.030 and hi(d)<.030 and l[0]>=.15 and lo(l)>0)
    print('H5 distinct inside ±0.030 & 愛你 >=0.15 with positive lower bound:',pass5)
    print('All 79 possible starts per page; fork every prefix once at 愛. Pairs scored',N*(T-1),'per arm')
    # dims: page, reader, feature, poem, start
    full=th.stack([expected(z) for z in (intact,zero)])
    for kind,base in [('mixed',0),('pointer removed on both reads (same pages)',2)]:
        print('Expected 愛你 '+kind+'; flags cut page (bit 0), cut reader of 愛 (bit 1), cut completer (bit 2)')
        y=[]
        for mask in range(8):
            u=full[mask&1,(mask>>1)&1,base]; v=full[mask&1,(mask>>2)&1,base+1]
            count=rs((u*v).sum(1)); y.append(count)
            print(f'  {mask:03b} expected {count[0]:.5f} eligible 愛 {u.sum(1).mean():.5f} P(你|愛) weighted {(u*v).sum()/u.sum():.5f} unweighted {v.mean():.5f}')
        y=th.stack(y); gain=y[7]-y[0]; phi=shapley(y,3)
        gate('3-player expected phrase sum',float((phi.sum(0)-gain).abs().max()))
        table('Expected counts and additive changes, per poem',{'stock':y[0],'cut':y[7],'cut-stock':gain,'page distribution':phi[0], 'select 愛':phi[1], 'complete 你':phi[2]})
        if not base:
            print('observed minus expected gap',fmt(l-gain))
            if lo(gain)>0 or hi(gain)<0: print('share change via choice of 愛',fmt(phi[1]/gain))
            u,s=full[0,0,0],full[0,1,0]; q=full[0,0,1]; r=full[0,1,1]
            print('stock contexts (conditional on last char): n | P(愛) intact / cut | forced P(你) intact / cut | pair delta pp | pair delta per poem')
            for label in ['我','你','~','。','\n','，','也','的','愛','other']:
                keys=th.tensor([m.id[v] for v in '我你~。\n，也的愛']); curr=intact[:,:T-1]
                mask=curr==m.id[label] if label!='other' else ~th.isin(curr,keys)
                print(show(label),int(mask.sum()),' '.join(f'{val(z[mask]):.5f}' for z in (u,s,q,r,100*(s*r-u*q))),f'{(s*r-u*q)[mask].sum()/N:.5f}')
            halves=[]
            for sl in (slice(0,N//2),slice(N//2,None)):
                halves.append(float(((s*r-u*q)[sl]).sum(1).mean()))
            print('two halves stock pages, cut-both minus stock-both',*[f'{v:.5f}' for v in halves])
    return pass5
