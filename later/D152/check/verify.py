"""Recreate D152 permutations, tests and raw files independently. Run after dpy replay.py, also via dpy."""
import sys
sys.dont_write_bytecode=True
from replay import (here,source,old,load_model,tables,checkfiles,hashof,hist,direct,readtsv,show,clock)
from contextlib import redirect_stdout
from pathlib import Path
import csv, time, math, json, re
import torch as t
N=1999
V=384
SEED=91529001
out=(source/'output.txt').read_text()
errlim=1e-8

def generator():
    g=t.Generator(device='cpu'); g.manual_seed(SEED)
    for _ in range(N):
        yield (t.randperm(V,generator=g), t.randperm(V,generator=g),
               t.randint(1,7,[2],generator=g), t.randint(1,5,[2],generator=g))

def insert(bank,slot,donor):
    # Compose with a transposition of donor labels, rather than search for the inverse position.
    old=bank[:,slot:slot+1]; result=t.where(bank==donor,old,bank); result[:,slot]=donor
    return result

def identity_on(bank,slots):
    for s in slots: bank=insert(bank,s,s)
    return bank

def advance(p,group,deltas):
    perm=p.clone()
    for step in range(1,len(group)):
        who=(deltas==step).nonzero().flatten()
        dest=t.tensor(group); orig=t.tensor(group[step:]+group[:step]); perm[who[:,None],dest]=orig
    return perm

def comp(v):
    s=float(v.mean()); radius=1.96*float(v.std(correction=1))/math.sqrt(len(v))
    return s,s-radius,s+radius

def paired(v):
    avg,low,high=comp(v)
    return f'{avg:+.5f} [{low:+.5f}, {high:+.5f}]'

def central(v,obs):
    data=sorted(v.tolist()); i=(len(data)-1)*.025; j=int(i); f=i-j
    lo=data[j]*(1-f)+data[j+1]*f; hi=data[-1-j]*(1-f)+data[-2-j]*f
    weak=sum(a<=obs for a in data)
    return lo,hi,weak,(weak+1)/(len(data)+1)

def wilson(k,n):
    z=1.96; phat=k/n
    denom=1+z*z/n; center=(phat+z*z/(2*n))/denom; radius=z*math.sqrt((phat*(1-phat)+z*z/(4*n))/n)/denom
    return f'[{center-radius:.5f}, {center+radius:.5f}]'

def refcheck(v,obs,key,block):
    lo,hi,count,rank=central(v,obs)
    mean=float(v.mean()); inside=lo<=obs<=hi
    descriptor=f'mean={mean:.5f} gap={mean-obs:+.5f} median={v.median():.5f} ref95=[{lo:.5f}, {hi:.5f}] <=stock {count}/{N} lower+1={rank:.4f} inside={inside}'
    assert descriptor in block,(key,descriptor)
    print(' ',key,descriptor,'MC Wilson95 for weak proportion',wilson(count,N))
    return rank,inside

def contrasts(fac):
    a,b,c,d=fac
    both=a-d
    interaction=(b-d)-(a-c)
    length=a-b+interaction*.5
    orient=both-length
    return {'A-F':both,'I':interaction,'B-F':b-d,'L':length,'U':orient}

def inspect(fac,obs,key,block):
    inc=[refcheck(y,obs,key+'.'+letter,block)[1] for letter,y in zip('ABCF',fac)]
    effects=contrasts(fac)
    line='; '.join(k+' '+paired(val) for k,val in effects.items())
    print(' ',key,line)
    for metric in line.split('; '):
        # Roundoff can make repeated identical P/S5 columns show negative zero.
        if key=='S5-cycles' and max(float(x.abs().max()) for x in effects.values())<errlim: continue
        assert metric in block,(key,metric)
    if 'cycles' not in key:
        j=effects['A-F']; L=effects['L']; I=effects['I']
        mat=abs(float(I.mean()))>=.10*abs(float(j.mean())) and (comp(I)[1]>0 or comp(I)[2]<0)
        portion=L.mean()/j.mean()
        share=f'L/joint={portion:.2%} U/joint={1-portion:.2%} bar=75%; I/joint={I.mean()/j.mean():+.2%}'
        assert share in block and f'material I={mat}' in block
        print(' ',share,'material',mat,'MC95 L−75% joint',paired(L-.75*j),'10% joint−I',paired(.1*j-I),'10% joint+I',paired(.1*j+I))
    return effects,inc

def comparison(m,x,prob,tag,bank,groups,frequents):
    full=tag in ('E','P','W')
    prefix,cur=out.split('=== '+tag+' positions='); block=cur.split('===')[0]
    raw=readtsv(source/('draws-'+tag+'.tsv'))
    assert [int(r['draw0']) for r in raw]==list(range(N))
    expected={k:t.tensor([float(row[k]) for row in raw],dtype=t.double) for k in raw[0] if k!='draw0'}
    print('\n===',tag,'independent rerun')
    observed=float(direct(x,prob)); assert f'stock PR={observed:.5f}' in block
    print('Observed PR',f'{observed:.5f}')
    z=x-x.mean(dim=0,keepdim=True); radius=z.square().sum(1).sqrt(); assert bool((radius>0).all())
    u=z/radius[:,None]; similarity2=(u@u.T).square()
    stop=m.vocab.index('。'); book={}; naive_n=0; fast_err=[]
    if full:
        for token in dict.fromkeys(frequents+groups[7]):
            rank=1+int((radius-radius[token]>1e-12).sum()); ties=int(((radius-radius[token]).abs()<1e-12).sum())
            mid=sum(sorted(radius.tolist())[V//2-1:V//2+1])/2
            cosine=(u[stop]*u[token]).sum()
            msg=f'{show(m.vocab[token])} radius={radius[token]:.6f} rank={rank}/{V} ties={ties} vs median={radius[token]/mid:.4f}x cos={cosine:+.5f}'
            assert msg in block,msg
            if token in groups[7]:print(' ',msg)
    def measure(rperm,dperm,slow=False):
        # Reindex the frequency histogram and donor of each radius by the permutation
        # inverse for the directions. Compute center explicitly as a 128-vector, not a
        # row Gram product. Compare to the centered 128x128 covariance on trial rows.
        nonlocal naive_n
        native=t.arange(len(prob)).expand_as(dperm)
        inverse=t.empty_like(dperm); inverse.scatter_(1,dperm,native)
        assert t.equal(dperm.gather(1,inverse),native)
        weights=prob[inverse]; lengths=radius[rperm.gather(1,inverse)]
        mean=(weights*lengths)@u
        sqnorm=mean.square().sum(1)
        scale=weights*lengths.square()
        scatter2=(scale*(scale@similarity2)).sum(1)
        correction=(scale*(mean@u.T).square()).sum(1)
        pr=(scale.sum(1)-sqnorm).square()/(scatter2+sqnorm.square()-2*correction)
        assert bool(((pr>=1-errlim)&(pr<=128+errlim)).all())
        sample=t.arange(len(pr)) if slow else t.tensor([1,len(pr)//2,len(pr)-1])
        def evaluate(idx):
            mat=u[dperm[idx]]*radius[rperm[idx]][:,:,None]
            return direct(mat,prob)
        alt=t.cat([evaluate(idx) for idx in sample.split(24)])
        naive_n+=len(alt); delta=float((alt-pr[sample]).abs().max()); fast_err.append(delta); assert delta<errlim
        return alt if slow else pr
    def record(key,rr,dd):
        # All consequential E conditions directly recomputed on every draw. Other
        # tables and control sweeps use the moment version plus explicit spot checks.
        heavy=tag=='E' and key.startswith(('stop.','intact.loose','intact.pin','intact.lengths_only','S7-'))
        val=measure(rr,dd,heavy);book[key]=val
        assert key in expected and float((expected[key]-val).abs().max())<errlim,key
        return val
    def factorial(title,pair0,pair1):
        r0,d0=pair0; r1,d1=pair1
        return tuple(record(title+'.'+arm,a,b) for arm,a,b in [('A',r0,d0),('B',r1,d0),('C',r0,d1),('F',r1,d1)])
    r,d,rot7,rot5=bank
    pinned=(insert(r,stop,stop),insert(d,stop,stop))
    intact=record('intact.loose',r,r); fixed=record('intact.pin',pinned[0],pinned[0]);
    keep_r=record('intact.lengths_only',t.arange(V).expand_as(r),d)
    low=refcheck(intact,observed,'intact loose',block)[0]; inside=refcheck(fixed,observed,'intact pinned',block)[1]
    refcheck(keep_r,observed,'natural lengths only',block)
    rep=('FAILED','PARTIAL','REPLICATED')[int(low<=.025)+int(inside)]
    closed=(intact-fixed).mean()/(intact.mean()-observed)
    print(' ',rep,f'closed={closed:.2%}','paired fall',paired(intact-fixed))
    assert f'closed={closed:.2%}' in block and f'central 95%): {rep}' in block
    fac=factorial('stop',(r,d),pinned)
    e,flags=inspect(fac,observed,'stop',block)
    print('  radius dominance and inclusion / direction exclusion',bool(e['L'].mean()>=.75*e['A-F'].mean() and flags[1] and not flags[2]))
    if full:
        for own in [True,False]:
            controls={}
            for donor in frequents[1:]:
                slot=donor if own else stop
                name=show(m.vocab[donor]); control=(insert(r,slot,donor),insert(d,slot,donor))
                if own: record('intact.'+name,control[0],control[0])
                cells=factorial(('own-slot-' if own else 'at-stop-')+name,(r,d),control)
                controls[name]=contrasts(cells)
                stats='; '.join(f'{metric} {paired(controls[name][metric])}' for metric in ['A-F','I'])
                assert stats in block; print(' ',name,('own' if own else 'equal exposure'),stats)
            for stat in ['A-F','I']:
                champ=max(controls,key=lambda tok:abs(float(controls[tok][stat].mean())))
                msg=f'matched={not own} {stat} stop={e[stat].mean():+.5f} max absolute control: {champ}={controls[champ][stat].mean():+.5f}'
                print(' ',msg); assert msg in block
    for size,shifts in ((7,rot7),(5,rot5)):
        if size==5 and not full: continue
        group=groups[size]; others=[v for v in group if v!=stop]
        near=tuple(identity_on(a,others) for a in (r,d)); whole=tuple(insert(a,stop,stop) for a in near)
        key='S'+str(size)
        context=factorial(key+'-context',near,whole)
        ce,_=inspect(context,observed,key+'-context',block)
        difference=ce['B-F']-e['B-F']; msg='direction enhancement '+paired(difference)
        assert msg in block; print(' ',key,msg,'supported',comp(difference)[1]>0)
        if full:
            restored=tuple(identity_on(a,group) for a in (r,d))
            assert all(t.equal(left,right) for left,right in zip(restored,whole))
            moved=tuple(advance(a,group,b) for a,b in zip(restored,shifts.T))
            regular=record(key+'-intact.natural',restored[0],restored[0]); cycled=record(key+'-intact.rotated',moved[0],moved[0])
            refcheck(regular,observed,key+' fixed signs intact',block);refcheck(cycled,observed,key+' rotate signs intact',block)
            print(' ',key,'intact rise',paired(cycled-regular),'strictly below stock',int((regular<observed).sum()),'of',N,'max fixed',f'{regular.max():.8f}')
            if tag!='P' or size!=5: assert 'rotated - fixed PR '+paired(cycled-regular) in block
            stacked=factorial(key+'-cycles',moved,restored)
            inspect(stacked,observed,key+'-cycles',block)
            if tag=='P' and size==5:
                assert max([float((cycled-regular).abs().max())]+[float((s-stacked[0]).abs().max()) for s in stacked])<errlim
            # No shuffling outside the group: evaluate raw rows with only sign indices shifted.
            raw=[]
            for k in range(size):
                swapped=x.clone(); swapped[group]=x[group].roll(-k,0); score=float(direct(swapped,prob));raw.append(score)
                desc=f'{key} intact stock shift={k} donor_at_stop={show(m.vocab[group[(group.index(stop)+k)%size]])} PR={score:.5f}'
                assert desc in block
            rise=sum(raw[1:])/(size-1)-observed
            print(' ',key,'stock shifts',[f'{v:.5f}' for v in raw],f'mean increase={rise:+.5f}')
            if abs(rise)>errlim: assert f'{key} mean nonidentity stock shift minus stock={rise:+.5f}' in block
    if full:
        data=readtsv(source/('transpositions-'+tag+'.tsv'))
        donors=[i for i in range(V) if i not in groups[7]]
        assert len(data)==len(donors) and [int(y['donor']) for y in data]==donors
        assert [y['token'] for y in data]==[show(m.vocab[i]) for i in donors]
        natural=t.arange(V).repeat(len(donors),1)
        exchanged=natural.clone(); exchanged[t.arange(len(donors)),donors]=stop; exchanged[:,stop]=t.tensor(donors)
        shifts=[]
        for k,ri,di in [('A',exchanged,exchanged),('B',natural,exchanged),('C',exchanged,natural),('F',natural,natural)]:
            vals=measure(ri,di,True)
            er=float((vals-t.tensor([float(v[k]) for v in data],dtype=t.double)).abs().max()); shifts.append(er); assert er<errlim
            if k!='F':
                move=vals-observed
                trans=f'{k}-F positive={int((move>errlim).sum())}/{len(move)}'; mean=f'{k}-F={move.mean():+.5f}'
                assert trans in block and mean in block;print(' ',trans,mean)
        print(' ',tag,'transpositions direct all entries max error',f'{max(shifts):.3e}')
    assert set(book)==set(expected) and len(book)==(90 if full else 11)
    worst=max(float((book[k]-expected[k]).abs().max()) for k in book)
    print(' ',tag,'columns',len(book),'draws',N,'PR values checked',len(book)*N,'max TSV err',f'{worst:.3e}','direct crosschecks',naive_n,'max moment-v-direct',f'{max(fast_err):.3e}')
    if tag=='E':
        # Sham and positive controls: direct covariance, including meaningful direction-only case.
        rr,dd=r[:128],d[:128]; rr1,dd1=(a[:128] for a in pinned)
        def test(vectors,radii,ri,di):
            return t.cat([direct(vectors[j]*radii[i][:,:,None],prob) for i,j in zip(ri.split(16),di.split(16))])
        ones=t.ones_like(radius); planted=ones.clone();planted[stop]=10
        a,b,c,f=[test(u,ones,i,j) for i,j in ((rr,dd),(rr1,dd),(rr,dd1),(rr1,dd1))]
        sham=max(float((a-b).abs().max()),float((c-f).abs().max())); assert sham<errlim
        fall=test(u,planted,rr,dd)-test(u,planted,rr1,dd)
        print('  direct controls: uniform radius max influence',sham,'10x planted radius reduction',paired(fall)); assert f'{fall.mean():.5f}' in out and comp(fall)[1]>1
        translation=10*radius.mean()*u[stop]; drift=abs(float(direct(x+translation,prob))-observed);assert drift<errlim
        print('  direct translation drift',drift)
        # Use unit radii, align full stop and all other signs to a shared orthogonal axis.
        # Hold other signs at home. Only the assigned direction can now explain a change.
        synthetic=t.nn.functional.pad(u,(0,1));synthetic[groups[7]]=0;synthetic[groups[7],-1]=1
        prior=identity_on(dd,[idx for idx in groups[7] if idx!=stop]); after=insert(prior,stop,stop)
        planted_dir=test(synthetic,ones,rr,prior)-test(synthetic,ones,rr,after)
        print('  verifier diagnostic: equal radii, shared sign-only axis, restore direction reduction',paired(planted_dir));assert comp(planted_dir)[1]>0
    print(' ',tag,'PASS elapsed',round(time.monotonic()-clock,2),'s')
    return len(book)*N,worst

def run():
    prev=(here/'replay.log').read_text(); assert 'REPLAY PASS' in prev; print(prev)
    print('D152-v fresh permutation audit. Code',hashof(__file__),'replay',hashof('replay.py'))
    checkfiles(); m=load_model()
    with t.inference_mode():
        x,y,w=tables(m)
        group={size:[m.vocab.index(c) for c in glyphs] for size,glyphs in [(7,'~。？！，\n '),(5,'~。\n？！')]}
        assert bool((y[group[5]]==y[m.id['。']]).all())
        data=[json.loads(line)['text'] for line in (source/'fresh.jsonl').read_text().splitlines()]
        counts=hist(m,data); top=sorted(range(V),key=lambda idx:(-float(counts[idx]),idx))[:8]
        print('Frequent:', ' '.join(f'{show(m.vocab[i])}={int(counts[i])}' for i in top)); assert top[0]==m.vocab.index('。')
        bank=[t.stack(a) for a in zip(*generator())]
        assert not t.equal(bank[0],bank[1]);assert all(t.equal(a.sort(1).values,t.arange(V).expand_as(a)) for a in bank[:2])
        for size,offset in zip((7,5),bank[2:]):
            print('offset frequencies',size,[t.bincount(v).tolist() for v in offset.T]);assert offset.min()==1 and offset.max()==size-1
        print('Draw seed',SEED,'paired n',N,'MC SE near p=.025',f'{math.sqrt(.025*.975/N):.5f}')
        checks=[]
        for tag,table,poems in [('E',x,data),('P',y,data),('W',w,data),('first120',x,data[:120]),('last120',x,data[120:])]:
            h=hist(m,poems); checks.append(comparison(m,table,h/h.sum(),tag,bank,group,top))
        print('Draw ledgers checked total',sum(c for c,_ in checks),'max discrepancy',f'{max(err for _,err in checks):.3e}')
    checkfiles(); print('PERMUTATION AUDIT PASS elapsed',round(time.monotonic()-clock,2),'s')

if __name__=='__main__':
    with open('permutations.log','w',buffering=1) as log,redirect_stdout(log): run()
    print('D152-v permutation audit PASS; permutations.log')
