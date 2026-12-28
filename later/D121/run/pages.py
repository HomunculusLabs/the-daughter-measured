"""D121 B. D74's page metric, scored on every distinct path of the ten regimes.
The scorers do not know which arm wrote a page. Factorial effects are paired
by seed, including cases that never encounter a trigger.
"""
import sys
sys.dont_write_bytecode=True
from statistics121 import *

dx=t.arange(T); future=dx[:,None]<dx

def joint_scores(old,alt,pos):
    # For every j independently, replace token j by 愛, leave columns <j as read
    # in the real text and mask the future. The delayed part of key j is still
    # from the real j-1. Includes one unused row replacing the prompt.
    q,k=old[...,:D],old[...,D:2*D]; aq,ak=alt[...,:D],alt[...,D:2*D]
    past=t.cat([pad(k[:,:-1,:64],(0,0,1,0)),k[...,64:]],-1)
    both=t.cat([q,aq],1)@past.transpose(1,2)/R
    s0,s1=both.chunk(2,1)
    s1[:,dx,dx]+=(aq[...,64:]*(ak[...,64:]-k[...,64:])).sum(2)/R
    return (s0+pos).masked_fill(future,-t.inf),(s1+pos).masked_fill(future,-t.inf)

def two_states(seq):
    b=seq.size(0); x=m.embed[seq]; y=m.embed[AI].expand_as(x)
    for layer in (0,1):
        if not layer: z=Q0[seq]; f=Q0[AI].expand_as(z)
        else: z=norm(x)@QKV[layer]; f=norm(y)@QKV[layer]
        h=[]; g=[]
        for i,(s,a) in enumerate(zip(z.chunk(2,2),f.chunk(2,2))):
            sz,sa=joint_scores(s,a,POS[i,:T,:T]); att=t.cat([sz,sa],1).softmax(2)
            ov=s[...,2*D:]; alt=a[...,2*D:]
            u,v=(att@ov).chunk(2,1)
            h.append(u); g.append(v+att[:,T+dx,dx,None]*(alt-ov))
        if layer:
            off=norm(mlp(x+h[1],1)); alt_off=norm(mlp(y+g[1],1))
        x=mlp(x+(h[0]+h[1]),layer); y=mlp(y+(g[0]+g[1]),layer)
    return [(norm(x),norm(y)),(off,alt_off)]

def reads(seq,verify=False):
    z=two_states(seq); choose=[]; finish=[]; worst=0
    for i,(x,y) in enumerate(z):
        ps,pa=joint_scores(x@QP,y@QP,PP[:T,:T])
        p=law(x@m.unembed.T+w['bias'][:T],ps,seq)
        # Copy of self on forced read now gives 愛, not the originally emitted id.
        v=y@m.unembed.T+w['bias'][:T]; mix=t.cat([v,pa],2).softmax(2); voc=mix[:,:,:V]; ptr=mix[:,:,V:]
        voc[:,:,AI]+=ptr[:,dx,dx]; ptr[:,dx,dx]=0
        q=temper(voc.scatter_add(2,seq[:,None,:].expand_as(ptr),ptr).log())
        natural=seq==AI
        if natural.any(): worst=max(worst,float((p[natural]-q[natural]).abs().max()))
        if verify:
            ref=load(threads=1)
            if i: ref.W[H[2]+'.o']=t.zeros_like(ref.W[H[2]+'.o'])
            gate('B current law reader '+str(i),p-temper(ref.forward(seq)))
            for j in (1,12,37,79):
                prefix=seq[:5,:j+1].clone(); prefix[:,-1]=AI
                gate(f'B forced at {j} reader {i}',q[:5,j]-temper(ref.forward(prefix)[:,-1]))
        choose.append(p[:,:-1,AI]); finish.append(q[:,1:,NI])
    prods=t.stack([choose[i&1]*finish[i>>1] for i in range(4)],2)
    sw=seen(seq)[:,:-1]
    # Product order: u0v0, u1v0, u0v1, u1v1. Totals and before-first split.
    return t.cat([prods.sum(1),(prods*(~sw)[:,:,None]).sum(1)],1),worst

WT=t.tensor([2.,1.,1.,2.])/6

def split3(x0,x1):
    # split all minus neither using the 3 binary factors page/entry/completion
    z=t.stack((x0,x1),-1).flatten(1)
    vals=[]
    for j in (1,2,4):
        vals.append(sum((z[:,i+j]-z[:,i])/(3*math.comb(2,i.bit_count())) for i in range(8) if not (i&j)))
    gate('page weight vs distinct factor orders',vals[0]-(x1-x0)@WT)
    gate('3 contributions vs total',sum(vals)-z[:,7]+z[:,0]); return vals

def anchor():
    out=[]; d=Path('../20261225-burn-D74'); print('D74 stored-page reader anchor (not part of D121 new sample)')
    for i,(name,digest) in enumerate([('stock','431f2e199d0bc69ba33acced1b8ae967ca07ebe8a7e29d7fccdc02e763d68392'),('cut','b10d74d8011c3564a127df8b09aa9f70b2d36da6009a006ab4f38aca7f734707')]):
        f=d/(name+'.txt'); assert sha(f)==digest
        seq=t.tensor([m.encode(s.replace('⏎','\n').replace('␣',' ')) for s in f.read_text().splitlines()]); print(name,'source',digest,'shape',tuple(seq.shape))
        assert tuple(seq.shape)==(2048,T+1)
        a=[]; err=0
        for j,y in enumerate(seq[:,:T].split(16)):
            b,e=reads(y,j==0 and not i); err=max(err,e); a.append(b)
        gate('D74 forced match '+name,err); out.append(t.cat(a)[:,:4]); stamp('anchor',name)
    p,a,b=split3(*out)
    vals=[out[0][:,0],out[1][:,3],p+a+b,p,a,b]
    fmtv=' '.join(f'{v.mean():.5f}' for v in vals)
    print('D74 standard expected none / all / total / page / entry / completion:',fmtv)
    assert fmtv=='1.46738 1.65851 0.19113 0.14806 0.02031 0.02276'
    print('GATE D74 expected decomposition 6/6 PASS')

def load_rolls():
    rows=[]; texts=[]; seen_text={}; idx=[]
    with gzip.open('rollouts.jsonl.gz','rt') as f:
        for i,line in enumerate(f):
            seed,*vers=json.loads(line); assert seed==FIRST+i and len(vers)==NA
            loc=[]
            for s in vers:
                key=s[:T]
                if key not in seen_text: seen_text[key]=len(texts); texts.append(m.encode(key))
                loc.append(seen_text[key])
            idx.append(loc); rows.append([m.encode(s) for s in vers])
    x=t.tensor(rows); assert tuple(x.shape)==(N,NA,T+1) and (x[:,:,0]==OP).all() and not (x==1).any()
    text=t.tensor(texts); rev=t.tensor(idx)
    assert (text[rev]==x[:,:,:T]).all()
    print('rollouts.jsonl.gz',sha('rollouts.jsonl.gz'),'unique pages',len(texts),'of',N*NA,'read once incl. any identical histories')
    return x,text,rev


def relation(x):
    I=t.arange(N); tm=t.arange(T+1)
    def pos(mask): return t.where(mask,tm,T+1).min(1).values
    def s(a): return event(x[:,a])
    def f(a): return seen(x[:,a])
    print('Paired identical-prefix gates. First different token positions are descriptive only.')
    for a,b in [(0,1),(0,2),(0,3),(4,5),(4,6),(4,7),(2,3),(6,7),(0,9),(7,8)]:
        j=pos(x[:,a]!=x[:,b]); k=pos(s(a) if a<7 and b<8 else f(a)); diff=j<=T
        assert (j[diff]>k[diff]).all()
        n=int(diff.sum()); print('changed texts',ARM[a],ARM[b],n,'of',N,'before trigger violations 0')
        if a^b==1:
            # closure-only switch cannot first change a non-period draw or
            # ever exchange one nonbreak for a different nonbreak.
            z=I[diff]; u=j[diff]
            assert s(a)[z,u-1].all() and ((x[z,a,u]==OP)^(x[z,b,u]==OP)).all()
            print('first changes ~ vs non-~ at S',n,'of',n)
        if b in (8,9): assert (pos(f(a))==pos(f(b))).all()
    i=pos(x[:,0]!=x[:,7]); j=t.minimum(pos(f(0)),pos(f(7)))
    print('none-all first text divergence among seeds with a pair on either page; strict before earlier 愛 / at 愛 or 你 / later or never',*[int((z&(j<=T)).sum()) for z in (i<j-1,(i==j-1)|(i==j),i>j)],'no pair either',int((j>T).sum()))
    return pos


def save_scores(x,data):
    with open('rolls.tsv','w') as f:
        print('seed','arm','count','periods_after_pair','closes_after_pair','firstYou','u0v0','u1v0','u0v1','u1v1','before_u0v0','before_u1v0','before_u0v1','before_u1v1','pageScore',sep='\t',file=f)
        for i,(rr,dd) in enumerate(zip(x.tolist(),data.tolist())):
            for a,(v,z) in enumerate(zip(rr,dd)):
                text=m.decode(v); j=text.find('愛你'); score=(2*z[0]+z[1]+z[2]+2*z[3])/6
                print(FIRST+i,ARM[a],text.count('愛你'),text[:T].count('愛你。'),text.count('愛你。~'),-1 if j==-1 else j+1,*z,score,sep='\t',file=f)
    print('rolls.tsv',sha('rolls.tsv'))


def allocation(name,x):
    print('\nB two-way effects:',name,'arm, count or standardized page sum +/- Monte Carlo uncertainty')
    n,c,r,s,e,ec,er,z,p,h=x.unbind(1)
    delta=z-n; S=(s-n+z-e)/2; E=(e-n+z-s)/2
    C=(c-n+s-r+ec-e+z-er)/4; R=(r-n+s-c+er-e+z-ec)/4
    Pre=(p-n+z-h)/2; Post=(h-n+z-p)/2
    gate('S + E = full',S+E-delta); gate('nested C + R = S',C+R-S); gate('Pre + Post = full',Pre+Post-delta)
    for k,v in [('all - neither',delta),('S alone',s-n),('S after E',z-e),('E alone',e-n),('E after S',z-s),('S x E interaction',z-e-s+n),('C alone',c-n),('C after R',s-r),('C after E',ec-e),('C after E,R',z-er),('C before R mean',(c-n+ec-e)/2),('C after R mean',(s-r+z-er)/2),('Pre alone',p-n),('Pre after Post',z-h),('Post alone',h-n),('Post after Pre',z-p),('Pre x Post interaction',z-h-p+n)]: row(k,v)
    for k,v in [('S',S),('E',E),('C',C),('R',R),('Pre',Pre),('Post',Post)]:
        row('attribution '+k,v)
        if CI(delta)[2]>0: ratio(k+' / change',v,delta)
    return delta,C,Pre


def reportB(x,data):
    notes(); pos=relation(x)
    pair=((x[:,:,:-1]==AI)&(x[:,:,1:]==NI)); count=pair.double().sum(2)
    first=(count>0).double(); rep=count-first
    ends=event(x[:,:,:T].reshape(N*NA,T)).reshape(N,NA,T); closed=ends&(x[:,:,1:]==OP)
    score=data[:,:,:4]@WT; before=data[:,:,4:]@WT; later=score-before
    print('\nB matched rollouts',N,'per arm; ~ + 80 at 0.85; 79 possible pair starts per poem')
    print('arm | raw pairs | pairs/poem | poems with pair | P(>=1) | repeats/poem | sites with next | closes | closure | page score | score pre | score post')
    for a,name in enumerate(ARM):
        e=int(ends[:,a].sum()); cc=int(closed[:,a].sum())
        print(f'{name:5s} {int(count[:,a].sum())} {count[:,a].mean():.6f} {int(first[:,a].sum())} {first[:,a].mean():.6f} {rep[:,a].mean():.6f} {e} {cc} {cc/e:.6f} {score[:,a].mean():.6f} {before[:,a].mean():.6f} {later[:,a].mean():.6f}')
    assert (first[:,0]==first[:,3]).all() and (first[:,4]==first[:,7]).all()
    row('all - none, chance ever',first[:,7]-first[:,0]); row('all - none, observed repeats',rep[:,7]-rep[:,0])
    gate('first and repeats',first+rep-count)
    print('\nD74 three-factor expected count on fresh paths: page, read 愛, read 你. Page reader ignores the generation intervention.')
    p,a,b=split3(data[:,0,:4],data[:,7,:4]); gain=p+a+b
    for k,v in [('expected none',data[:,0,0]),('expected all',data[:,7,3]),('expected change',gain),('page',p),('select 愛',a),('complete 你',b),('observed minus expected change',count[:,7]-count[:,0]-gain),('page before completed pair',before[:,7]-before[:,0]),('page after completed pair',later[:,7]-later[:,0])]: row(k,v)
    if CI(gain)[2]>0: ratio('page share of expected change',p,gain)
    gate('page score split',p-score[:,7]+score[:,0]); gate('score pre difference for S',before[:,3]-before[:,0])
    allocation('OBSERVED',count)
    delta,C,Pre=allocation('PAGE',score)
    pos=CI(delta)[2]>0
    print('Substantial bar 25% of new page %.6f; majority bar 50%% %.6f'.replace('25%','25%%')%(delta.mean()*.25,delta.mean()*.50))
    return [call('iii C - 0.25 page < 0',C-.25*delta,-1,pos),call('iv Pre - 0.50 page > 0',Pre-.50*delta,1,pos)]


def pages():
    header('B readout'); print('pages.py',sha('pages.py'),'statistics121.py',sha('statistics121.py'))
    x,text,rev=load_rolls(); start_check=0; scores=[]
    for i,ids in enumerate(text.split(16)):
        z,e=reads(ids,verify=i==0); start_check=max(start_check,e); scores.append(z)
        if i%128==0: stamp('unique paths read',i*16+len(ids))
    gate('natural vs forced 愛, all unique histories both readers',start_check)
    ans=t.cat(scores)[rev]; save_scores(x,ans)
    anchor(); calls=reportB(x,ans); end(); return calls

if __name__=='__main__':
    with open('pages.log','w',buffering=1) as f,redirect_stdout(f): pages()
