"""D173-v. Rebuild matches; read stock states, replace inputs before projection;
rescore with separate normalizers and compare full row records. No authors' analysis code.
"""
import sys
sys.dont_write_bytecode=True
from collections import defaultdict,Counter
import math,gzip,random
import torch
from evidence import N,T,V,BATCH,banks,corpus,SRC,ORIG,OUT,getmodel,digest,PIN,W,clock,log

errors=defaultdict(float)
def test(name,x,y,tol=1e-9):
    v=(x-y).abs().max().item()
    assert v<=tol,(name,v);errors[name]=max(errors[name],v)

def assignments(k,rr,dd,han):
    # Maintain original bank order within every choice list. Construct cells independently by column.
    pool=defaultdict(list)
    def strat(x,j):
        context=None if j==1 else ('word' if han[x[j-2]] else x[j-2])
        return x[j],j,context,han[x[j-1]]
    for j in range(1,T-1):
        for u,x in enumerate(dd):pool[strat(x,j)].append(u)
    rng=random.Random({'A':17301,'B':17302}[k]); fields=[]
    used=[Counter(),Counter()];cats=defaultdict(lambda:[0,0,0,0]);checked=0
    with gzip.open(SRC/(k+'-matches.tsv.gz'),'rt') as f:
        assert next(f).split()=='recipient slot same_pool different_pool same_donor different_donor'.split()
        for r,x in enumerate(rr):
            row=[[0,0,-1,-1]]
            for j in range(1,T-1):
                groups=([],[])
                for d in pool[strat(x,j)]:groups[dd[d][j-1]!=x[j-1]].append(d)
                yes,no=groups
                if yes and no:
                    ds=[g[rng.randrange(len(g))] for g in groups]
                    for kind,d in enumerate(ds):used[kind][d,j]+=1
                else: ds=[-1,-1]
                v=[len(yes),len(no),*ds];row.append(v)
                assert list(map(int,next(f).split()))==[r,j,*v],(k,r,j)
                checked+=1
                for typ in ('all','->'.join('Han' if han[c] else 'sign' for c in x[j-1:j+1])):
                    q=cats[typ];q[0]+=1;q[1]+=bool(yes);q[2]+=bool(no);q[3]+=ds[0]>=0
            fields.append(row+[[0,0,-1,-1]])
        assert not f.read()
    for typ,(n,s,d,b) in cats.items():
        msg=f'{k} unique recipient slots {typ} possible {n} any_same {s} any_diff {d} both {b} fraction {b/n:.6f}'
        assert msg in ORIG;log(msg)
    for g,u in zip(('same','different'),used):
        msg=f'{k} {g} matched donor slots unique {len(u)} of assignments {u.total()} max reuse {max(u.values())} unique donor poems {len(set(key[0] for key in u))}'
        assert msg in ORIG;log(msg)
    log(k,'exact donor-map rows',checked)
    return torch.tensor(fields)

# Capture the normalized input tensors of the original forward, not donor attentions.
def trace(m,x):
    inp={};cache={};original=m._scores
    def save(z,name,i):
        inp[name]=z
        return original(z,name,i)
    m._scores=save
    try:lp=m.forward(x,cache)
    finally:m._scores=original
    return inp,cache,lp

def normalize(x):return x*torch.rsqrt((x*x).mean(-1,keepdim=True)+1e-6)

def build(m,ids,selection,donor,dh1,k):
    # Blank the one-back band and separately insert weighted donor inputs before V and O.
    w=m.W;inp,cache,lp=trace(m,ids);writes=[]
    eligible=selection[:,:,2]>=0
    r,j=eligible.nonzero(as_tuple=True)
    for l in range(2):
        key=f'layers.{l}.heads.0';alt=f'layers.{l}.heads.1'
        x=inp[key];a=cache[key];b=cache[alt]
        h1=((b@x)@w[alt+'.v'].T)@w[alt+'.o'].T
        omitted=a.clone();omitted.diagonal(-1,dim1=1,dim2=2).zero_()
        shared=omitted@x
        mixed=a@x
        options=[]
        for col in (None,2,3):
            v=mixed.clone()
            if col is not None:
                ds=selection[r,j,col]
                source=normalize(m.embed[donor[ds,j-1]]) if l==0 else dh1[ds,j-1]
                v[r,j]=shared[r,j]+a[r,j,j-1,None]*source
            options.append((v@w[key+'.v'].T)@w[key+'.o'].T+h1)
        writes.append(options)
    test('L0 same identity',writes[0][0],writes[0][1])
    def make(c0,c1):
        x=m.embed[ids]
        for l,choice in enumerate([c0,c1]):
            x=x+writes[l][choice]
            act=torch.relu(normalize(x)@w[f'layers.{l}.first'].T)
            x=x+act@w[f'layers.{l}.second'].T
        return normalize(x)
    z=inp['pointer'];test('rebuild normalized stock',make(0,0),z)
    # Assemble full keys (zero shifted history for OFF), never write into queries.
    q=z@w['pointer.q'].T;full=z@w['pointer.k'].T
    shift=torch.zeros_like(full[:,:,:64]);shift[:,1:]=full[:,:-1,:64]
    keys={('base',''):full[:,:,64:]}
    variants=['joint','L0','L1'] if k=='A' else ['joint']
    for typ in variants:
        for i,which in enumerate(('same','diff'),1):
            mod=make(0 if typ=='L1' else i,0 if typ=='L0' else i)
            test('unpaired local states',mod[~eligible],z[~eligible]);keys[typ,which]=mod@w['pointer.k'][64:].T
    return q,shift,keys,z@m.unembed.T+w['bias'][:T],lp,cache['copy']

def example(m,ids,t,pointers,votes,finals,match,slots,nextid,ri):
    log('Independent first A ON witness seed',banks['recipient']+ri,'step',t,'cue',m.vocab[int(ids[t])],'draw',m.vocab[nextid])
    log(m.decode(ids[:t+1].tolist()))
    for name,ptr,vote,f,slot in zip(('base','same','diff'),pointers,votes,finals,slots):
        only=torch.zeros(V).index_add_(0,ids[match],ptr[match])
        log(name,'slot',int(slot),m.decode(ids[int(slot)-1:int(slot)+1].tolist()),'pooled',m.vocab[int(vote.argmax())],'matching-only',m.vocab[int(only.argmax())],'full',m.vocab[int(f)])
        for char in ['的','還','也']:
            ci=m.id[char];js=(ids==ci).nonzero().flatten().tolist()
            log(name,char,f'{vote[ci]:.6f}',*(f'{j}:{m.decode(ids[j-1:j+1].tolist())}={ptr[j]:.6f}' for j in js if j<=t))
        if name=='diff':
            alt=vote.clone();alt[m.id['還']]-=ptr[(ids==m.id['還'])&~match].sum()
            log('omit only nonmatch 還 (unnormalized), winner',m.vocab[int(alt.argmax())])

def evaluate(m,k):
    words=[0x4e00<=ord(c)<=0x9fff for c in m.vocab];han=torch.tensor(words)
    rr=corpus('recipient');dd=corpus(k);assign=assignments(k,rr,dd,words)
    allr=torch.tensor(rr);alld=torch.tensor(dd)[:,:T]
    dh1=torch.cat([trace(m,x)[0]['layers.1.heads.0'] for x in alld.split(BATCH)])
    out=defaultdict(list);loc=torch.arange(T);found=False
    # Historical eligibility by comparing each earlier cue i against query token t; put mass at i+1.
    for at in range(0,N,BATCH):
        p=allr[at:at+BATCH];ids=p[:,:T];chosen=assign[at:at+BATCH]
        q,shift,keys,voc,stock,stockcopy=build(m,ids,chosen,alld,dh1,k)
        earlier=(ids[:,20:,None]==ids[:,None,:]) & (loc[None,:]<loc[20:,None])
        b,u=earlier.any(-1).nonzero(as_tuple=True);t=u+20
        x=ids[b]; ix=torch.arange(t.numel());target=p[b,t+1];cue=ids[b,t]; ishan=han[cue]
        mat=earlier[b,u].roll(1,1);hist=mat & (loc<t[:,None]);patch=(chosen[b,:,2]>=0)&(loc<t[:,None]);hh=patch&mat
        def combine(a):return torch.zeros(t.numel(),V).scatter_add_(1,x,a.double())
        followers=combine(hist)>0;racers=(combine(hh)>0)&han
        defs={'r':at+b,'t':t,'y':target,'cue':cue,'match':mat.sum(1),'hist':hist.sum(1),'covered':hh.sum(1),'followers':followers.sum(1),'coveredHan':racers.sum(1),'R':ishan&(racers.sum(1)>1),'anySign':(hist&~han[x]).any(1),'han':ishan,'anySame':(hist&(chosen[b,:,0]>0)).sum(1),'anyDiff':(hist&(chosen[b,:,1]>0)).sum(1),'self':mat[ix,t]}
        for key,v in defs.items():out[key].append(v)
        v=voc[b,t];vf=v.softmax(-1);vs=v.logsumexp(-1);orig=stock[b,t]
        def sample(raw):
            yy=raw/.85;yy[:,1]=-torch.inf
            return yy-yy.logsumexp(1,keepdim=True)
        ref=sample(orig);refprob=ref.exp();ref[:,1]=0
        def score(s):
            cp=s.softmax(1);gate=torch.sigmoid(s.logsumexp(-1)-vs);cond=combine(cp)
            test('conditional mass',cond.sum(-1),1.)
            raw=cond*gate[:,None]+vf*(1-gate[:,None]);test('raw mass',raw.sum(1),1.)
            sampler=sample(raw.log());final=sampler.argmax(1);sampler[:,1]=0
            win=cond.argmax(1);slot=s.argmax(1);mass=(cond*followers).sum(-1);nxt=cond[ix,target]
            d={'win':win,'slot':slot,'slotid':x[ix,slot],'hit':mat[ix,slot],'final':final,'winRace':racers[ix,win],
               'winHit':followers[ix,win],'gate':gate,'mass':mass,'next':nxt,'jmass':mass*gate,'jnext':gate*nxt,
               'raw':-raw[ix,target].log(),'loss':-sampler[ix,target],'kl':((ref-sampler)*refprob).sum(1),
               'winSign':~han[win],'slotVsPool':win!=x[ix,slot]}
            return d,cp,cond,raw
        def store(name,d):
            for field,val in d.items():out[name+'.'+field].append(val)
        for arm in ('on','off'):
            front=shift if arm=='on' else torch.zeros_like(shift)
            def ptr(key):
                kt=torch.cat((front,key),dim=-1)
                z=(q@kt.transpose(1,2))*(128**-.5)+m.W['position.2'][:T,:T]
                return z[b,t].masked_fill(loc>t[:,None],-torch.inf)
            un=ptr(keys['base','']);base,bc,bv,raw=score(un)
            if arm=='on':
                test('raw stock logs',raw.log(),orig);test('stock copy',bc*base['gate'][:,None],stockcopy[b,t]);assert base['slot'].equal(stockcopy[b,t].argmax(1))
            store(arm+'.base',base)
            for path in (['joint','all','L0','L1'] if k=='A' else ['joint']):
                pre=arm+'.'+path;dct=[];ptrs=[bc];votes=[bv]
                for kind in ('same','diff'):
                    edited=ptr(keys['joint' if path=='all' else path,kind]);mask=patch if path=='all' else hh
                    assert not mask[ix,t].any()
                    sc=torch.where(mask,edited,un);vals,cp,cond,raw=score(sc)
                    if path=='L0' and kind=='same':test('same L0 loss',vals['loss'],base['loss']);assert vals['win'].equal(base['win'])
                    for field,label in [('win','flip'),('slot','slotFlip'),('slotid','idFlip'),('final','finalFlip')]:vals[label]=vals[field]!=base[field]
                    vals['raceFlip']=vals['flip']&vals['winRace']&base['winRace'];vals['tv']=(cond-bv).abs().sum(1)/2
                    store(pre+'.'+kind,vals);dct.append(vals);ptrs.append(cp);votes.append(cond)
                s,d=dct;both=s['win']!=d['win'];race=both&s['winRace']&d['winRace'];witness=race&~s['flip']
                store(pre,{'sdFlip':both,'sdRace':race,'sdTV':(votes[1]-votes[2]).abs().sum(1)/2,'sdFinal':s['final']!=d['final'],'witness':witness})
                if k=='A' and not found and arm=='on' and path=='joint' and (defs['R']&witness).any():
                    i=int((defs['R']&witness).nonzero()[0,0]);found=True
                    example(m,x[i],int(t[i]),[z[i] for z in ptrs],[z[i] for z in votes],[z['final'][i] for z in (base,s,d)],mat[i],[z['slot'][i] for z in (base,s,d)],int(target[i]),int(at+b[i]))
        if (at+BATCH)%512==0:print(clock(),k,'evaluated pages',at+BATCH,flush=True)
    return {key:torch.cat(parts) for key,parts in out.items()}

def compare_rows(k,values):
    with gzip.open(SRC/(k+'-queries.tsv.gz'),'rt') as f:
        cols=next(f).split();assert len(set(cols))==len(cols)
        assert set(cols)==set('r t cue y match hist followers covered coveredHan anySign anySame anyDiff han R'.split())|{'.'.join([arm,kind,met]) for arm in ['on','off'] for kind in ['base','joint.same','joint.diff'] for met in 'slot slotid hit win winRace final gate mass next raw loss kl'.split()}
        n=len(values['r']);eps=0.;savedbase={}
        for at in range(0,n,1024):
            l=min(1024,n-at);arr=torch.tensor([list(map(float,next(f).replace('True','1').replace('False','0').split())) for i in range(l)])
            for j,c in enumerate(cols):
                if '.base.' in c:savedbase.setdefault(c,[]).append(arr[:,j].clone())
                val=values[c][at:at+l];v=(val.double()-arr[:,j]).abs().max().item()
                assert v<=(1e-9 if val.dtype==torch.float64 else 0),(k,at,c,v)
                eps=max(eps,v)
        assert not f.read()
    log(k,'rows',n,'fields',len(cols),'checked query cells',n*len(cols),'discrete mismatches 0, max float error',eps)
    return {field:torch.cat(x) for field,x in savedbase.items()}

@torch.inference_mode()
def run():
    from checks import summary,decide
    assert 'EVIDENCE PASS' in OUT.read_text()
    log('D173-v independent computation start',clock())
    m=getmodel();result={};anchor=None
    for k in ['A','B']:
        values=evaluate(m,k);base=compare_rows(k,values)
        if anchor is not None:
            diff={c:int((base[c]!=anchor[c]).sum()) for c in base if not base[c].equal(anchor[c])}
            log('archive base mismatches (per-bank coverage flags expected)',diff)
            assert set(diff)=={'on.base.winRace','off.base.winRace'} and str(diff) in ORIG
        anchor=base
        result[k]=summary(k,values,m);del values
    for key,err in errors.items():log('max',key,err)
    decide(result)
    assert digest(W)==PIN;log('weights after',digest(W),clock(),'REPLAY PASS')
if __name__=='__main__':run()
