"""A. The very first 愛你。 of stock poems, and exact clock-matched natural controls."""
import sys
sys.dont_write_bytecode=True
from statistics121 import *
from collections import defaultdict,deque
SOURCE=Path('../20261225-wave7-D53/poems.jsonl.gz')
SOURCE_SHA='fba3be7c1d77f2e0d7f32e5ca6f3966054b08d95fbebdb59dddadf861ab5f5cf'
INITIAL=53000001; REP=2; K=4*REP

# The matching loop only looks as far as the candidate period; no eligibility
# restriction about later occurrences. Unused later poems supply controls.
def sources():
    assert sha(SOURCE)==SOURCE_SHA
    print('D53 source',str(SOURCE),SOURCE_SHA,'seeds',INITIAL,'through',INITIAL+N-1)
    sites=[]; pool=defaultdict(deque); replay=0
    with gzip.open(SOURCE,'rt') as file:
        for i,s in enumerate(file):
            seed=INITIAL+i; poem=json.loads(s); assert len(poem)==T+1 and poem.startswith('~') and '＊' not in poem
            if i in [0,N//2,N-1,N,N+1,N+2]:
                assert poem==m.generate('~',T,TEMP,seed); replay+=1
            if i<N:
                first=poem.find('愛你。')
                if first<0: continue
                j=first+2; age=j-poem.rfind('~',0,j)
                pool[j,age].append(len(sites)); sites.append([j,age,seed,poem[:j+1],None,None]); continue
            for j,c in enumerate(poem):
                if c!='。' or poem[max(0,j-2):j]=='愛你': continue
                age=j-poem.rfind('~',0,j)
                if pool.get((j,age)):
                    k=pool[j,age].popleft(); sites[k][4:]=[seed,poem[:j+1]]; break
            if i%500==0 and not any(pool.values()): break
    assert replay==6
    print('GATE replayed D53 generate',replay,'of 6; archive searched through seed',seed)
    seeds=set(); matched=0; bypos=defaultdict(list)
    with open('sites.tsv','w') as f:
        print('pair\tt\tage\tcaseSeed\tcontrolSeed\tcasePrefixJSON\tcontrolPrefixJSON',file=f)
        for k,(j,a,b,x,c,y) in enumerate(sites):
            assert x.endswith('愛你。') and x.count('愛你。')==1
            if c is not None:
                assert y.endswith('。') and not y.endswith('愛你。'); matched+=1
            print(k,j,a,b,c,json.dumps(x,ensure_ascii=False),json.dumps(y,ensure_ascii=False),sep='\t',file=f)
            for mode,(seed,txt) in enumerate([(b,x),(c,y)]):
                if seed is None: continue
                assert seed not in seeds and txt.rfind('~')==j-a and len(txt)==j+1
                seeds.add(seed); bypos[j].append((k,mode,seed,txt))
    print('First events',len(sites),'in',N,'including final position',sum(a[0]==T for a in sites),'earlier non-period 愛你 at site',sum('愛你' in a[3][:-3] for a in sites))
    print('Matched exact position and stanza age',matched,'unmatched',len(sites)-matched,'unique source seeds',len(seeds),'sites.tsv',sha('sites.tsv'))
    print('max absolute t difference 0 age difference 0; mean case t %.4f age %.4f'%(sum(a[0] for a in sites)/len(sites),sum(a[1] for a in sites)/len(sites)))
    return bypos


def expand(c,n,rep):
    # All K branches start with the very same stock pointer history. A prior
    # counterfactual at the final period is NOT stored for use in the suffix.
    b=c.b; z=Cache(b*rep,c.n)
    for l in range(2):
        for old,new in [(c.K[l],z.K[l]),(c.V[l],z.V[l])]:
            new.view(b,rep,2,c.n,D)[:,:,:,:n]=old.view(b,1,2,c.n,D)[:,:,:,:n]
        z.last[l]=c.last[l].reshape(b,1,2,64).expand(b,rep,2,64).reshape(-1,64)
    z.ptr.view(b,rep,c.n,D)[:,:,:n]=c.ptr[:,None,:n]; z.prev=c.prev.repeat_interleave(rep,0)
    return z


def fork(j,rows,verify):
    b=len(rows); r=t.arange(b); y=t.tensor([m.encode(u[3]) for u in rows]); assert (y[:,-1]==DOT).all()
    c=Cache(b,j+HOR)
    for i in range(j): c.stock(y,i)
    l,h,g=c.body(y[:,j],j)
    a=c.read(norm(mlp(l+(h+g),1)),y,j)
    d=c.opposite(norm(mlp(l+g,1)),y,j,r)
    if verify:
        gate('A baseline next vs forward t='+str(j),a-temper(m.forward(y)[:,-1]))
        z,v=raw_full(y); z[:,-1]=v[:,-1]
        gate('A final-only vs rectangular t='+str(j),d-full_law(y,z)[:,-1])
    p=a[:,0]; q=d[:,0]; w0=a[:,1:]/(1-p[:,None]); w1=d[:,1:]/(1-q[:,None]); cm=t.minimum(w0,w1)
    mass=cm.sum(1); tv=1-mass
    assert (tv>1e-12).all() and (mass>1e-12).all()
    choice=t.stack((cm/mass[:,None],(w0-cm)/tv[:,None],(w1-cm)/tv[:,None]),1)
    err=(choice.sum(2)-1).abs().max().item()
    for z,hist in enumerate([a,d]):
        rec=mass[:,None]*choice[:,0]+tv[:,None]*choice[:,1+z]
        err=max(err,float((hist[:,1:]-(1-hist[:,0:1])*rec).abs().max()))
    assert err<1e-8 and choice.min()>=0
    # Literal next-token draws under 00,10,01,11 can be read off with two uniforms:
    # one for close vs not, one for shared vs residual. All four branches roll on.
    ss=[121300000+REP*(2*i+mode)+k for i,mode,_,_ in rows for k in range(REP)]
    rnd=noise(ss,HOR); first=t.zeros(b*REP,4,dtype=t.long)
    first[:,1:]=(choice.repeat_interleave(REP,0)/rnd[:,None,0,1:]).argmax(-1)+1
    assert not (first==UNK).any()
    unif=t.stack([t.rand(2,generator=t.Generator().manual_seed(800000+s)) for s in ss]).reshape(b,REP,2)
    x=t.zeros((b*K,j+1+HOR),dtype=t.long); x[:,:j+1]=y.repeat_interleave(K,0); x[:,j+1]=first.flatten()
    z=expand(c,j+1,K)
    for u in range(1,HOR):
        k=j+u; nextlaw=z.stock(x,k)
        if verify and u in [1,HOR-1]:
            take=min(16,b*K)
            gate(f'A restore stock at t={j} +{u}',nextlaw[:take]-temper(m.forward(x[:take,:k+1])[:,-1]))
        x[:,k+1]=(nextlaw.view(b*REP,4,V)/rnd[:,None,u]).argmax(-1).flatten()
    seq=x[:,j+1:].reshape(b,REP,4,HOR)
    return p,q,tv,unif,seq,err


def metrics(p,q,tv,u,seq):
    occ=(seq[...,:-1]==AI)&(seq[...,1:]==NI)
    data={'p_stock':p,'p_cut':q,'delta_p':q-p,'TV_cond':tv,'abs_delta':(p-q).abs()}
    ov=u[:,:,1]<(1-tv[:,None]); ix0=t.where(ov,1,2); ix1=t.where(ov,1,3)
    l0=t.where(u[:,:,0]<p[:,None],0,ix0); l1=t.where(u[:,:,0]<q[:,None],0,ix1)
    data['actual_break_change']=((l1==0).double()-(l0==0).double()).mean(1)
    err=0.
    for name,out in [('count',occ.sum(-1)),('any',occ.any(-1)),('short',occ[...,:7].sum(-1))]:
        out=out.double(); L,U,R0,R1=out.mean(1).unbind(1)
        g0=U*(1-tv)+tv*R0; g1=U*(1-tv)+tv*R1
        f00=p*L+(1-p)*g0; f11=q*L+(1-q)*g1
        f10=q*L+(1-q)*g0; f01=p*L+(1-p)*g1
        med=(p-q)*(g0-L); resid=(1-q)*tv*(R1-R0)
        err=max(err,float((med+resid-f11+f00).abs().max()),float((med-f10+f00).abs().max()))
        def pick(idx): return out.gather(2,idx[:,:,None])[:,:,0].mean(1)
        dd={'force~':L,'force_g0':g0,'g0_minus_~':g0-L,'f00':f00,'f10':f10,'f01':f01,'f11':f11,
            'closure_delta':med,'closure_g1':f11-f01,'nonclosure':resid,'full':f11-f00,
            'literal00':pick(l0),'literal11':pick(l1),'literal_full':pick(l1)-pick(l0)}
        for k,v in dd.items(): data[name+'_'+k]=v
    return data,err


def reportA(data,mask):
    notes(); d=[]
    for i,lab in enumerate(['first 愛你。','control 。']):
        b={k:v[i,mask[i]] for k,v in data.items()}
        print('\nA arm',lab,'n',int(mask[i].sum()),'32 draws, short=8, 2 repetitions; f_ij uses closure i and other j, 0=stock 1=cut')
        print('p_cut < p_stock',int((b['delta_p']<0).sum()),'p_cut > p_stock',int((b['delta_p']>0).sum()))
        for k,v in b.items(): row(k,v)
        row('P(~) difference percentage points',b['delta_p'],100)
        row('closure-only count change per 100 sites',b['count_closure_delta'],100)
        row('one-step total count change per 100 sites',b['count_full'],100)
        row('literal minus stratified total',b['count_literal_full']-b['count_full'])
        if not i:
            d.append(call('i first-site closure F10-F00 > 0',b['count_closure_delta'],1))
            d.append(call('ii first-site total F11-F00 > 0',b['count_full'],1))
    print('\nA matched case minus control, descriptive, n',int(mask[1].sum()))
    for k in ['delta_p','count_g0_minus_~','count_closure_delta','count_nonclosure','count_full','any_closure_delta','short_closure_delta']:
        row(k,(data[k][0]-data[k][1])[mask[1]])
    return d


def local():
    header('A local intervention'); print('forks.py',sha('forks.py'),'statistics121.py',sha('statistics121.py'))
    sites=sources(); n=sum(r[1]==0 for rr in sites.values() for r in rr)
    full={}; valid=t.zeros(2,n,dtype=t.bool); worst=0; trials=0; tests=0
    with gzip.open('forks.jsonl.gz','wt',encoding='utf8') as file:
        for j,entries in sorted(sites.items()):
            for i in range(0,len(entries),16):
                rows=entries[i:i+16]; test=i==0 and (not tests or j in (18,39,67,80)); tests+=int(test)
                p,q,tv,u,seq,e=fork(j,rows,test); worst=max(worst,e)
                mat,err=metrics(p,q,tv,u,seq); worst=max(worst,err)
                a,b=t.tensor([[row[1],row[0]] for row in rows]).T
                assert not valid[a,b].any(); valid[a,b]=True
                for k,v in mat.items():
                    if k not in full: full[k]=t.full((2,n),t.nan)
                    full[k][a,b]=v
                for (pair,mode,seed,prefix),pk,qk,tk,uk,draws in zip(rows,p.tolist(),q.tolist(),tv.tolist(),u.tolist(),seq.tolist()):
                    record=[pair,mode,seed,pk,qk,tk,uk,[[m.decode(chars) for chars in rep] for rep in draws]]
                    file.write(json.dumps(record,ensure_ascii=False)+'\n')
                trials+=len(rows)
            if j%10==0: stamp('local sites processed',trials)
    assert valid[0].all() and valid.sum()==trials
    gate('law reconstruction, support and local mediation sums',worst)
    print('sites checked vs reference in',tests,'batches; recorded',trials,'prefixes',trials*K,'stratified branches; forks.jsonl.gz',sha('forks.jsonl.gz'))
    print('forks.jsonl.gz records: pair,0=case/1=control,seed,p,q,TV,uniforms, continuations [rep][~,common,residual0,residual1]')
    with open('local.tsv','w') as f:
        print('pair','mode',*full,sep='\t',file=f)
        for aa,bb in valid.nonzero().tolist(): print(bb,aa,*[float(x[aa,bb]) for x in full.values()],sep='\t',file=f)
    print('local.tsv',sha('local.tsv'))
    calls=reportA(full,valid); end(); return calls

if __name__=='__main__':
    with open('local.log','w',buffering=1) as f,redirect_stdout(f): local()
