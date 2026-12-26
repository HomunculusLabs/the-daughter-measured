"""D27-repl-v, independent recomputation. Only own stock.py output goes into estimators.
Compare at the end with the worker's per-seed statistics. CPU under dpy, one thread.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import torch, math, hashlib, datetime
sys.path.insert(0,str(Path('../../tools').resolve()))
import common
src=Path('../20261225-burn-D27-repl')
sha=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
file=Path('recalc.log').open('w')
def log(*args):
    print(*args,file=file,flush=True); print(*args,flush=True)
def pin():
    w=sha(Path(common.WDIR)/'model.safetensors'); r=sha('PREREG.md')
    log(datetime.datetime.now().astimezone().isoformat(timespec='seconds'),'weights',w,'verifier prereg',r)
    assert w=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    assert r=='b65f294ea096625eb46a07451439f721b5f9c90a4b8e59efacddf06c8a3a1d6f'
pin(); torch.set_default_dtype(torch.float64)
m=common.load(threads=1)
mark,dot,you,love=m.encode('~。你愛'); assert mark==0
N=5000; T=80; V=len(m.vocab); R=2000
load=lambda fname:torch.load(fname,weights_only=True,map_location='cpu')

def total(i,w=None):
    v=torch.zeros(N)
    return v.index_add_(0,i,torch.ones(len(i)) if w is None else w.double())

def collation(seq):
    """Count pairs at start slot and exposures at *all* written slots incl final and ~."""
    d=torch.zeros_like(seq)
    for t in range(1,T+1): d[:,t]=d[:,t-1]*(seq[:,t-1]!=mark)+1
    distances=d[:,1:]
    hits=(seq[:,1:-1]==love)&(seq[:,2:]==you)
    stats={'hits':hits.sum(1),'tilde':(seq[:,1:]==mark).sum(1),'first40':(seq[:,1:41]==mark).any(1)}
    for lo,hi in ((1,2),(3,5),(6,10),(11,20),(21,40),(41,80)):
        eligible=distances.ge(lo)&distances.le(hi)
        stats[f'slots{lo}']=eligible.sum(1); stats[f'starts{lo}']=(eligible[:,:-1]&hits).sum(1)
    return stats

def close(v,z,loc):
    """Input: positive, unnormalized masses. Simulate pooling, unknown ban, temperature."""
    pool=v.scatter_add(-1,loc,z); pool[...,1]=0
    pool.pow_(1/.85)
    return pool[...,0]/pool.sum(-1)

def reroute(a,ii,tt,ids,follow):
    """Reconstruct shifted scores from key/query halves; all cyclic permutations except identity."""
    stats={}; err=drift=0.; shifts=0
    for t in range(41,T):
        for b in (tt==t).nonzero().flatten().split(36):
            if len(b)==0: continue
            n=len(b); stop=t+1
            key=a['k'][b,:stop]; query=a['q'][b]
            k1,k2=key.chunk(2,-1); q1,q2=query.chunk(2,-1)
            static=(k2*q2[:,None]).sum(-1)/math.sqrt(key.shape[-1])+m.W['position.2'][t,:stop]
            prev=(k1[:,:-1]*q1[:,None]).sum(-1)/math.sqrt(key.shape[-1])
            # A double tour of the previous-token scores gives all cyclic windows via unfold.
            cycle=torch.cat((prev,prev),1).unfold(1,t,1)[:,:t]
            shift=static[:,None,:]+torch.cat([torch.zeros(n,t,1),cycle],2)
            err=max(err,(shift[:,0]-a['z'][b,:stop]).abs().max().item())
            exp=shift.exp(); tot=exp.sum(2,keepdim=True)
            v=a['v'][b].exp(); vocab_sum=v.sum(1,keepdim=True)
            label=ids[b,:stop]; true=follow[b,:stop]
            g=tot[:,0]/(tot[:,0]+vocab_sum)
            lock=exp[:,1:]/tot[:,1:]*tot[:,:1]
            uni=torch.ones(n,1,stop)*(tot[:,:1]/stop)
            for tag,c in [('stock',exp[:,:1]),('uniform',uni),('fixed',lock),('rotated',exp[:,1:])]:
                nz=c.sum(2); gate=nz/(nz+vocab_sum)
                if tag in ('fixed','uniform'): drift=max(drift,(gate-g).abs().max().item())
                s=(c*true[:,None,:]).sum(2)/nz
                cl=close(v[:,None,:].expand(-1,c.shape[1],-1),c,label[:,None,:].expand(-1,c.shape[1],-1))
                for prefix,value in [('',cl),('gate_',gate),('match_',s)]:
                    name='rot_'+prefix+tag
                    if name not in stats: stats[name]=torch.empty(len(tt))
                    stats[name][b]=value.mean(1)
            shifts+=n*(t-1)
    log('Rotation all',len(tt),'queries',shifts,'nonzero shifts; score identity max err',err,'fixed/uniform raw gate drift',drift)
    assert err<1e-9 and drift<1e-9 and shifts==int((tt-1).sum())
    assert (stats['rot_stock']-a['p'][ii,tt,0,0]).abs().max()<1e-9
    return {k:total(ii,v) for k,v in stats.items()}

def interventions(a,do_rotation):
    seq=a['ids'][:,:-1]; period=seq==dot; i,t=period.nonzero(as_tuple=True)
    vis=torch.arange(T)[None]<=t[:,None]
    loc=seq[i]; matches=(loc.roll(1,dims=1)==dot)&vis; matches[:,0]=False
    yes=matches&(loc==mark); no=matches&~yes
    mixed=yes.any(1)&no.any(1)
    z=a['cp']; geo=m.W['position.2'][t,:T].exp()
    st={'mixed':total(i[mixed]),'everycopy':a['pooled'],'everytilde':a['markmass']}
    for k,x in [('score',z),('geom',geo)]:
        st[k]=total(i[mixed],(x*yes).sum(1)[mixed]/(x*matches).sum(1)[mixed])
    late=a['d'][i,t]>=41
    for name,which in [('all',torch.ones_like(late)),('late',late)]:
        avail=which&matches.any(1)
        st[name+'cand']=total(i[avail]); st[name+'matchmark']=total(i[avail],yes[avail].sum(1).double()/matches[avail].sum(1))
        st[name+'total']=total(i[which],z[which].sum(1)); st[name+'mark']=total(i[which],(z[which]*(loc[which]==mark)).sum(1))
    for name,x in [('tildeclose',a['edits'][:,0,0]),('newlineclose',a['edits'][:,1,0]),('tildeline',a['edits'][:,0,1]),('newlineline',a['edits'][:,1,1])]: st[name]=total(a['row'],x)
    st['sw_n']=total(a['row'])
    ii,tt=i[late],t[late]; labels=loc[late]; fol=matches[late]; gone=no[late]
    v,c=a['v'].exp(),a['z'].exp()
    ctrl=vis[late]&~fol&(labels!=mark)
    assert (ctrl.sum(1)>=gone.sum(1)).all()
    st['short']=total(ii,(ctrl.sum(1)<gone.sum(1)))
    # remove highest scoring k controls per row, then check the count and maximum excluded rank
    rank=c.masked_fill(~ctrl,-1).sort(dim=1,descending=True,stable=True).indices
    ranks=torch.arange(T).expand_as(rank)
    heavy=torch.zeros_like(ctrl).scatter_(1,rank,ranks<gone.sum(1,keepdim=True))
    assert (heavy.sum(1)==gone.sum(1)).all() and not (heavy&~ctrl).any()
    assert (close(v,c,labels)-a['p'][ii,tt,0,0]).abs().max()<1e-9
    for name,mask in [('heavy',heavy),('delete',gone)]:
        x=c.masked_fill(mask,0)
        st[name]=total(ii,close(v,x,labels)); st[name+'budget']=total(ii,x.sum(1)/(x.sum(1)+v.sum(1)))
    after=c.masked_fill(gone,0); f=after.sum(1,keepdim=True)/c.sum(1,keepdim=True)
    # In unnormalized exp units: scale original pointer by f to change budget only,
    # or divide retained positions by f to restore budget while changing only destinations.
    ds={'amount':total(ii,close(v,c*f,labels)),'where':total(ii,close(v,after/f,labels)),
        'both':st['delete'],'n':total(ii),'intact':total(ii,close(v,c,labels)),'B':total(ii,close(v,torch.zeros_like(c),labels))}
    if do_rotation:
        st.update(reroute(a,ii,tt,labels,fol))
    return st,ds

def compare(ref,given):
    old=load(src/ref)
    missing=set(given).difference(old); assert not missing,missing
    worst=max(((val.double()-old[k].double()).abs().max().item(),k) for k,val in given.items())
    log('Per-seed crosscheck',ref,'metrics',len(given),'max error',worst,'seeds',N)
    assert worst[0]<1e-9

def make_table(prefix):
    paths=load(prefix+'-paths.pt'); st={'one':torch.ones(N)}
    for arm,seq in paths.items():
        for key,x in collation(seq).items(): st[arm+key]=x
        if arm not in ('on','off'): continue
        rd=load(prefix+'-'+arm+'-stock.pt'); assert torch.equal(rd['ids'],seq)
        p=rd['p']; x=seq[:,:-1]; depth=rd['d'][:,:-1]
        for label,mask in [('all',x==dot),('early',(x==dot)&(depth<=5)),('late',(x==dot)&(depth>40))]:
            k=arm+label; st[k+'n']=mask.sum(1); st[k+'obs']=((seq[:,1:]==mark)&mask).sum(1)
            for j in (0,1): st[k+str(j)]=(p[:,:,j,0]*mask).sum(1)
        for label,tok in [('period',dot),('love',love)]:
            st[arm+label+'n']=(x==tok).sum(1)
            for j in range(3): st[arm+label+str(j)]=((p[:,:,0,j]-p[:,:,1,j])*(x==tok)).sum(1)
        for j in (0,1):
            st[arm+'entry'+str(j)]=p[:,:T-1,j,3].sum(1)
            st[arm+'exit'+str(j)]=(p[:,:,j,2]*(x==love)).sum(1)
        if arm=='on':
            extra,ds=interventions(rd,prefix=='new'); st.update(extra)
        del rd
    compare(prefix+'-by-seed.pt',st)
    if prefix=='new': compare('deletion-by-seed.pt',ds)
    st.update({f'del_{k}':v for k,v in ds.items()})
    return st

def bootstrap(st,seed):
    indices=torch.randint(0,N,(R,N),generator=torch.Generator().manual_seed(seed))
    table=torch.stack([v.double() for v in st.values()],1)
    boot=torch.empty((R+1,len(st))); boot[0]=table.sum(0)
    for j,block in enumerate(indices.split(100)):
        counts=torch.stack([torch.bincount(vec,minlength=N) for vec in block])
        boot[1+100*j:1+100*(j+1)]=counts.double()@table
    log('paired seed percentile bootstrap 95% resamples',R,'seed',seed)
    return dict(zip(st,boot.T))

def limits(x): return torch.quantile(x[1:],torch.tensor([.025,.975])).tolist()
def fmt(x,f='.4f'):
    l,r=limits(x); return f'{x[0]:{f}} [{l:{f}}, {r:{f}}]'
def ctr(x,f='.2f'): return format(x[0],f)
def share(a,b,c,d): return (.5*(b-c)/(d-a))+.5

def report(prefix):
    log('\nRECOMPUTED',prefix)
    st=make_table(prefix)
    b=bootstrap(st,322792000 if prefix=='new' else 20261224)
    def arr(k,lab): return [b[arm+k+str(j)]/b[arm+lab] for arm in ('on','off') for j in (0,1)]
    def pct(x): return fmt(100*x,'.2f')
    def pp(x): return fmt(100*x,'+.2f')
    counts=[int(b[arm+k][0]) for k in ['periodn','loven','laten'] for arm in ['on','off']]
    log('ON OFF period / love / late',*counts)
    a,r,c,d=arr('late','laten'); gap=r-a
    log('late A B C D %',*[pct(q) for q in (a,r,c,d)])
    log('late A-B, C-D, D-B, interaction pp',pp(a-r),pp(c-d),pp(d-r),pp(gap-d+c))
    direct=share(a,r,c,d)
    log('late routes',fmt(gap/(d-a)),fmt((d-c)/(d-a)),'direct',fmt(direct),'old precision',fmt(direct,'.2f'))
    log('all direct',fmt(share(*arr('all','alln'))),'early A-B pp',pp((b['onearly0']-b['onearly1'])/b['onearlyn']))
    h1=limits(a-r)[1]<0 and d[0]>a[0] and direct[0]>=2/3
    log('realized ON all/late and OFF late %',*[pct(b[k+'obs']/b[k+'n']) for k in ('onall','onlate','offlate')])
    for k in ('onperiod','onlove'):
        log('Δ ~ 。 你 after',k,*[pp(b[k+str(j)]/b[k+'n']) for j in range(3)])
    log('pooled raw mass on ~ overall, after period, late %',pct(b['everytilde']/b['everycopy']),*[fmt(100*b[k+'mark']/b[k+'total'],'.3f') for k in ('all','late')])
    log('mean continuation all/late %',*[fmt(100*(1-b[k+'matchmark']/b[k+'cand']),'.1f') for k in ('all','late')])
    actual,geo=[b[k]/b['mixed'] for k in ('score','geom')]
    log('mixed',int(b['mixed'][0]),'actual',fmt(actual),'position',fmt(geo),'delta',fmt(actual-geo,'+.4f'))
    h2=limits(actual-geo)[0]>0
    tt,nt,nn,tn=[b[k]/b['sw_n'] for k in ('tildeclose','newlineclose','newlineline','tildeline')]
    log('edits n',int(b['sw_n'][0]),'tilde close, newline close, newline line, line contrast pp',pp(tt),pp(nt),pp(nn),pp(nn-tn))
    n=b['onlaten']; rec=lambda v:(v-a)/gap
    cut=rec(b['delete']/n); ctrl=rec(b['heavy']/n)
    log('deletion/heavy recovery',fmt(cut),fmt(ctrl),'contrast',fmt(cut-ctrl),'gates',fmt(b['deletebudget']/n),fmt(b['heavybudget']/n),'short',int(b['short'][0]))
    h3=all(limits(z)[0]>0 for z in (tt,-nt,nn,nn-tn,cut-ctrl)) and cut[0]>=.5
    pairs=[]
    for wr in ['on','off']:
        for j in '01':
            entry=b[wr+'entry'+j]/(b['one']*(T-1)); exit=b[wr+'exit'+j]/b[wr+'loven']; pairs.append(entry.log()+exit.log())
    directlog=share(*pairs)
    log('log pair direct share',fmt(directlog),'original precision',fmt(directlog,'.2f'))
    rates=[]
    for arm in ('on','free','held','off'):
        count=b[arm+'hits']; stanzas=b[arm+'tilde']+b['one']; rate=count*1000/(T*b['one']); rates.append(rate)
        log('愛你',arm,'per 1000',fmt(rate,'.2f'),'per stanza',fmt(count/stanzas,'.3f'),'new marks per poem',fmt(b[arm+'tilde']/b['one'],'.2f'))
    for j in ('1','3','6','11','21','41'):
        on,off=[1000*b[k+'starts'+j]/b[k+'slots'+j] for k in ('on','off')]
        log('distance band starting',j,'per 1000 off-on',fmt(off-on,'+.2f'))
    boundary=share(*rates)
    log('boundary share',fmt(boundary),'original precision',fmt(boundary,'.2f'))
    h4=pairs[3][0]>pairs[0][0] and directlog[0]>=2/3 and rates[3][0]>rates[0][0] and boundary[0]<=1/3
    ok=list(map(bool,(h1,h2,h3,h4))); log('H1 H2 H3 H4 (including stricter original deletion CI contrast)',ok,str(sum(ok))+'/4')
    if prefix=='new':
        for kind in ('stock','rotated','fixed','uniform'):
            prob=b['rot_'+kind]/n; gate=b['rot_gate_'+kind]/n; matched=b['rot_match_'+kind]/n
            log(kind,'gate',fmt(gate),'matched',fmt(matched),'P(~)%',pct(prob),'restored',fmt(rec(prob),'+.4f'))
        power=(b['rot_match_stock']-b['rot_match_fixed'])/n
        log('routing sensitivity',fmt(power),'lower >0.30',limits(power)[0]>.3)
        vals=[b['del_'+k]/n for k in ('intact','amount','where','both')]
        fraction=share(*vals)
        log('deletion split intact gate route both %',*[fmt(100*v,'.3f') for v in vals])
        log('gate part',fmt(fraction),'lower >2/3',limits(fraction)[0]>2/3)
    pin()

with torch.inference_mode():
    report('new'); report('old')
log('Independent recomputation finished.')
