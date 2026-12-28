"""D188-v. Independent computation; run via the burn's dpy, then audit_report.py.
No imports from D188. replay.pt contains transient summaries on the matched pages, not weights.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import math, time, json, hashlib, csv, gzip, itertools, copy
from collections import defaultdict
from contextlib import redirect_stdout
import torch as t
import torch.nn.functional as F
here=Path(__file__).resolve().parent
assert Path.cwd()==here
sys.path.insert(0, str(here.parents[1]))
from tools.common import load, WDIR
src=here.parent/'20261227-burn-D188'
old=here.parent/'20261224-wave5-D42'
model=Path(WDIR)/'model.safetensors'
N=1024
seed=1882712000
names=('LF','~','我','ordinary')
probcols=('total','vocabulary','copied','redirected','uniform','copiedAfterDot','otherCopy','budget','floor','aim')
clock=time.monotonic()
err=defaultdict(float)
def check(name,delta):
    x=delta.abs().max().item()
    assert x<1e-9,(name,x)
    err[name]=max(err[name],x)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pins():return {p.name:digest(p) for p in [model,model.with_name('config.json'),model.parents[2]/'daughter.py',*sorted(src.iterdir())] if p.is_file()}
def info(*args): print('seconds %.1f'%(time.monotonic()-clock),*args,flush=True)

def norm(x):return x*t.rsqrt(1e-6+x.square().mean(-1,keepdim=True))
def ff(x,l):
    h=F.linear(norm(x),W['layers.%d.first'%l]).clamp_min(0)
    return F.linear(h,W['layers.%d.second'%l])+x

def delayed(keys):
    k=keys.clone()
    k[:,0,:64]=0
    k[:,1:,:64]=keys[:,:-1,:64]
    return k

def att(x,l,j,last=False):
    # For mixed prefixes K,V are computed from an explicit concatenation of past and current rows.
    n=x.shape[1]; a=f'layers.{l}.heads.{j}.'
    query=x[:,-1:] if last else x
    q=F.linear(query,W[a+'q'])
    k=delayed(F.linear(x,W[a+'k']))
    v=F.linear(x,W[a+'v'])
    pos=W['position.'+str(j)][:n,:n].clone()
    pos[t.triu_indices(n,n,1).unbind()]=-math.inf
    scores=t.bmm(q,k.mT)*(128**-.5)+pos[-q.shape[1]:]
    return F.linear(t.bmm(scores.softmax(-1),v),W[a+'o'])

def final(x,last=False):
    h=norm(x)
    residual=x[:,-1:] if last else x
    return norm(ff(residual+att(h,1,0,last)+att(h,1,1,last),1))

def labelscores(u):
    n=u.shape[1]
    q=F.linear(u[:,-1],W['pointer.q'])
    keys=delayed(F.linear(u,W['pointer.k']))
    v=F.linear(u[:,-1],output)+W['bias'][n-1]
    s=t.einsum('btd,bd->bt',keys,q)*(128**-.5)+W['position.2'][n-1,:n]
    return v,s,q,keys

def history(ids,verify):
    # Cache only ordinary causal results for the two possible uniform prefixes.
    xs=[]; us=[]
    for offset in range(0,len(ids),32):
        page=ids[offset:offset+32]; x=emb[page]; h=norm(x)
        no=x+att(h,0,1); yes=no+att(h,0,0)
        lower=t.stack([ff(yes,0),ff(no,0)])
        upper=final(lower.flatten(0,1)).reshape_as(lower)
        xs.append(lower); us.append(upper)
        if verify:
            for a,obj in enumerate((m,muted)):
                cache={}; lp=obj.forward(page,cache)
                u=upper[a]; width=page.shape[1]
                q=F.linear(u,W['pointer.q']); k=delayed(F.linear(u,W['pointer.k']))
                p=t.bmm(q,k.mT)*(128**-.5)+W['position.2'][:width,:width]
                p.masked_fill_(t.ones_like(p,dtype=t.bool).triu(1),-math.inf)
                v=F.linear(u,output)+W['bias'][:width]; both=t.cat([v,p],dim=-1).softmax(-1)
                check('all slots vs forward '+str(a),cache['copy']-both[:,:,384:])
                pred=both[:,:,:384].scatter_add(-1,page[:,None].expand_as(p),both[:,:,384:])
                check('all labels vs forward '+str(a),lp.exp()-pred)
                if a==0:
                    # Teacher-forced exact regeneration: if each draw agrees, its input prefix is also correct.
                    lp[:,:,1]=-math.inf
                    sampler=(lp/.85).softmax(-1)
                    for j,rows in enumerate(sampler):
                        g=t.Generator().manual_seed(seed+offset+j)
                        draws=t.cat([t.multinomial(row,1,generator=g) for row in rows])
                        assert t.equal(draws,t.tensor(m.encode(text[offset+j][1:])))
    return t.cat(xs,1),t.cat(us,1)

def arms(low,high,idx,n):
    b=len(idx)
    # Order stock, past-off, current-off, both-off. In each homogeneous prefix all earlier
    # layer-1 outputs are causal, thus reusable; mixed last rows see their literal input matrix.
    prior=low[:,idx,:n-1]; now=low[:,idx,n-1:n]
    mixed=t.cat([t.cat((prior[1],now[0]),1),t.cat((prior[0],now[1]),1)])
    left,right=final(mixed,True).chunk(2)
    on,off=high[:,idx,:n]
    states=t.cat((on,t.cat((off[:,:-1],left),1),t.cat((on[:,:-1],right),1),off))
    return [w.reshape(4,b,*w.shape[1:]) for w in labelscores(states)]

def diff(z):return (z[3]-z[1])-(z[2]-z[0])
def additive(z):return z[1]+z[2]-z[0]

def detail(ids,v,s,q,k):
    b,n=ids.shape
    indicator=target[ids]; cnt=indicator.sum(1); freq=cnt/n
    follows=t.zeros_like(ids,dtype=t.bool); follows[:,1:]=ids[:,:-1]==dot
    def group(weights): return t.einsum('bn,bnj->bj',weights,indicator)
    def read(logits,scores,dummy=False):
        # Two separately normalized distributions, combined with a sigmoid. Independent of
        # the worker's concatenated softmax and scatter. No masked future positions here.
        g=(scores.logsumexp(-1)-logits.logsumexp(-1)).sigmoid()[:,None]
        f=logits.softmax(-1)@target; c=group(scores.softmax(-1))
        a=(1-g)*f; w=g*scores.softmax(-1); r=g*c; total=a+r
        after=group(w*follows); red=a
        if dummy:
            vprob=(1-g)*logits.softmax(-1)
            orig=vprob.scatter_add(1,ids,w)
            check('label aggregate',orig@target-total)
            columns=[]
            for j in range(4):
                move=indicator[:,:,j].bool(); newidx=t.where(move,384,ids)
                cp=t.zeros((b,385)).scatter_add_(1,newidx,w)
                check('per-label reroute mass',cp[:,-1]-r[:,j])
                check('per-label reroute budget',cp.sum(1)-g.flatten())
                revised=cp[:,:384]+vprob
                check('other labels unchanged',(revised-orig)[:,~target[:,j].bool()])
                columns.append(revised@target[:,j])
            red=t.stack(columns,1)
            check('reroute residual',red-a)
        return t.stack([total,a,r,red,a+g*freq,after,r-after,g.expand_as(a),f,c],-1)
    # Compute X as the excess of the product of additive states over additive products,
    # independently for each key half. Compute Up by subtracting the additive-state product.
    def prod(pair):return (pair[0][...,None,:]*pair[1]).sum(-1)*(128**-.5)
    def excess(sl):
        z=q[...,sl]; y=k[...,sl]
        return prod((additive(z),additive(y)))-additive(prod((z,y)))
    xL=excess(slice(0,64)); xR=excess(slice(64,None)); X=xL+xR
    check('products by expansion',X-prod((q[2]-q[0],k[1]-k[0]))-prod((q[1]-q[0],k[2]-k[0])))
    check('historical keys current-independent',k[2,:,:-1]-k[0,:,:-1]);check('historical keys conditional',k[3,:,:-1]-k[1,:,:-1])
    check('self delayed current-independent',k[2,:,-1,:64]-k[0,:,-1,:64]);check('self delayed conditional',k[3,:,-1,:64]-k[1,:,-1,:64])
    up=prod((q[3],k[3]))-prod((additive(q),additive(k)))
    check('score split',up+X-diff(s))
    data={'count':cnt,'scoreV':(diff(v)@target)/target.sum(0)}
    for part,values in zip(('scorePtr','scoreX','scoreXdelay','scoreXdirect','scoreUp'),(diff(s),X,xL,xR,up)):
        data[part]=group(values)/cnt.clamp_min(1)
    y=t.stack([read(*pair,True) for pair in zip(v,s)])
    for key,val in zip(('Y00','Y10','Y01','Y11'),y):data[key]=val
    # Evaluate the restricted permutations of the four individual corrections rather than
    # applying precomputed Shapley formulas. Save edgewise budget/conditional contributions too.
    va,sa=additive(v),additive(s)
    coal={0:read(va,sa,True),15:y[3]}
    def outcome(mask):
        if mask not in coal:
            l=v[3] if mask&4 else va
            p=sa+(xL if mask&1 else 0)+(xR if mask&2 else 0)+(up if mask&8 else 0)
            coal[mask]=read(l,p)
        return coal[mask]
    r=coal[0]+y[0]-y[1]-y[2]
    data.update(Yadd=coal[0],I=diff(y),R=r,D=y[3]-coal[0])
    for key,mask in [('R+Xalone',3),('R+Ualone',12)]:data[key]=outcome(mask)+y[0]-y[1]-y[2]
    def edge(a,b):
        z,w=outcome(a),outcome(b)
        g0,f0,c0=z[:,:,7:].unbind(2); g1,f1,c1=w[:,:,7:].unbind(2)
        mix=(g0+g1)/2
        via_g=(g1-g0)*(c0+c1-f0-f1)/2; via_c=mix*(c1-c0); via_f=(1-mix)*(f1-f0)
        check('edge sum',via_g+via_c+via_f-(w-z)[:,:,0])
        return t.cat([w-z,t.stack([via_g,via_c,via_f,g1-g0],2)],2)
    groups={'X':(1,2),'U':(4,8)}; part={1:'Xdelay',2:'Xdirect',4:'Uv',8:'Up'}
    contributions=defaultdict(list)
    for order in itertools.permutations(groups):
        start=0
        for branch in order:
            end=start+sum(groups[branch]);contributions[branch].append(edge(start,end))
            for i,j in itertools.permutations(groups[branch]):
                contributions[part[i]].append(edge(start,start+i));contributions[part[j]].append(edge(start+i,end))
            start=end
    for key,rows in contributions.items():
        z=t.stack(rows).mean(0); data[key]=z[:,:,:10]; data['cross'+key]=z[:,:,10:]
    check('nested sum',data['D']-data['Uv']-data['Up']-data['Xdirect']-data['Xdelay'])
    check('outer sum',data['D']-data['X']-data['U'])
    for key,end in [('I',y[3]),('R',coal[0])]:
        joint=t.stack([*y[:3],end]); g,f,c=joint[:,:,:,7:].unbind(3)
        floor=(1-g[0])*diff(f); aim=g[0]*diff(c)
        fixed=diff((1-g[0])*f+g[0]*c); budget=diff(joint[:,:,:,0])-fixed
        base=diff(g*c[0]+(1-g)*f[0]); mixed=diff((g-g[0])*((c-c[0])-(f-f[0])))
        check('stock budget decomposition',budget-base-mixed)
        data['budget'+key]=t.stack([floor,aim,base,mixed,fixed,budget],2)
    ga,fa,ca=coal[0][:,:,7:].unbind(2); gx,fx,cx=coal[3][:,:,7:].unbind(2)
    off=(y[0]-y[1]-y[2])[:,:,0]
    budget=(1-gx)*fa+gx*ca; aim=(1-ga)*fx+ga*cx
    data['R+XbudgetOnly']=off+budget; data['R+XaimOnly']=off+aim
    check('unchanged floor',fx-fa)
    shift=(sa+X).logsumexp(1,True)-sa.logsumexp(1,True)
    check('budget crossing',read(va,sa+shift)[:,:,0]-budget)
    check('aim crossing',read(va,sa+X-shift)[:,:,0]-aim)
    return data

def evaluate(strings,fresh):
    ids=t.tensor([m.encode(s[:80]) for s in strings]); pages,ts=t.where(ids==dot)
    assert (ids!=1).all()
    low,high=history(ids,fresh)
    info('complete causal histories',len(ids),'all seeds replayed' if fresh else 'anchor')
    result={}; i0=t.empty(len(pages))
    meta=[]
    for a,j in zip(pages.tolist(),ts.tolist()):
        st=strings[a][:j];meta.append((a,j,st.count('\n'),st.count('。\n'),st.count('。~')))
    meta=t.tensor(meta)
    for pos in ts.unique().tolist():
        n=pos+1
        for rows in t.where(ts==pos)[0].split(96):
            idx=pages[rows]; context=ids[idx,:n]
            v,s,q,k=arms(low,high,idx,n)
            joint=t.cat([v,s],dim=-1).softmax(-1)
            lfprob=joint[:,:,lf]+(joint[:,:,384:]*(context==lf)).sum(-1)
            i0[rows]=diff(lfprob)
            if fresh:
                chunk=detail(context,v,s,q,k)
                check('independent LF shared readout',diff(lfprob)-chunk['I'][:,0,0])
                for key,z in chunk.items():
                    if key not in result:result[key]=t.empty((len(pages),*z.shape[1:]))
                    result[key][rows]=z
    if not fresh:
        assert len(i0)==28580
        ref=(src.parent/'20261227-burn-D119/output.txt').read_text()
        for label,sel in [('noLF',meta[:,2]==0),('hasLF',meta[:,2]>0)]:
            v=100*i0[sel].mean().item(); line=next(line for line in ref.splitlines() if line.startswith('A/'+label+' I '))
            assert line.split()[2]==f'{v:+.4f}' and f'got {v:+.7f} pp' in log
            print('D119 A',len(i0),label,'n',sel.sum().item(),'LF interaction pp',f'{v:+.7f}',line)
        info('anchor complete')
    else:
        assert all(z.isfinite().all() for z in result.values())
        info('fresh recomputed',len(i0),'stops')
        return result,meta

def verify_sites(out,meta):
    with gzip.open(src/'sites.tsv.gz','rt',encoding='utf-8') as f:
        reader=csv.reader(f,delimiter='\t'); hdr=next(reader)
        assert hdr[:6]==['seed','t','nLF','nDotLF','nDotTilde','target']
        expected={a+'_'+col for a in ('Y00','Y10','Y01','Y11','Yadd','I','R','D','X','U','Xdelay','Xdirect','Uv','Up','R+Xalone','R+Ualone') for col in (probcols if a in ('I','R') else probcols[:3])}
        assert len(hdr[6:])==len(expected) and set(hdr[6:])==expected
        want=t.stack([out[a][:,:,probcols.index(col)] for a,col in [k.split('_') for k in hdr[6:]]],-1).flatten(0,1)
        buf=[];done=0
        for page,pos,n,n1,n2 in meta.tolist():
            for tag in names:
                row=next(reader)
                assert row[:6]==[str(page+seed),str(pos),str(n),str(n1),str(n2),tag]
                buf.append(list(map(float,row[6:])))
            if len(buf)>=1024:
                check('sites.tsv.gz vs new code',t.tensor(buf)-want[done:done+len(buf)])
                done+=len(buf);buf=[]
        if buf:check('sites.tsv.gz vs new code',t.tensor(buf)-want[done:])
        assert next(reader,None) is None and done+len(buf)==len(want)
        print('verified sites.tsv.gz metadata, targets and numeric values, rows',len(want),'columns of values',len(expected),'cells',want.numel())

def main():
    global W,emb,output,m,muted,lf,dot,text,target,log
    t.set_grad_enabled(False);t.set_default_dtype(t.float64); t.set_num_threads(1)
    before=pins();print('D188-v start',before);print('verifier PREREG',digest(here/'PREREG.md'))
    assert before[model.name]=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    assert before['PREREG.md']=='0493e3eefb163349ae816b42b5bfaddba47a409263ac7219b5c9732f9b8a50ec'
    log=(src/'output.txt').read_text(); assert all(log.count(before[p])>=2 for p in ['PREREG.md','analyze.py','fresh.jsonl','sites.tsv.gz','SUPPLEMENT.md','cross.py','model.safetensors','config.json','daughter.py'])
    m=load(threads=1);W=m.W;assert t.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==t.float64
    muted=copy.deepcopy(m); muted.W['layers.0.heads.0.o'].zero_()
    emb=W['input.word'].T+W['descriptors'].T@W['input.meaning'].T
    output=W['output.word'].T+W['descriptors'].T@W['output.meaning'].T
    lf,dot=m.encode('\n。');target=t.tensor([[c=='\n',c=='~',c=='我',c not in ' ＊，。？！\n~'] for c in m.vocab],dtype=t.float64)
    print('CPU threads',t.get_num_threads(),'float64','target counts',target.sum(0).tolist(),'L0H0 and both L1 heads, 128 width, shifted first 64 coordinates')
    ritual=m.generate('~',80,temperature=.85,seed=20261227);assert ritual+'\n'==(src/'poem.txt').read_text() and repr(ritual) in log
    print('ritual 20261227 verified',repr(ritual))
    rows=[json.loads(z) for z in (src/'fresh.jsonl').read_text().splitlines()]; assert len(rows)==N
    text=[z['text'] for z in rows]
    assert all(z=={'seed':seed+j,'text':text[j]} and len(text[j])==81 and text[j][0]=='~' and m.decode(m.encode(text[j]))==text[j] for j,z in enumerate(rows))
    pages={s[:80] for s in text}; assert len(pages)==N
    print('D188 stock',N,'pages, 80 draws from ~, temperature 0.85, ＊ banned; t=0–79; seed',seed,'to',seed+N-1)
    for j in [10,222,483,739,963]: assert m.generate('~',80,temperature=.85,seed=seed+j)==text[j]
    print('direct generate replay verified indices',10,222,483,739,963)
    for a,n in [('on',2048),('fresh-on',1024)]:
        f=old/('poems-'+a+'.jsonl.gz'); assert digest(f) in log
        with gzip.open(f,'rt') as fp:st=[json.loads(next(fp)) for _ in range(n)]
        clash=pages.intersection(x[:80] for x in st);assert not clash
        print('D42',a,n,'overlap',len(clash),digest(f))
        if a=='on':evaluate(st,False)
    data,meta=evaluate(text,True)
    verify_sites(data,meta)
    for name,value in err.items(): print('max error',name,'%.10g'%value)
    assert before==pins()
    print('end source pins unchanged weights',digest(model),'PREREG',digest(src/'PREREG.md'))
    t.save((meta,data,before),here/'replay.pt')
    info('PASS independent model and artifact comparison')

if __name__=='__main__':
    with open('model-check.txt','w',buffering=1) as f, redirect_stdout(f):main()
