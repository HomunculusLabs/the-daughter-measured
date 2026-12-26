"""D98-v. Rebuild the model with a shared causal prefix and a matrix of suffix branches.
The D98 implementation is never imported. Each suffix is processed in parallel, not a
KV token-at-a-time reader. Each coupled continuation is verified by checking all of
its conditional draws against the winning exponential clocks. Free hybrid draws use
the clean history only as long as its sampled tokens agree, then use stock forward.
"""
import sys
sys.dont_write_bytecode=True
from checks import *
from check_pairs import recount,stats
from collections import defaultdict
from math import sqrt
import itertools
m=model()
import torch as t
W=m.W; idx=m.id; D=128; V=384
Q=idx['？'];P=idx['。'];E=idx['！'];NL=idx['\n'];I=idx['我']
assert (m.c['width'],len(idx))==(D,V)
emb=(W['input.word']+W['input.meaning']@W['descriptors']).t()
unemb=W['output.word']+W['output.meaning']@W['descriptors']
assert t.equal(emb,m.embed) and t.equal(unemb,m.unembed.t())
for ch in ['？','！']:
    dist=(W['descriptors'][:,idx[ch]]-W['descriptors'][:,P]).abs().max().item()
    own=(emb[idx[ch]]-emb[P]).norm().item()
    print('sign',ch,'descriptor diff',dist,'embedding norm %.6f'%own)
    assert dist==0 and f'own input distance {own:.6f}' in log
heads=['L0H0','L0H1','L1H0','L1H1']
slots=['Emb',*heads,'M0','M1','ptr','id','heads']

def unit(x):return x*t.rsqrt(x.square().sum(-1,keepdim=True)/D+1.e-6)
def mm(x,key):return t.nn.functional.linear(x,W[key])
def lag(x,first):return t.cat([t.cat((first,x[...,:-1,:64]),dim=-2),x[...,64:]],dim=-1)
def causal(s,kind,pre,n):
    bias=W[f'position.{kind}'][pre:pre+n,:pre+n]
    return (s/sqrt(D)+bias).masked_fill(t.ones_like(bias,dtype=t.bool).triu(diagonal=pre+1),-t.inf)

def prefix(ids):
    # Store pre-projection keys with a lagged first half and the prefix's reserved half-row.
    bank={'ids':ids}; h=emb[ids]; L=ids.shape[1]
    for i in range(3):
        x=unit(h); name=f'layers.{i}'; residual=t.zeros_like(h)
        for j in (range(2) if i<2 else (2,)):
            a=f'{name}.heads.{j}' if i<2 else 'pointer'
            k=mm(x,a+'.k'); keys=lag(k,t.zeros_like(k[:,:1,:64])); val=None
            if i<2:
                val=mm(x,a+'.v'); score=causal(t.bmm(mm(x,a+'.q'),keys.transpose(1,2)),j,0,L)
                residual+=mm(t.bmm(score.softmax(-1),val),a+'.o')
            bank[a]=(keys,k[:,-1:,:64],val)
        if i<2:
            h=h+residual
            h=h+mm(mm(unit(h),name+'.first').clamp_min(0),name+'.second')
    return bank

def tail(bank,ids,patch=None,source=None,mode='patch'):
    # [poems, branches, tokens]. Prefix is shared even between counterfactuals.
    B,A,T=ids.shape; L=bank['ids'].shape[1];writes={}
    def store(tag,z):
        if patch==tag or (patch=='heads' and tag in heads):z=source[tag][:,[1,0,3,2]]
        if mode=='patch':writes[tag]=z
        return z
    h=store('Emb',emb[ids])
    for i in range(3):
        x=unit(h);name=f'layers.{i}';adds=[]
        for j in (range(2) if i<2 else (2,)):
            a=f'{name}.heads.{j}' if i<2 else 'pointer'
            key,first,val=bank[a]; q=mm(x,a+'.q')
            sk=lag(mm(x,a+'.k'),first.unsqueeze(1).expand(-1,A,-1,-1))
            before=t.bmm(q.flatten(1,2),key.transpose(1,2)).view(B,A,T,L)
            inside=q@sk.transpose(-1,-2)
            scores=causal(t.cat((before,inside),dim=-1),j,L,T)
            if i<2:
                att=scores.softmax(-1)
                ctx=t.bmm(att[...,:L].reshape(B,A*T,L),val).view(B,A,T,D)+att[...,L:]@mm(x,a+'.v')
                adds.append(store(f'L{i}H{j}',mm(ctx,a+'.o')))
        if i<2:
            h=h+(adds[0]+adds[1]);ff=mm(mm(unit(h),name+'.first').relu(),name+'.second')
            h=h+store('M'+str(i),ff)
    vocab=x@unemb+W['bias'][L:L+T]
    pointer=store('ptr',scores)
    mass=t.cat([vocab,pointer],dim=-1).softmax(-1)
    labels=t.cat((bank['ids'].unsqueeze(1).expand(-1,A,-1),store('id',ids)),dim=-1)
    def move(where):return mass[...,:V].scatter_add(-1,where[:,:,None,:].expand(-1,-1,T,-1),mass[...,V:])
    p=move(labels)
    if mode=='patch':return p,writes
    if mode=='U':
        # Separate scoring for pointer-disabled draws and for both crossed slot labels.
        alt=labels.clone();alt[:,0,L]=P;alt[:,1,L]=Q
        return t.cat([p[:,:3],vocab[:,3:].softmax(-1),move(alt)[:,:2]],dim=1)
    return p

def sampled(p):
    # After masking ＊, normalized p^(1/T).
    w=p.pow(1/.85);w[...,1]=0
    return w/w.sum(-1,keepdim=True)

def tv(x,y):return t.linalg.vector_norm(x-y,ord=1,dim=-1)/2

def race(p,clocks):
    # maximizing log(p)/temperature - log(clock) directly avoids a second softmax
    scores=p.log()/.85-clocks[:,None].log();scores[...,1]=-t.inf
    return scores.argmax(-1)

def show(x):
    a=x.mean().item();e=x.std().item()/sqrt(x.numel());return f'{a:.5f} [{a-1.96*e:.5f}, {a+1.96*e:.5f}]'

def check_ref():
    mx=0;count=0
    for L in (2,9,27,48,73):
        page=t.tensor([m.encode(('~我愛你。你還在嗎？我也來。'*8)[j:j+L]) for j in range(2)])
        br=t.tensor([m.encode(k+'\n還來嗎？') for k in '？。！。'])[None].expand(2,-1,-1)
        bank=prefix(page);a,w=tail(bank,br);full=t.cat((page[:,None,:].expand(-1,4,-1),br),-1).flatten(0,1)
        c={};clean=m.forward(full,cache=c)[:,L:].exp().view_as(a)
        mx=max(mx,(clean-a).abs().max().item());count+=a.numel()//V
        # null swaps with two equal period branches, and a stock mass reallocation check
        b,_=tail(bank,br,'id',w)
        assert t.equal(a[:,1],a[:,3])
        mass=c['copy'][:,L:,L].reshape(2,4,-1);moved=clean.clone()
        moved[:,0,:,Q]-=mass[:,0];moved[:,0,:,P]+=mass[:,0]
        mx=max(mx,(moved[:,0]-b[:,0]).abs().max().item())
        null=br[:,[1,1,1,1]];p,z=tail(bank,null)
        for tag in slots:
            p2,_=tail(bank,null,tag,z);assert t.equal(p,p2)
    print('independent suffix vs stock and scatter gate, rows',count,'max abs error',mx,'identity swaps PASS',flush=True);assert mx<1.e-9

M=defaultdict(list)
def mechanism(bank):
    B=len(bank['ids']);signs=t.tensor([[Q,NL],[P,NL],[E,NL],[P,NL]])[None].expand(B,-1,-1)
    p,w=tail(bank,signs);p=sampled(p);truth=tv(p[:,::2],p[:,1::2]);M['tv'].append(truth)
    opp=p[:,[1,0,3,2]]
    for key in slots:
        q=sampled(tail(bank,signs,key,w)[0]);moved=tv(q,p);left=tv(q,opp)
        M[key].append((moved[:,::2]+moved[:,1::2])*.5)
        M['left'+key].append((left[:,::2]+left[:,1::2])*.5)

def mech_results():
    d={k:t.cat(v) for k,v in M.items()};assert d['tv'].shape==(4096,2,2)
    for name,j,k in [('U',0,0),('U！vs。',1,0),('U+newline',0,1)]:
        base=d['tv'][:,j,k];txt=f'READING {name} n {len(base)} post-sampling TV {show(base)}'
        print(txt);assert txt in log,txt
        for key in slots:
            move=d[key][:,j,k]; atten=100*(1-float(d['left'+key][:,j,k].mean()/base.mean()))
            msg=f'{name} swap {key:7s} movement={show(move)}';sign=f'attenuation={atten:+.2f}%'
            print(msg,sign);assert any(msg in line and sign in line for line in log.splitlines()),(msg,sign)
    real=d['tv'][:,0,0];test=float(real.mean()-1.96*real.std()/sqrt(len(real)))>.05
    print('TV clears 0.05',test)
    for key in heads+['M0','M1','id']:
        delta=(d['ptr']-d[key])[:,0,0]
        txt=f'D: ptr minus {key} movement {show(delta)}';print(txt);assert txt in log
        test=test and float(delta.mean()-1.96*delta.std()/sqrt(len(delta)))>0
    for key in heads:
        txt=f'U sign control movement difference {key} {show(d[key][:,0,0]-d[key][:,1,0])}';print(txt);assert txt in log
    print('D',test,flush=True)

hybrid=[];calls=0;actual=0;steps=0

def expand(d,s,sign,reward,noise):
    # Generate remaining positions from scratch only for paths that diverged
    # before a line was finished. The prefix on each such path is its own output.
    global calls,steps
    buf=m.encode(d['prefix'])+[sign]; col=d['position'];calls+=1
    while len(s)<16 and next(lines(s),None) is None:
        c={};p=m.forward(t.tensor([buf+m.encode(s)]),cache=c)[0,-1].exp()
        amount=c['copy'][0,-1,col];p[sign]-=amount;p[reward]+=amount
        scores=p.clamp_min(0).log()/.85-noise[len(s)].log();scores[1]=-t.inf
        s+=m.vocab[int(scores.argmax())];steps+=1
    return s

def coupled(batch,bank,z,grp):
    global actual
    arms=['q','d']; syms=[Q,P]
    if grp=='U':arms+=['ex','qoff','doff'];syms+=[E,Q,P]
    def test(bb,pp,gg,ks,signs,mode):
        global actual
        y=t.tensor([[m.encode(d[k]) for k in ks] for d in bb]);assert y.shape[-1]==16
        block=t.cat((t.tensor(signs)[None,:,None].expand(len(bb),-1,-1),y[...,:-1]),dim=-1)
        probs=tail(pp,block,mode=mode);guessed=race(probs,gg)
        assert t.equal(guessed[:,:len(ks)],y),(bb[0]['seed'],ks,(guessed[:,:len(ks)]!=y).nonzero()[:10])
        actual+=len(bb)*len(ks)
        if mode!='U':return
        for i,d in enumerate(bb):
            endings=[]
            for j,(arm,sign,reward) in enumerate([('q',Q,P),('d',P,Q)]):
                text=d[arm]; alt=m.decode(guessed[i,len(ks)+j].tolist())
                split=next((u for u in range(16) if alt[u]!=text[u]),16)
                # The sampled prefix through this first changed token is exact by causality.
                s=alt[:split+1]
                if len(s)<16 and next(lines(s),None) is None:s=expand(d,s,sign,reward,gg[i])
                endings.append(s)
            hybrid.append([endpoint(d['source'],tailtext) for tailtext in (d['q'],*endings,d['d'])])
    test(batch,bank,z,arms,syms,grp)
    if grp=='U':
        keep=[i for i,d in enumerate(batch) if d['source'].endswith('嗎')]
        if keep:
            test([batch[i] for i in keep],prefix(bank['ids'][keep,:-1]),z[keep],['minusq','minusd'],[Q,P],'minus')

def hy_results():
    print('hybrids',len(hybrid),'diverging before completion requiring extra stock calls:',calls,'paths',steps,'tokens')
    assert len(hybrid)==4096
    for k,key in [(6,'qsign'),(1,'Q'),(2,'diffQ'),(3,'我'),(4,'uptake')]:
        tup=[[int(entry[k]) for entry in item] for item in hybrid]
        read=[(a-c+b-d)/2 for a,b,c,d in tup];copy=[(a-b+c-d)/2 for a,b,c,d in tup];total=[a-d for a,b,c,d in tup]
        assert all(x+y==z for x,y,z in zip(read,copy,total))
        base=' '.join(f'{100*sum(v)/len(v):.3f}%' for v in zip(*tup))
        txt=f'{key} {base} total {ci(*stats(total))} input {ci(*stats(read))} slot {ci(*stats(copy))}'
        print(txt);assert txt in log,txt

def run():
    recount();check_ref();tick('stock validated')
    g=t.Generator().manual_seed(98026)
    for grp in ('U','S'):
        n=0;last=0
        for j,gg in itertools.groupby(rows(grp),lambda item:item['position']):
            ls=list(gg)
            for ofs in range(0,len(ls),64):
                batch=ls[ofs:ofs+64];z=t.empty(len(batch),16,V,dtype=t.float64).exponential_(generator=g)
                page=t.tensor([m.encode(row['prefix']) for row in batch]);assert page.shape[1]==j
                bank=prefix(page)
                if grp=='U':mechanism(bank)
                coupled(batch,bank,z,grp);n+=len(batch)
            if n>=last+400:tick(grp,n,'through sign position',j,'verified continuations',actual,'stock fallback tokens',steps);last=n
        tick(grp,n,'done')
        if grp=='U':mech_results();hy_results()
    print('all paired 16-token arms from weights',actual,'tokens',actual*16)
    gate('END');tick('REPLAY COMPLETE: all pairs, patches, and hybrids agree')

if __name__=='__main__':run()
