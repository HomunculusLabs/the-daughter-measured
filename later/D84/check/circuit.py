"""D84-v. Independent last-site patching with equal-length batches.
B x scenarios x feature. Unlike the worker, retain sign self-copy through the
joint vocab+pointer normalization for every evaluation. Derive the head OV
map up front. Same immutable prefix throughout; swap post-ReLU activations.
"""
import sys
sys.dont_write_bytecode=True
import itertools, math, random, collections
import torch
from torch.nn.functional import linear
from intake import NON,img,record
from types import SimpleNamespace

HEAD=['L0H0','L0H1','L1H0','L1H1']
PLAY=['input','L0H0','L0H1','MLP0','L1H0','L1H1','MLP1']
units=[f'L{j//128}n{j%128}' for j in range(256)]

def setup(model):
    global m,W,ov,seq,images,words,people,other,unnamed,players,perm
    m=model;W=m.W; seq=[f'layers.{h//2}.heads.{h%2}' for h in range(4)]+['pointer']
    ov=[W[k+'.o'] @ W[k+'.v'] for k in seq[:-1]]
    member=lambda s:torch.tensor([c in s for c in m.vocab])
    tag=lambda ix:(W['descriptors'][ix]>.3).any(dim=0)
    images=member(img);words=~member(NON);people=member('我你妳君')
    other=tag([30,31,46,89,91])&~images;unnamed=images&~member('月花梨枝')
    assert torch.equal(images,tag([*range(32,39),92]) | member('月花雪風雨雲星霜春秋冬山水夜晚梨桃荷蝶'))
    assert torch.equal(W['descriptors'][:,m.id['~']],W['descriptors'][:,m.id['。']]);assert int(other.sum())==40
    assert torch.equal(W['descriptors'][:,m.id['~']],W['descriptors'][:,m.id['\n']])
    # Compute the marginal-coefficient table by a literal walk over every permutation.
    players=torch.tensor([[int(bool(mask & (1<<b))) for b in range(7)] for mask in range(128)],dtype=torch.float64)
    counts=[[0]*7 for _ in range(128)]
    for order in itertools.permutations(range(7)):
        front=0
        for h in order:
            counts[front][h]-=1;front|=1<<h;counts[front][h]+=1
    perm=torch.tensor(counts,dtype=torch.float64)/math.factorial(7)
    assert (players.T@perm-torch.eye(7)).abs().max()<1e-12
    record('Model constraints:',int(images.sum()),'images;',int(words.sum()),'words;',int(other.sum()),'other things; equal sign descriptors. Shapley permutations',math.factorial(7),'subsets',len(players))

def norm(v):return v*torch.rsqrt(v.square().mean(-1,keepdim=True)+1e-6)
def relu(layer,v):return linear(norm(v),W['layers.%d.first'%layer]).clamp_min_(0)
def emit(layer,act):return linear(act,W['layers.%d.second'%layer])

def preceding(texts):
    ids=torch.tensor([m.encode(t) for t in texts]);assert not (ids==1).any()
    x=m.embed[ids];before=[]
    for l in range(2):
        r=norm(x);before.append(r)
        for h in (2*l,2*l+1):
            weights=m._scores(r,seq[h],h%2).softmax(-1)
            x=x+linear(weights@r,ov[h])
        x=x+emit(l,relu(l,x))
    before.append(norm(x))
    return Window(ids,before), Window(ids[:,:-1],[r[:,:-1] for r in before])

class Window:
    def __init__(self,ids,before):
        self.ids=ids;self.length=ids.size(1);self.n=len(ids);self.v=[];self.key=[];self.bias=[]
        for h,name in enumerate(seq):
            r=before[h//2]
            k=linear(r,W[name+'.k']); past=torch.zeros(self.n,self.length+1,128,dtype=k.dtype)
            past[:,1:,:64]=k[:,:,:64];past[:,:-1,64:]=k[:,:,64:]
            self.key.append(past.transpose(1,2).contiguous());self.bias.append(W[f'position.{h%2 if h<4 else 2}'][self.length,:self.length+1])
            if h<4:self.v.append(linear(r,ov[h]))
    def qk(self,h,r):
        q=linear(r,W[seq[h]+'.q']); scores=q@self.key[h]
        scores[:,:,-1]+=(q[:,:,64:]*linear(r,W[seq[h]+'.k'][64:])).sum(-1)
        return scores.mul_(1/math.sqrt(128)).add_(self.bias[h])
    def head(self,h,r):
        a=self.qk(h,r).softmax(-1); v=linear(r,ov[h]);return self.apply(h,a,v),a,v
    def apply(self,h,a,v):return torch.bmm(a[:,:,:-1],self.v[h])+a[:,:,-1:]*v
    def banks(self,z):
        r=norm(z);return linear(r,m.unembed,W['bias'][self.length]),self.qk(4,r)

def rawmix(site,logits,pointer):
    joint=torch.cat((logits,pointer),-1).softmax(-1);vocab,copy=joint.split([384,site.ids.shape[-1]],dim=-1)
    p=torch.scatter_add(vocab,2,site.ids[:,None,:].expand(-1,copy.size(1),-1),copy)
    return p,copy

def ybank(site,logits,pointer):
    raw,_=rawmix(site,logits,pointer)
    q=raw.log_().div_(.85).masked_fill_(~words,-torch.inf).softmax(-1)
    return q[:,:,images].sum(-1)
def measure(site,z):return ybank(site,*site.window.banks(z))

def endpoint(window,sign,read_as=None):
    # sign may also be the actual final period of the original unextended page.
    final=torch.full((window.n,1),m.id[sign],dtype=torch.int64)
    s=SimpleNamespace(window=window,ids=torch.cat([window.ids,final],dim=1),acts=[],heads=[],alpha=[],selfv=[])
    u=m.embed[m.id[read_as or sign]].expand(window.n,1,128);s.writes=[u]
    for l in range(2):
        r=norm(u)
        for h in [2*l,2*l+1]:
            write,a,v=window.head(h,r);s.heads.append(write);s.writes.append(write);s.alpha.append(a);s.selfv.append(v)
            u=u+write
        act=relu(l,u);s.acts.append(act);s.writes.append(emit(l,act));u=u+s.writes[-1]
    s.resid=u;s.logits,s.pointer=window.banks(u);s.raw,s.copy=rawmix(s,s.logits,s.pointer)
    q=s.raw.log()/.85;q[:,:,1]=-torch.inf
    s.uncond=q.softmax(-1)[:,0];s.probs=q.masked_fill(~words,-torch.inf).softmax(-1)[:,0]
    s.off=(s.logits[:,0]/.85).masked_fill(~words,-torch.inf).softmax(-1)
    s.y=s.probs[:,images].sum(1);s.act=torch.cat(s.acts,dim=-1)[:,0]
    return s

def fields(s):
    return {'image':s.y,'image-unconditional':s.uncond[:,images].sum(1),'Pword':s.uncond[:,words].sum(1),
        'person':s.probs[:,people].sum(1),'other-things':s.probs[:,other].sum(1),'image-no-names':s.probs[:,unnamed].sum(1),
        'image-if-nonperson':s.y/s.probs[:,words&~people].sum(1),'off-image':s.off[:,images].sum(1),
        'off-person':s.off[:,people].sum(1),'raw-copy-share':s.copy[:,0].sum(1)}

def stockgate(s):
    cache={};stock=m.forward(s.ids,cache)[:,-1].exp()
    return max(float((stock-s.raw[:,0]).abs().max()), float((cache['copy'][:,-1]-s.copy[:,0]).abs().max()),
        *(float((cache[f'layers.{l}.mlp'][:,-1]-s.acts[l][:,0]).abs().max()) for l in range(2)))

# Selection masks repeated across positions only along scenario axis.
def mask(groups):
    return torch.tensor([[j in ids for j in range(256)] for ids in map(set,groups)],dtype=torch.bool)

def simple(a,b,take):
    """Only units exchanged. Skip the second attention computation if only L1 is patched."""
    ret=[]
    for chosen in take.split(64):
        if chosen[:,:128].any():
            layer0=torch.where(chosen[None,:,:128],b.acts[0],a.acts[0]);x=sum(a.writes[:3])+emit(0,layer0)
            r=norm(x);x=x+a.window.head(2,r)[0]+a.window.head(3,r)[0];act=relu(1,x)
        else:
            x=sum(a.writes[:-1]);act=a.acts[1]
        y=x+emit(1,torch.where(chosen[None,:,128:],b.acts[1],act))
        ret.append(measure(a,y))
    return torch.cat(ret,dim=1)

def paired(a,b,fn,*args):
    return torch.stack([a.y[:,None]-fn(a,b,*args),fn(b,a,*args)-b.y[:,None]],dim=-1)

def frozen_groups(hi,lo):
    g=random.Random(84084);chosen=[]
    for ids in (hi,lo):
        cnt=sum(j<128 for j in ids)
        for _ in range(128):
            group=g.sample(range(0,128),cnt)+g.sample(range(128,256),8-cnt)
            assert len(set(group))==8 and sum(j<128 for j in group)==cnt
            chosen.append(group)
    return mask(chosen)

def recipe(hi,lo,detail):
    # For each scenario specify donor heads and neurons and recipient clamps;
    # weight and value exchanges use actual head internals, not differences.
    rows=[]
    def add(lbl,heads=(),donor=(),fixed=(),val=-1,att=-1):rows.append((lbl,heads,donor,fixed,val,att))
    add('nochange')
    for i,h in enumerate(HEAD):add(h,[i])
    add('heads0',[0,1]);add('heads1',[2,3]);add('allHeads',range(4))
    add('MLP0',donor=range(128));add('MLP1',donor=range(128,256));add('bothMLP',donor=range(256))
    add('all6writes',range(4),range(256));add('top8',donor=hi);add('bottom8',donor=lo)
    for j in dict.fromkeys(hi+lo+[215]):add(units[j],donor=[j])
    add('Vself',val=0);add('H-fix8',[0],fixed=hi);add('H-fixMLPs',[0],fixed=range(256));add('H-plus8',[0],donor=hi)
    if detail:
        for i,h in enumerate(HEAD):add('w'+h,att=i);add('v'+h,val=i)
    return [s[0] for s in rows], [([i for i,s in enumerate(rows) if h in s[1]],[i for i,s in enumerate(rows) if s[4]==h],[i for i,s in enumerate(rows) if s[5]==h]) for h in range(4)], mask([s[2] for s in rows]),mask([s[3] for s in rows])

def combo(a,b,plan):
    labels,hmap,donor,fixed=plan
    x=a.writes[0].expand(-1,len(labels),-1)
    for l in range(2):
        r=norm(x)
        for h in (2*l,2*l+1):
            sw,vs,ws=hmap[h];y=a.window.head(h,r)[0] if l else a.heads[h].expand_as(x).clone()
            if sw:y[:,sw]=b.heads[h]
            if vs:y[:,vs]=a.window.apply(h,a.alpha[h],b.selfv[h])
            if ws:y[:,ws]=a.window.apply(h,b.alpha[h],a.selfv[h])
            x=x+y
        sl=slice(128*l,128*(l+1));act=relu(l,x)
        act=torch.where(donor[None,:,sl],b.acts[l],torch.where(fixed[None,:,sl],a.acts[l],act))
        x=x+emit(l,act)
    return measure(a,x)

def contrast(t,c,plan,detail):
    diff=paired(t,c,combo,plan);q=dict(zip(plan[0],diff.unbind(1)))
    assert q.pop('nochange').abs().max()<1e-10
    if detail:
        for h in HEAD:
            w=q.pop('w'+h);v=q.pop('v'+h)
            q['weights-'+h]=.5*(w+(q[h]-v));q['value-'+h]=.5*(v+(q[h]-w))
        # Remaining hybrid: exchange only input (hold every write frozen).
        q['inputOnly']=paired(t,c,lambda a,b:measure(a,b.writes[0]+sum(a.writes[1:])))[:,0]
    return q

def allocation(t,c):
    """Endpoint-sum game as matrix multiply. Edge intervention game with independent
    sign additions at each of the seven reads. Choose shared identifier ~ throughout.
    """
    lastD=torch.cat([x-y for x,y in zip(t.writes,c.writes)],dim=1)
    d=t.writes[0]-c.writes[0];last=[];first=[]
    for bits in players.split(64):
        last.append(measure(t,c.resid+bits@lastD))
        at=[c.writes[0]+v[None,:,None]*d for v in bits.T];z=0
        for l in range(2):
            reads=[t.window.head(2*l+h,norm(at[1+3*l+h]+z))[0] for h in range(2)]
            z=z+sum(reads);z=z+emit(l,relu(l,z+at[3+3*l]))
        first.append(measure(t,at[0]+z))
    answer={};gap=t.y-c.y
    for label,arr in [('last_',last),('first_',first)]:
        val=torch.cat(arr,1);alloc=val@perm
        assert (val[:,0]-c.y).abs().max()<1e-10 and (val[:,-1]-t.y).abs().max()<1e-10
        assert (alloc.sum(1)-gap).abs().max()<1e-10
        answer.update({label+k:v for k,v in zip(PLAY,alloc.unbind(1))})
    vocab=(ybank(t,t.logits,c.pointer)[:,0]-c.y+t.y-ybank(t,c.logits,t.pointer)[:,0])/2
    answer.update(vocab=vocab,pointer=gap-vocab)
    return answer
