"""Independent D132-v forward: prefix from stock; score all suffix queries jointly.
Paired layout (page, sign, continuation, query, feature). The delayed channel is
exchanged after projection, separately from sign K/V. No D132 code imported.
"""
import sys
sys.dont_write_bytecode=True
from inputs import t,load,IMG,PERSON,NON
from types import SimpleNamespace
from collections import defaultdict
m=load(threads=1)
assert t.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==t.float64
W=m.W
T=.85
words=t.tensor([c not in NON for c in m.vocab]);images=t.tensor([c in IMG for c in m.vocab]);people=t.tensor([c in PERSON for c in m.vocab])
classes=t.stack([images,people,images&t.tensor([c not in '月花梨枝' for c in m.vocab])],1).double()
other=words&~(images|people)
features='Y I P IvsP rawI rawP word InonP InoNames'.split()
err=defaultdict(float);count=defaultdict(int)
def close(key,a,b,eps=1e-7):
    e=float((a-b).abs().max());assert e<eps,(key,e,a.shape)
    err[key]=max(e,err[key]);count[key]+=a.numel()
def receipt():
    for k in sorted(err):print('independent check',k,'values',count[k],'max difference %.8g'%err[k])
def norm(x):return x*t.rsqrt((x*x).mean(-1,keepdim=True)+1e-6)
def linear(x,key):return t.nn.functional.linear(x,W[key])
def prefix_mul(a,b):return t.bmm(a.flatten(1,3),b).reshape(*a.shape[:-1],b.size(-1))
def outcome(logp):
    masked=(logp/T).clone();masked[...,1]=-t.inf
    p=masked.softmax(-1); wordprob=p[...,words].sum(-1)
    raw_i,raw_p,small=(p@classes).unbind(-1)
    i=raw_i/wordprob; j=raw_p/wordprob
    return t.stack([i-j,i,j,i/(i+j),raw_i,raw_p,wordprob,i/(1-j),small/wordprob],-1)*100

def wordlaw(logp):return (logp.masked_fill(~words,-t.inf)/T).softmax(-1)

class TwinRead:
    def __init__(self,background):
        self.background=background
        lengths=self.lengths=t.tensor([len(z) for z in background]); self.B=len(lengths)
        self.L=L=int(lengths.max()); self.pos=t.arange(L)
        ids=self.ids=t.nn.utils.rnn.pad_sequence([t.tensor(m.encode(z)) for z in background],batch_first=True)
        # Use stock activations for earlier text but no end effects from right padding.
        c={}; m.forward(ids,c)
        x=m.embed[ids]; self.bank={}
        def freeze(y,name):
            k=linear(y,name+'.k');v=None if name=='pointer' else linear(y,name+'.v')
            last=k[t.arange(self.B),lengths-1,:64]
            key=k.clone();key[:,0,:64]=0; key[:,1:,:64]=k[:,:-1,:64]
            self.bank[name]=(key.transpose(1,2),last,v)
            return v
        for layer in range(2):
            stem=f'layers.{layer}';y=norm(x); messages=[]
            for h in range(2):
                key=stem+'.heads.'+str(h);v=freeze(y,key)
                messages.append(linear(c[key]@v,key+'.o'))
            x=x+sum(messages)+linear(c[stem+'.mlp'],stem+'.second')
        freeze(norm(x),'pointer')

    def run(self,paths,signs='~\n',delay_swap=False,patch=None,copy_swap=False,read=None):
        # paths B x R x (tokens already forced); k=0 is the sign.
        b,r,q=paths.shape;s=len(signs); q+=1; assert b==self.B
        def with_sign(z):
            heads=t.tensor(m.encode(z))[None,:,None,None].expand(b,s,r,1)
            return t.cat([heads,paths[:,None].expand(b,s,r,-1)],-1)
        tail=with_sign(signs)
        x=m.embed[tail if read is None else with_sign(read)]
        offset=t.arange(q);clock=self.lengths[:,None]+offset
        valid=(self.pos[None,:]<self.lengths[:,None])[:,None,:]
        future=offset[None,:]>offset[:,None]
        pj={}
        for j in range(3):
            a=W['position.'+str(j)]
            u=a[clock,:self.L].masked_fill(~valid,-t.inf)
            v=a[clock[:,:,None],clock[:,None,:]].masked_fill(future,-t.inf)
            pj[j]=t.cat((u,v),2)[:,None,None]
        def logits(y,name,index,swap):
            k,f0,v=self.bank[name];query=linear(y,name+'.q');f=linear(y,name+'.k')
            if swap:
                n=128 if index==2 else 64
                f[...,0,:n]=f.flip(1)[...,0,:n]
            # Predecessor K half appears at the *following* value's address.
            shifted=t.cat((f0[:,None,None,None].expand(b,s,r,1,64),f[...,:-1,:64]),-2)
            keys=t.cat((shifted,f[...,64:]),-1)
            z=t.cat((prefix_mul(query,k),query@keys.transpose(-1,-2)),-1)
            return z/(128**0.5)+pj[index]
        states={}
        def swap_msg(key,msg):
            if patch is not None:
                idx,units,donor=patch
                if key in units:
                    keep=units[key];msg=msg.clone()
                    msg[...,idx,keep]=donor[key].flip(1)[...,idx,keep]
            states[key]=msg
            return msg
        for l in range(2):
            y=norm(x);add=[];stem='layers.'+str(l)
            for i in range(2):
                name=stem+'.heads.'+str(i);a=logits(y,name,i,delay_swap).softmax(-1)
                values=linear(y,name+'.v')
                z=prefix_mul(a[...,:self.L],self.bank[name][2])+a[...,self.L:]@values
                add.append(swap_msg('H'+str(l)+str(i),linear(z,name+'.o')))
            x=x+sum(add)
            act=swap_msg('M'+str(l),linear(norm(x),stem+'.first').clamp_min(0))
            x=x+linear(act,stem+'.second')
        final=norm(x);v=final@m.unembed.T+W['bias'][clock][:,None,None]
        def combine(ptr):
            # Merge copy addresses into characters before applying temperature.
            vp=t.cat([v,ptr],-1).softmax(-1)
            pm=vp[...,384:];z=vp[...,:384].clone()
            z.scatter_add_(-1,self.ids[:,None,None,None,:].expand(b,s,r,q,-1),pm[...,:self.L]);z.scatter_add_(-1,tail.unsqueeze(-2).expand(b,s,r,q,q),pm[...,self.L:]);return z.log(),pm
        ptr=logits(final,'pointer',2,False);lp,mass=combine(ptr)
        ret=SimpleNamespace(y=outcome(lp),lp=lp,ptr=mass,states=states,v=v,ids=tail)
        if copy_swap:
            alt=combine(logits(final,'pointer',2,True))[0]
            ret.ptr_flip=outcome(alt)
            ret.bank_flip=outcome(combine(ptr.flip(1))[0])
        return ret

    def stock_check(self,result,subset):
        b,s,r,q,_=result.lp.shape
        for i in subset:
            j=i%r; n=int(self.lengths[i]); cp={}
            ids=t.cat([self.ids[i,:n].expand(s,n),result.ids[i,:,j]],-1)
            ref=m.forward(ids,cp)[:,n:]
            close('stock raw',ref.exp(),result.lp[i,:,j].exp(),1e-9)
            close('stock after mask+T',wordlaw(ref),wordlaw(result.lp[i,:,j]),1e-9)
            close('stock Y etc',outcome(ref),result.y[i,:,j])
            observed=result.ptr[i,:,j]; observed=t.cat([observed[...,:n],observed[...,self.L:]],-1)
            close('stock ptr',cp['copy'][:,n:],observed,1e-9)
            for l in range(2):close('stock act',cp[f'layers.{l}.mlp'][:,n:],result.states[f'M{l}'][i,:,j],1e-9)
