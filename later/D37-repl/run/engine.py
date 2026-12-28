"""Independent read/write implementation. No calls to Daughter.forward/generate here.

Fuse the value/readout maps before mixing, fuse the Q/K/OV maps per head,
cache the delayed-half keys and projected values. The same weights support
page-parallel, incremental, and single-site rerouting computations.
"""
import sys
sys.dont_write_bytecode=True
import torch
from setup_d37 import T, F, TEMP


def rms(x):
    return (x.square().mean(dim=-1,keepdim=True)+1.e-6).sqrt()


def norm(x):
    return x/rms(x)


def delayed(k):
    out=k.clone()
    half=k.shape[2]//2
    out[:,0,:half]=0
    out[:,1:,:half]=k[:,:-1,:half]
    return out


class Engine:
    def __init__(self,m,arm='intact'):
        w=m.W
        self.arm=arm
        self.u=w['input.word'].T.contiguous()
        self.d=w['descriptors'].T @ w['input.meaning'].T
        self.e=self.u if arm=='table' else self.u+self.d
        self.o=(w['output.word']+w['output.meaning']@w['descriptors']).contiguous()
        self.b=w['bias'][0]
        self.v,self.h=self.e.shape
        self.half=self.h//2
        self.scale=self.h**(-.5)
        self.writes=[]
        self.mlp=[]
        for l in range(2):
            layer=f'layers.{l}.'
            self.mlp.append((w[layer+'first'].T.contiguous(),w[layer+'second'].T.contiguous()))
            for h in range(2):
                n=layer+f'heads.{h}.'
                self.writes.append(torch.cat((w[n+'q'],w[n+'k'],w[n+'o']@w[n+'v'])).T.contiguous())
        self.writes.append(torch.cat((w['pointer.q'],w['pointer.k'])).T.contiguous())
        self.pos=[w[f'position.{i}'][:T,:T].tril().masked_fill(torch.ones(T,T,dtype=torch.bool).triu(1),-torch.inf) for i in [0,1,0,1,2]]
        self.lut=[norm(self.e)@a for a in self.writes[:2]]
        self.moon=m.id['月']

    def bare(self,x,denom=None):
        return ((x / (rms(x) if denom is None else denom))@self.o + self.b).softmax(-1)

    def ff(self,x,l):
        if self.arm==f'm{l}': return x
        a,b=self.mlp[l]
        return x + (norm(x)@a).clamp_min_(0)@b

    def read(self,ids,bank=None):
        # Teacher force whole pages. Store K and transformed V for a caller
        # that may change the active character's embedding but not earlier ones.
        t=ids.shape[1]
        x=self.e[ids]
        for l in range(2):
            if self.arm!=f'a{l}':
                z=norm(x)
                for j in [l*2,l*2+1]:
                    q,k,v=(z@self.writes[j]).split(self.h,-1)
                    k=delayed(k)
                    if bank is not None: bank[j]=(k,v.contiguous())
                    mat=torch.bmm(q,k.transpose(1,2))*self.scale + self.pos[j][:t,:t]
                    x=x+torch.bmm(mat.softmax(-1),v)
            x=self.ff(x,l)
        z=norm(x)
        vocab=z@self.o + self.b
        if self.arm=='ptr':return vocab.softmax(-1)
        q,k=(z@self.writes[4]).chunk(2,-1)
        k=delayed(k)
        if bank is not None:bank[4]=(k,None)
        ptr=torch.bmm(q,k.transpose(1,2))*self.scale + self.pos[4][:t,:t]
        mass=torch.cat((vocab,ptr),dim=-1).softmax(-1)
        return mass[:,:,:self.v].scatter_add(2,ids.unsqueeze(1).expand(-1,t,-1),mass[:,:,self.v:])

    def changed(self,bank,ids,rows,cols,emb):
        # Re-evaluate one fresh query for every selected site. Mask all later
        # slots even when a cached history is shared among several donors.
        n=rows.numel()
        pick=torch.arange(n)
        def look(z,j):
            q,kk,*vv=(z@self.writes[j]).split(self.h,-1)
            oldk,oldv=bank[j]
            k=oldk.index_select(0,rows)
            k[pick,cols,self.half:]=kk[:,self.half:]
            logits=torch.bmm(k,q.unsqueeze(2)).squeeze(2)*self.scale+self.pos[j][cols,:ids.shape[1]]
            if j==4: return logits
            v=oldv.index_select(0,rows)
            v[pick,cols]=vv[0]
            return torch.bmm(logits.softmax(1)[:,None,:],v).squeeze(1)
        x=emb
        for l in range(2):
            z=norm(x)
            x=self.ff(x+look(z,l*2)+look(z,l*2+1),l)
        z=norm(x)
        allp=torch.cat((z@self.o+self.b,look(z,4)),1).softmax(1)
        copied=(allp[:,self.v:]*(ids[rows]==self.moon)).sum(1)
        return allp[:,self.moon]+copied

    def write(self,noise,initial=0):
        # One row of noise per seed; each step uses its exponential race
        # over the character probabilities AFTER scattering the copy mass.
        n,t,v=noise.shape
        assert t==T and v==self.v
        ids=torch.full((n,t+1),initial,dtype=torch.long)
        alloc=lambda:torch.empty((n,t,self.h),dtype=F)
        keys=[alloc() for _ in range(5)]
        vals=[alloc() for _ in range(4)]
        half=self.half
        for k in keys:k[:,0,:half]=0
        def one(proj,j,i):
            q,k,*v=proj.split(self.h,-1)
            keys[j][:,i,half:]=k[:,half:]
            if i+1<t:keys[j][:,i+1,:half]=k[:,:half]
            energy=torch.bmm(keys[j][:,:i+1],q.unsqueeze(-1)).squeeze(-1)
            energy.mul_(self.scale).add_(self.pos[j][i,:i+1])
            if j==4:return energy
            vals[j][:,i]=v[0]
            return torch.bmm(energy.softmax(-1).unsqueeze(1),vals[j][:,:i+1]).squeeze(1)
        for i in range(t):
            token=ids[:,i]
            x=self.e[token]+one(self.lut[0][token],0,i)+one(self.lut[1][token],1,i)
            x=self.ff(x,0)
            z=norm(x)
            x=x+one(z@self.writes[2],2,i)+one(z@self.writes[3],3,i)
            z=norm(self.ff(x,1))
            logits=z@self.o+self.b
            if self.arm=='ptr':
                p=logits.softmax(1)
            else:
                location=one(z@self.writes[4],4,i)
                mass=torch.cat([logits,location],1).softmax(1)
                p=mass[:,:self.v].scatter_add(1,ids[:,:i+1],mass[:,self.v:])
            p[:,1]=0
            draw=(p.log()/TEMP).softmax(1)
            ids[:,i+1]=(draw/noise[:,i]).argmax(1)
        return ids
