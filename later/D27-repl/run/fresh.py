"""Fresh experiment. Incremental batch writer from the tensor definitions; no calls to stock inside generation.
QKV projections packed by layer. A delayed half key is *written one slot forward*, not shifted after reading.
"""
import sys
sys.dont_write_bytecode=True
from support import *
import math

WIDTH=128
HALF=WIDTH//2
SCALE=1/math.sqrt(WIDTH)


def unit(x):
    return x*torch.rsqrt((x*x).mean(dim=1,keepdim=True)+.000001)

class Engine:
    def __init__(self,m):
        w=m.W
        self.embed=(w['input.word']+w['input.meaning']@w['descriptors']).t().contiguous()
        self.lm=w['output.word']+w['output.meaning']@w['descriptors']
        self.bias=w['bias']
        self.positions=[w['position.'+str(h)] for h in range(3)]
        self.blocks=[]
        for i in range(2):
            name='layers.'+str(i)+'.'
            heads=[name+'heads.'+str(h)+'.' for h in range(2)]
            pack=torch.cat([w[p+suffix] for p in heads for suffix in 'qkv']).T.contiguous()
            out=torch.cat([w[p+'o'].T for p in heads]).contiguous()
            self.blocks.append((pack,out,w[name+'first'].T.contiguous(),w[name+'second'].T.contiguous()))
        self.output=torch.cat([w['pointer.q'],w['pointer.k'],self.lm.T]).T.contiguous()

    def reset(self,n):
        self.keys=torch.empty((5,n,K+1,WIDTH),dtype=DT)
        self.keys[:,:,0,:HALF]=0
        self.values=torch.empty((4,n,K,WIDTH),dtype=DT)

    def lookup(self,i,t,q,k):
        block=self.keys[i]
        block[:,t+1,:HALF]=k[:,:HALF]
        block[:,t,HALF:]=k[:,HALF:]
        hist=block[:,:t+1]
        return torch.bmm(hist,q.unsqueeze(-1)).squeeze(-1)*SCALE

    def next(self,ids,t,want_cue):
        x=self.embed[ids[:,t]]
        for layer,(project,out,expand,shrink) in enumerate(self.blocks):
            pieces=(unit(x)@project).split(WIDTH,dim=1)
            contexts=[]
            for h in range(2):
                q,k,v=pieces[h*3:h*3+3]
                address=2*layer+h
                self.values[address,:,t]=v
                z=self.lookup(address,t,q,k)+self.positions[h][t,:t+1]
                attn=z.softmax(1)
                contexts.append(torch.bmm(attn[:,None,:],self.values[address,:,:t+1]).squeeze(1))
            x=x+torch.cat(contexts,1)@out
            x=x+(unit(x)@expand).clamp_min_(0)@shrink
        q,k,readout=(unit(x)@self.output).split([WIDTH,WIDTH,384],dim=1)
        route=self.lookup(4,t,q,k)+self.positions[2][t,:t+1]
        logits=readout+self.bias[t]
        # Independently normalize vocabulary and pointer and compute their mixing coefficient.
        g=torch.sigmoid(route.logsumexp(1,keepdim=True)-logits.logsumexp(1,keepdim=True))
        cp=route.softmax(1)*g
        base=logits.softmax(1)*(1-g)
        pooled=base.scatter_add(1,ids[:,:t+1],cp)
        cue=None
        if want_cue:
            cue=torch.bmm(self.keys[4,:,:t+1,:HALF],q[:,:HALF,None]).squeeze(-1)*SCALE
        # Temperature in log space; OFF can act directly on vocabulary logits.
        logits[:,1]=-torch.inf
        lp=pooled.log();lp[:,1]=-torch.inf
        return (lp/TEMP).softmax(1),(logits/TEMP).softmax(1),cp,base,cue

def generate(net,m,arm,start_seed,n,check,oracle,buf):
    streams=[gen(start_seed+j) for j in range(n)]
    net.reset(n)
    ids=torch.zeros((n,K+1),dtype=torch.long)
    p=torch.empty(n,K,384,dtype=DT); q=torch.empty_like(p)
    cp=torch.zeros(n,K,K,dtype=DT)
    if arm=='on':
        base=torch.empty_like(p); cues=torch.zeros_like(cp)
    for t in range(K):
        full,cut,weights,v,cue=net.next(ids,t,arm=='on')
        p[:,t]=full;q[:,t]=cut;cp[:,t,:t+1]=weights
        if arm=='on':
            base[:,t]=v;cues[:,t,:t+1]=cue
        sample=combine(full,cut,arm)
        ids[:,t+1]=torch.cat([torch.multinomial(dist,1,generator=g) for g,dist in zip(streams,sample)])
    worst=0
    if check:
        s=slice(0,check)
        worst=check_stock(m,oracle,ids[s],p[s],q[s],cp[s],arm,start_seed,True)
    selected=None
    if arm in ('on','off'):
        cols=targets(m)
        selected=torch.stack((p[:,:,cols],q[:,:,cols]),2)
    if arm=='on':
        x=ids[:,:K]
        late=(x==m.id['。'])&(depth(x)>=41)
        record(buf,m,ids,selected,cp,base[late],cues[late])
    else:
        record(buf,m,ids,selected,None)
    return worst

@torch.inference_mode()
def main():
    assert 'FINAL ANCHOR PASS' in Path('anchor.log').read_text()
    m=start('D27-repl phase 2a fresh')
    say('anchor.log',digest('anchor.log'),'fresh.py',digest('fresh.py'),'support.py',digest('support.py'))
    say('Fresh seeds',FRESH,'through',FRESH+M-1,'paired',M,'poems per arm; ~ plus',K,'draws; temperature',TEMP,'masked ＊. Packed QKV incremental engine, independent branch softmaxes.')
    writer=Engine(m)
    ref=without_pointer(m)
    errors=[]
    # Validate the first eight poems in each quarter of each arm: both probabilities,
    # raw pointer locations, exact sampled path, and one clipped prefix per poem.
    for arm in ARMS:
        buf=[]; tested=0; worst=0
        for offset in range(0,M,125):
            check=8 if offset%(M//4)==0 else 0
            val=generate(writer,m,arm,FRESH+offset,125,check,ref,buf)
            worst=max(worst,val);tested+=check
            if (offset+125)%500==0:
                stamp(f'fresh {arm} {offset+125} poems')
        errors.append(worst)
        say('STOCK-CHECK',arm,'full poems',tested,'clipped',tested,'draw mismatches 0; max abs P, OFF, masks, copy error',f'{worst:.3e}')
        assert tested>=25
        finish('new',arm,buf)
    say('FRESH PASS total',M*len(ARMS),'poems',M*K*len(ARMS),'draws; exact checked',len(ARMS)*tested,'poems',len(ARMS)*tested*K,'draws and',len(ARMS)*tested,'clipped prefixes; max error',f'{max(errors):.3e}')
    assure('phase 2a END')

if __name__=='__main__': main()
