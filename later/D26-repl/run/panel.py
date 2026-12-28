"""Factor identical histories out of the D26-repl 512-page control panel.
One causal stream per page plus one final query per alternative. Historical
states come from the checkpoint; nothing crosses the marked position. All
items on the panel are spot-compared to stock by probe.challenge.
"""
import torch as t
from torch.nn.functional import linear, pad

def norm(x):
    return x*t.rsqrt(x.square().mean(-1,keepdim=True)+1.e-6)

def run_batch(m, ids, pos, vecs, tokens):
    # ids includes the future; the query can see [0, pos) and its candidate self.
    W=m.W; b,L=ids.shape; row=t.arange(b)
    future=(t.arange(L)[None,:]>=pos[:,None])[:,None,:]
    alpha=m.c['width']**.5
    x=m.embed[ids]
    z=vecs.unsqueeze(0).expand(b,-1,-1)
    def affinity(h,f,name,index):
        old=linear(h,W[name+'.k']); new=linear(f,W[name+'.k'])
        prev,current=old.chunk(2,dim=-1)
        shifted=t.cat([pad(prev[:,:-1],(0,0,1,0)),current],dim=-1)
        endkey=t.cat([prev[row,pos-1].unsqueeze(1).expand(-1,new.size(1),-1),new.chunk(2,dim=-1)[1]],dim=-1)
        q=linear(f,W[name+'.q'])
        bias=W[f'position.{index}']
        earlier=(q@shifted.transpose(-1,-2)/alpha+bias[pos,:L].unsqueeze(1)).masked_fill(future,-t.inf)
        selfscore=(q*endkey).sum(-1)/alpha+bias[pos,pos,None]
        return t.cat([earlier,selfscore.unsqueeze(-1)],dim=2)
    for layer in range(2):
        h,f=norm(x),norm(z)
        k=f'layers.{layer}.'
        old_out=0; final_out=0
        for head in (0,1):
            name=k+f'heads.{head}'
            weight=affinity(h,f,name,head).softmax(-1)
            value=linear(h,W[name+'.v'])
            current=linear(f,W[name+'.v'])
            mix=weight[:,:,:L]@value+weight[:,:,L:]*current
            final_out=final_out+linear(mix,W[name+'.o'])
            old_out=old_out+linear(m._scores(h,name,head).softmax(-1)@value,W[name+'.o'])
        def ff(s):
            return s+linear(linear(norm(s),W[k+'first']).relu(),W[k+'second'])
        x=ff(x+old_out); z=ff(z+final_out)
    h,f=norm(x),norm(z)
    ptr=affinity(h,f,'pointer',2)
    logits=linear(f,m.unembed)+W['bias'][pos,None,:]
    joint=t.cat((logits,ptr),dim=-1).softmax(-1)
    dest=t.cat([ids[:,None,:].expand(-1,len(tokens),-1),tokens[None,:,None].expand(b,-1,-1)],dim=2)
    probs=joint[:,:,:len(m.vocab)].scatter_add(2,dest,joint[:,:,len(m.vocab):])
    return probs,logits.softmax(-1)

def panel(m,ids,pos,symbols):
    # Whole token replacements and matched-norm input donors are separate arms.
    idx=m.id['疼']; bank=m.W['input.word'].T
    scale=bank[idx].norm(); card=m.embed[idx]-bank[idx]
    test=[c for c in symbols if c!='愛']
    donor=t.stack([bank[m.id[c]] for c in test])
    scaled=scale*(donor/donor.norm(dim=1,keepdim=True))
    assert float((scaled.norm(dim=1)-scale).abs().max())<1e-12
    seq=t.tensor([m.id[c] for c in symbols])
    vec=t.cat([m.embed[seq],card+scaled,card[None]],dim=0)
    tok=t.cat([seq,t.full((len(test)+1,),idx)])
    full=[]; vocab=[]
    for i in range(0,len(ids),32):
        p,v=run_batch(m,ids[i:i+32],pos[i:i+32],vec,tok)
        full.append(p); vocab.append(v)
    return t.cat(full),t.cat(vocab),vec,tok
