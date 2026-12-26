"""D73 discovery-only assay design. Paired pages A,B; score only still-unwritten character types."""
import sys
sys.dont_write_bytecode=True
from core import *

def other(x): return x.reshape(-1,2,*x.shape[1:]).flip(1).reshape_as(x)

def pooltags(m):
    tags=(m.W['descriptors'][:96].T>0).double()
    keep=th.ones(V,dtype=th.bool); keep[m.encode('~＊。\n，？！ ')]=False; tags[~keep]=0
    gen=th.Generator().manual_seed(730993)
    ix=th.arange(V)
    for start in range(0,V,16):
        select=th.where(keep&(th.arange(V)>=start)&(th.arange(V)<start+16))[0]; ix[select]=select[th.randperm(len(select),generator=gen)]
    semantic=tags[:,[i for i in range(6,58) if i not in (47,48)]]
    return keep,{'group':semantic,'perm':semantic[ix],'all':tags,'style':tags[:,[84,85]],'grammar':tags[:,58:],'rhyme':(m.W['descriptors'][96:115].argmax(0)[:,None]==th.arange(19)).double()*keep[:,None]}

def theme(keep,tags,ids):
    seen=F.one_hot(ids,V).cumsum(1)>0; ok=(~seen)&(~other(seen))&keep; z=lag(T)
    members=(((z>=4).double()@tags[ids])>0).double(); shares=((members@tags.T)>0).double()
    contrast=shares-other(shares)
    return ok,contrast

def affinity(p,ok,contrast):
    fresh=p*ok; total=fresh.sum(-1)
    return (fresh*contrast).sum(-1)/total

def trials(m,tab,data):
    keep,sets=pooltags(m); z=lag(T); early=(z>=4).double(); good=th.arange(T)>=12; measurements={}
    def add(key,x): measurements.setdefault(key,[]).append(x.detach().clone())
    for sub in data[:,:T].split(16):
        x0,pr,cu,po,a,w=page(m,sub,tab); write=a@w; old=(a*early)@w
        donor=(a*early)@other(w); donor=F.normalize(donor,dim=-1)*old.norm(dim=-1,keepdim=True)
        out={'stock':run(m,sub,x0,write)[0], 'off':run(m,sub,x0,0)[0], 'oldoff':run(m,sub,x0,write-old)[0], 'swap':run(m,sub,x0,write-old+donor)[0], 'pos':run(m,sub,x0,po.softmax(-1)@w)[0]}
        x=m.embed[sub]; a0,v0=att(m,norm(x),L,0); old0=(a0*early)@((norm(x)@m.W[L+'.v'].T)@m.W[L+'.o'].T)
        out.update({'off0':run(m,sub,x,write)[0],'oldoff0':run(m,sub,x+v0-old0,write)[0]})
        for n,tags in sets.items():
            ok,contrast=theme(keep,tags,sub); add(n+' mass exclusive',affinity(out['stock'],ok,contrast.abs())); add(n+' share',affinity(out['stock'],ok,contrast))
            for name,p in out.items():
                if name=='stock':continue
                add(n+' '+name,affinity(out['stock'],ok,contrast)-affinity(p,ok,contrast)); add(n+' raw '+name,((out['stock']-p)*ok*contrast).sum(-1))
        add('mass ok',(out['stock']*ok).sum(-1)); add('swaptv',tv(out['stock'],out['swap']))
    for k,x in measurements.items():
        y=th.cat(x)[:,good].mean(-1).reshape(-1,2).mean(-1)
        if 'raw' in k and not k.startswith('group'): continue
        print('pilot %-22s %+8.5f se %.6f positive %.4f'%(k,y.mean(),y.std()/len(y)**.5,(y>0).double().mean()))

if __name__=='__main__':
    m=init(); tab=static(m); lines=Path('discovery-stock.txt').read_text().replace('␠',' ').splitlines(); data=th.tensor([m.encode(s.replace('⏎','\n')) for s in lines]); assert data.shape==(384,81)
    trials(m,tab,data); hashgate('end')
