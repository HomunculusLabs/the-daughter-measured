"""Post hoc D145 paired-foil diagnostic. From this directory run via campaign dpy after analyze.py."""
import sys
sys.dont_write_bytecode=True
import io
from pathlib import Path
import hashlib
import torch
import analyze as d


def main():
    torch.set_grad_enabled(False)
    target=Path('output.txt')
    mainout=target.read_bytes()
    assert mainout.endswith(b'D145 COMPLETE | integrity gates passed\n')
    assert d.sha('scores.pt').encode() in mainout and d.sha('analyze.py').encode() in mainout
    d.log=io.StringIO()
    out=d.out
    out('\nPOST HOC D145 | foil diagnostic only, no vote | SUPPLEMENT.md')
    out('primary output SHA256',hashlib.sha256(mainout).hexdigest())
    out('supplement.py',d.sha(__file__),'SUPPLEMENT.md',d.sha('SUPPLEMENT.md'))
    for f,pin in d.PIN.items(): d.gate(d.sha(f)==pin,'supplement start SHA256',f.name,pin)
    m=d.load(threads=1)
    assert torch.get_num_threads()==1 and m.embed.device.type=='cpu'
    versions={k:w._version for k,w in m.W.items()}
    z=torch.load('scores.pt',map_location='cpu',weights_only=True)
    boot=d.Boot()
    real=z['cm'][:,5]==0
    sel=real & (z['cm'][:,0]<=z['cm'][real,0].unique(sorted=True)[383])
    c=z['cm'][sel]; x=z['cx'][sel]
    assert len(c)==384*4 and (c[:,0].unique(return_counts=True)[1]==4).all()
    out(f'diagnostic subset first 384 donors; quartets per condition={len(c)}, both currents and both orientations')
    for name,meta,w in [('real',z['cm'][real],z['cw'][real]),('native',z['am'],z['aw'])]:
        refs=w[:,:,0]==d.LF
        s=meta[:,0,None].expand_as(refs)
        for typ,sl in [('all',slice(None)),('conflict',slice(1,3))]:
            d.confusion(name+'.'+typ+' constant vs S',s[:,sl],refs[:,sl],{'always-LF':torch.ones_like(refs[:,sl])},boot)
    ms=z['am']; ix=torch.arange(len(ms)); foil=z['ax'][ix,0,ms[:,4]-1]
    assert (foil!=ms[:,2]).all()
    han=torch.tensor(['\u4e00'<=ch<='\u9fff' for ch in m.vocab])
    cat=han[foil.long()]
    out(f'native original transfer grids: Han nonmatching cue {cat.sum()}/{len(ms)} ({cat.double().mean()*100:.2f}%); current 。 and Han foil {((ms[:,2]==d.DOT)&cat).sum()}')
    # A, P, C versus first member (historical cue that might be a nonmatch).
    def stats(label,meta,p,w):
        r,u,i,v=torch.logit(p).unbind(1)
        s=meta[:,0]
        eff={}
        out('contrast',label,'quartets',len(s))
        for key,mat in [('A',((r-u)+(i-v))*.5),('P',((r-i)+(u-v))*.5),('C',i-u)]:
            eff[key]=boot.means(s,mat)
            out(' ',key,*[f'{k}={d.info(a)}' for k,a in zip(d.READERS,eff[key].T)])
        q=w[:,1:3]; source=s[:,None].expand_as(q[:,:,0])
        d.confusion('extra '+label+' conflict vs S',source,q[:,:,0]==d.LF,{'E':q[:,:,2]==d.LF,'V':q[:,:,1]==d.LF},boot)
        return eff
    A,_=d.calibration(m)
    reader=d.Evaluator(m,A)
    p0,w0=d.evaluate_grid(reader,c[:16],x[:16],True)
    d.gate((p0-z['cp'][sel][:16]).abs().max()<1e-9 and torch.equal(w0,z['cw'][sel][:16]),'exact winners and LF probabilities within 1e-09 replayed on first 16 selected quartets')
    out('X=current punctuation Y=other punctuation H=Han. A means LF after first vs second cue, C=irregular after first vs regular after second.')
    data=[('X:Y',z['cp'][sel],z['cw'][sel])]
    for unmatch in (False,True):
        mods=[]
        for meta,row in zip(c.tolist(),x[:,0].tolist()):
            s,t,query,r,i,_,_,_,gap=meta
            park=t+1-7*gap
            y=row.copy(); hh=row[park]; other=row[i-1]
            assert han[hh] and row[r-1]==query and row[r]==d.LF and other in (d.DOT,d.Q) and other!=query
            y[park]=query if unmatch else other
            first=other if unmatch else query
            vs=d.quartet(y,r,i,first,hh,row[i],unmatch)
            assert all(sorted(v)==sorted(row) and v[-1]==query for v in vs)
            mods.append(vs)
        pp,ww=d.evaluate_grid(reader,c,torch.tensor(mods,dtype=torch.int16),True)
        data.append(('Y:H' if unmatch else 'X:H',pp,ww))
    for name,keep in [('both',c[:,2]>=0),('stop',c[:,2]==d.DOT),('question',c[:,2]==d.Q)]:
        out('PANEL',name)
        effects=[stats(label,c[keep],pp[keep],ww[keep]) for label,pp,ww in data]
        for a,b in [(1,0),(2,0),(1,2)]:
            out(' A diff',data[a][0],'minus',data[b][0],*[f'{k}={d.info(y)}' for k,y in zip(d.READERS,(effects[a]['A']-effects[b]['A']).T)])
    d.gate(max(d.WORST.values())<=1e-9,'supplement numerical checks; worst',max(d.WORST.values()))
    d.gate(all(not w.requires_grad and w.grad is None and versions[k]==w._version for k,w in m.W.items()),'supplement tensors frozen, no gradients')
    for f,pin in reversed(list(d.PIN.items())): d.gate(d.sha(f)==pin,'supplement end SHA256',f.name,pin)
    out('D145 SUPPLEMENT COMPLETE | no change to verdict')
    assert target.read_bytes()==mainout
    with target.open('a',encoding='utf8') as f: f.write(d.log.getvalue())
    print('Supplement appended:',len(d.log.getvalue().splitlines()),'lines')

if __name__=='__main__': main()
