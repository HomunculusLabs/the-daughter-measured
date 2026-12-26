"""Exploratory D75 extension; run once with dpy after analyze.py finishes."""
import sys
sys.dont_write_bytecode=True
import contextlib,io,math
from pathlib import Path
import analyze as a
import torch as t
from tools.common import load
from daughter import rms_norm, Daughter

def read_branch(m,I,end,on):
    W=m.W; cache={}; b=t.arange(len(I))
    lp=m.forward(I,cache); full=lp[b,end].exp()
    # Rebuild the final residual from stock cache, not the primary trace hooks.
    x=m.embed[I]
    for j in (0,1):
        u=rms_norm(x)
        out=[]
        for h in (0,1):
            name=f'layers.{j}.heads.{h}'
            out.append(cache[name] @ (u @ W[name+'.v'].T) @ W[name+'.o'].T)
        x=x+(out[0]+out[1]); x=x+cache[f'layers.{j}.mlp'] @ W[f'layers.{j}.second'].T
    h=rms_norm(x); cur=h[b,end]
    z=cur@m.unembed.T+W['bias'][end]; q=cur@W['pointer.q'].T; k=h@W['pointer.k'].T
    ks=k.clone(); ks[:,0,:64]=0; ks[:,1:,:64]=k[:,:-1,:64]
    ps=m._scores(h,'pointer',2)[b,end]
    cond=(ps.softmax(1)*(I==a.NL)).sum(1)
    g=cache['copy'][b,end].sum(1); v=z.softmax(1)[:,a.NL]
    obs=full[:,a.NL]; err=float(((1-g)*v+g*cond-obs).abs().max())
    return (z,q,ks),dict(p=obs,v=v,c=cond,g=g,Fvoc=a.gap(z),Fmix=a.lod(full)),err,full

def evaluate(M,I,end,at):
    b=t.arange(len(I)); data=[]; err=0.
    for sign in (a.TI,a.NL):
        X=I.clone(); X[b,at]=sign
        res=[read_branch(m,X,end,i) for i,m in enumerate(M)]
        # Right-padded vs unpadded check; the two models are independent in-memory objects.
        for i,m in enumerate(M):
            lp=m.forward(X[:1,:int(end[0])+1])[0,-1]; err=max(err,float((res[i][3][0]-lp.exp()).abs().max()),res[i][2])
        S={}
        for mask in range(8):
            z=res[mask&1][0][0]; q=res[(mask>>1)&1][0][1]; k=res[(mask>>2)&1][0][2]
            ps=(q[:,None]*k).sum(2)/math.sqrt(128)+M[0].W['position.2'][end,:X.size(1)]
            ps.masked_fill_(t.arange(X.size(1))[None]>end[:,None],-t.inf)
            both=t.cat((z,ps),1).softmax(1); p=both[:,:384].scatter_add(1,X,both[:,384:]); S[mask]=a.lod(p)
            if mask in (0,7): err=max(err,float((p-res[mask//7][3]).abs().max()))
        y={}
        for i,lab in enumerate(('vocabLogits','pointerQ','pointerK')):
            y[lab]=sum((S[mask|(1<<i)]-S[mask])/(3*math.comb(2,mask.bit_count())) for mask in range(8) if not (mask>>i)&1)
        off,st=res[0][1],res[1][1]
        for name in ('p','v','c','g','Fvoc','Fmix'):
            y[name]=st[name]; y[name+'Off']=off[name]; y['d'+name]=st[name]-off[name]
        g=(st['g']+off['g'])/2
        y['via_v']=(1-g)*y['dv']; y['via_c']=g*y['dc']; y['via_g']=y['dg']*(st['c']+off['c']-st['v']-off['v'])/2
        err=max(err,float((y['dp']-y['via_v']-y['via_c']-y['via_g']).abs().max()),
                float((y['dFmix']-y['vocabLogits']-y['pointerQ']-y['pointerK']).abs().max()))
        data.append(y)
    return {key:t.stack([y[key] for y in data],1) for key in data[0]},err

def main():
    print('\n== D75 exploratory extension | NOT an extra scored test ==')
    print('SUPPLEMENT.md sha256',a.sha('SUPPLEMENT.md'),'supplement.py sha256',a.sha('supplement.py'))
    before=a.audit('extension start')
    # Unconditional count beyond first = count - indicator(any). No conditioning on post-treatment events.
    import re
    counts={}
    for line in Path('output.txt').read_text().splitlines():
        z=re.match(r'^(stock ~|stock ⏎|off ~|off ⏎|bare stock|bare off) any。⏎=.*?count。⏎=([\d.]+).*any_n=(\d+)$',line)
        if not z: continue
        key,mean,hit=z.groups(); n=1024 if key.startswith('bare') else 1536
        total=round(n*float(mean)); assert f'{total/n:.5f}'==mean
        counts[key]=(total-int(hit))/n
        print('D arithmetic',key,'total_pairs',total,'any_n',hit,f'mean beyond first={counts[key]:.5f}')
    diff=lambda arm:counts[arm+' ⏎']-counts[arm+' ~']
    print(f'D exploratory beyond-first count contrast, no conditioning: stock={diff("stock"):+.5f} off={diff("off"):+.5f} difference={diff("stock")-diff("off"):+.5f} bare stock-minus-off={counts["bare stock"]-counts["bare off"]:+.5f}')
    a.m=load(threads=1); a.W=a.m.W; a.NL,a.TI,a.DOT=a.m.encode('\n~。'); a.WORD=~a.lookup('~。\n？！ ，＊')
    M=[a.zeros_model(),a.m]
    assert t.get_num_threads()==1 and a.m.embed.device.type=='cpu'
    J=a.batch(7530001,512,n=48); events=[]
    for page in J.tolist():
        for j,ch in enumerate(page):
            if j==0 or ch not in (a.NL,a.TI) or page[j-1]!=a.DOT: continue
            u=j+1
            while u<len(page) and a.WORD[page[u]]: u+=1
            if 1<=u-j-1<=16 and u<len(page) and page[u]==a.DOT:
                events.append((page[:u+1],u,j,ch)); break
    orig=t.tensor([c for x,u,j,c in events]); spans=t.tensor([u-j-1 for x,u,j,c in events]); print(f'bare ~+48, 512 seeds from 7530001; usable={len(events)} unused={len(J)-len(events)} origin ~={int((orig==a.TI).sum())} origin ⏎={int((orig==a.NL).sum())} median k={int(spans.median())}')
    a.check('natural windows available',len(events)>1)
    events_sorted=sorted(events,key=lambda z:z[1]); batches=[]; worst=0.
    for i in range(0,len(events),32):
        chunk=events_sorted[i:i+32]; L=max(u+1 for x,u,j,c in chunk)
        ids=t.tensor([x+[a.TI]*(L-len(x)) for x,u,j,c in chunk]); end=t.tensor([u for x,u,j,c in chunk]); at=t.tensor([j for x,u,j,c in chunk])
        ds,err=evaluate(M,ids,end,at); worst=max(worst,err); batches.append(ds)
    D=a.merge(batches); a.check('stock and zero-O, padding, product and Shapley identities',worst<1e-10,f'max_abs_err={worst:.3e}')
    ori=t.tensor([c for x,u,j,c in events_sorted]); n=len(ori)
    for idx,sign in enumerate('~⏎'):
        print('X='+sign,'probabilities p(⏎); v=given vocabulary; c=given copy; g=copy share')
        for name in ['p','v','c','g','Fvoc','Fmix']:
            print(name,f'stock={D[name][:,idx].mean():.5f} off={D[name+"Off"][:,idx].mean():.5f} Δ={a.est(D["d"+name][:,idx])}')
        for name in ['dp','via_v','via_c','via_g']:
            print(f'X={sign} {name} pp={a.est(D[name][:,idx],scale=100)}')
    for name in ['Fvoc','Fmix','dFvoc','dFmix','vocabLogits','pointerQ','pointerK']:
        print(name,'X=⏎ minus X=~ in log ratio',a.est(D[name][:,1]-D[name][:,0]))
    for i,sign in enumerate('~⏎'):
        keep=ori==[a.TI,a.NL][i]
        if int(keep.sum())>1:
            print(f'Origin {sign} n={int(keep.sum())} ΔGvoc={a.est(D["dFvoc"][keep,1]-D["dFvoc"][keep,0])} ΔGmix={a.est(D["dFmix"][keep,1]-D["dFmix"][keep,0])} Δp(⏎) when X=⏎ pp={a.est(D["dp"][keep,1],scale=100)}')
    a.check('extension hashes unchanged',a.audit('extension end')==before)
    print('D75 extension COMPLETE')

if __name__=='__main__':
    path=Path('output.txt'); prior=path.read_text(); assert 'D75 COMPLETE:' in prior and 'extension COMPLETE' not in prior
    text=io.StringIO()
    with contextlib.redirect_stdout(text): main()
    with path.open('a') as f: f.write(text.getvalue())
    print(text.getvalue())
