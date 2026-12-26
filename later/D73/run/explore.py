"""Discovery only. Tag, repeat, position and old-value probes. Uses discovery-stock.txt from analyze.py discovery."""
import sys
sys.dont_write_bytecode=True
from core import *

def explore(m,tab,data):
    ids=data[:,:T]; d=m.W['descriptors'][:96]; print('tags range',d.min(),d.max(),d[:3,:12]); tags=(d.T>0).double()
    for i in [84,85,92,69,7,79,0]: print(i,chars(m,th.where(tags[:,i])[0]))
    v=tab[2]; ov=v@m.unembed.T; ov-=ov.mean(1,True); u,s,b=th.linalg.svd(ov,full_matrices=False)
    for i in range(5):
        print('OV left',i,top(m,u[:,i],15,False),'right',top(m,b[i],15,False))
    # projection for tag contrasts, most distinguishing rows
    Z=F.normalize(tags-tags.mean(0),dim=0); t=Z.T@ov@Z
    print('tag OV same',[(i,round(t[i,i].item(),3)) for i in t.diag().argsort(descending=True)[:12].tolist()]); print('max tag pairs',[(i//96,i%96,round(t.flatten()[i].item(),2)) for i in t.flatten().abs().argsort(descending=True)[:18].tolist()])
    rec={}; last=lag(T); z=th.arange(T).reshape(1,-1); A=(last>=4).double()
    def add(key,x): rec.setdefault(key,[]).append(x.clone())
    def normwrite(y,orig): return F.normalize(y,dim=-1)*orig.norm(dim=-1,keepdim=True)
    for sub in ids.split(16):
        x0,pr,cu,po,a,w=page(m,sub,tab); write=a@w; cache={}; cut={}
        stock=run(m,sub,x0,write,cache); off=run(m,sub,x0,0,cut); p,v,cp,g=stock
        dp=p-off[0]; dv=v-off[1]; lc=(cache['x']-cut['x'])@m.unembed.T; lc-=lc.mean(-1,True)
        old=(a*A)@w; recent=write-old
        for name,y in [('old',old),('recent',recent),('full',write),('pos',po.softmax(-1)@w),('other',write.roll(1,0)),('unif',causal(T).double()@w/(z[:,:,None]+1)),('noQ',th.zeros_like(write))]:
            if name in ('old','recent','full'): add('norm'+name,y.norm(dim=-1))
            if name not in ('noQ','full'):
                add('subTV'+name,tv(p,run(m,sub,x0,y)[0])); add('eqTV'+name,tv(p,run(m,sub,x0,normwrite(y,write))[0]))
        add('oldmass',(a*A).sum(-1)); add('normTV',tv(p,off[0])); add('copy',g-off[3]); add('H',entropy(p)-entropy(off[0])); add('Hv',entropy(v)-entropy(off[1]))
        # Next-char lexical theme vs history. Partial history, exclude word identities already on the page.
        onehot=F.one_hot(sub,V).double(); seen=onehot.cumsum(1)>0; oldcnt=A@onehot; tags_old=(oldcnt@tags)/(z[:,:,None]-3).clamp_min(1)
        add('tagsOld',tags_old); add('tagsW',a@tags[sub]); add('tagsCur',tags[sub]); add('tagsQ',tags[sub].roll(1,1))
        for name,diff in [('dP',dp),('dV',dv),('logwrite',lc)]:
            add(name+'Tags',diff@tags); add(name+'Novel',diff.masked_fill(seen,0)@tags)
            for group,where in [('old',oldcnt>0),('seen',seen),('rand',seen.roll(1,0)),('content',seen&(~tags[:,0].bool()))]: add(name+group,(diff*where).sum(-1))
        for name,dm in [('full',(cache['z']-cut['z'])),('write',write),('d0',cache['d0']-cut['d0']),('d1',cache['d1']-cut['d1']),('h0',cache['h0']-cut['h0']),('h1',cache['h1']-cut['h1'])]:
            dy=dm@m.unembed.T; dy-=dy.mean(-1,True)
            add('increment'+name,(dy*lc).sum(-1)/cache['z'].square().mean(-1).add(1e-6).sqrt()); add('dy'+name,dy.square().sum(-1))
        add('total',lc.square().sum(-1))
        add('a1',a.diagonal(-1,dim1=-2,dim2=-1).new_zeros(sub.size())+(a*(last==1)).sum(-1)); add('qk1',(pr*(last==1)).sum(-1)); add('qk2',(cu*(last==1)).sum(-1))
        add('p0',p[...,0]); add('dP0',dp[...,0]); add('dV0',dv[...,0]); add('dPyou',dp[...,m.id['你']]); add('dVyou',dv[...,m.id['你']]); add('dPsay',dp[...,m.id['我']]); add('dE',p.max(-1).values-off[0].max(-1).values)
    R={i:th.cat(x) for i,x in rec.items()}; late=th.arange(T)>=12
    for name,y in R.items():
        if y.ndim==2: print(name,'%.6f %.6f %.6f'%(y[:,late].mean(),y[:,late].std(),(y[:,late]>0).double().mean()))
    for key in ['dP','dV','logwrite']:
        for xlabel in ['tagsOld','tagsW']:
            for ylabel in [key+'Tags',key+'Novel']:
                x=R[xlabel][:,late].flatten(0,1); y=R[ylabel][:,late].flatten(0,1); x-=x.mean(0); y-=y.mean(0); xy=(x*y).mean(0); corr=xy/(x.std(0)*y.std(0)).clamp_min(1e-10); size=xy/x.std(0).clamp_min(1e-10)
                print(xlabel,ylabel,'corr',[(i,round(corr[i].item(),3),round(size[i].item(),4)) for i in corr.argsort(descending=True)[:10].tolist()]); print('size',[(i,round(corr[i].item(),3),round(size[i].item(),4)) for i in size.argsort(descending=True)[:8].tolist()])
    for sign in ['。','你。','愛你。','他你。','字。','了。','我。','聲。','月。','年。','歌。','我愛','你愛','愛','聽','的','~','還','我','你']:
        sel=late.expand_as(ids).clone()
        for i,ch in enumerate(sign[::-1]): sel &= (ids.roll(i,1)==m.id[ch])
        if sign=='你。': sel &= (ids.roll(2,1)!=m.id['愛'])
        if sel.any(): print('after',sign,int(sel.sum()),' '.join(k+'=%.4f'%R[k][sel].mean() for k in ['a1','qk1','qk2','p0','dP0','dV0','dPyou','dVyou','dPsay','normTV','copy']))
    print('Late contribution to logit change:',[(k,round((y[:,late].mean()/R['total'][:,late].mean()).item(),5)) for k,y in R.items() if k.startswith('increment')])

if __name__=='__main__':
    m=init(); tab=static(m); s=Path('discovery-stock.txt').read_text().replace('␠',' ').splitlines(); ids=th.tensor([m.encode(line.replace('⏎','\n')) for line in s]); assert ids.size()==(384,81)
    explore(m,tab,ids); hashgate('end')
