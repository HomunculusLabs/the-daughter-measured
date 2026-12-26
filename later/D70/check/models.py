"""Recalculate D70 measures through the native model, keeping per-poem data for resampling."""
import sys
sys.dont_write_bytecode=True
from base import *
class Capture(Daughter):
    def __init__(self,m,mode='normal'):
        v=m.W.copy(); self.mode=mode
        if mode=='strip':
            v['descriptors']=v['descriptors'].clone();v['descriptors'][96:]=0
        if mode=='mute':
            v['layers.1.first']=v['layers.1.first'].clone();v['layers.1.first'][125]=0
        super().__init__(v,{'config':m.c,'vocab':V})
    def _scores(self,x,name,index):
        scores=super()._scores(x,name,index)
        if name=='layers.0.heads.0' and self.mode=='cut':
            # One targeted deletion per context, last query, no earlier changes.
            scores[t.arange(len(x)),-1,self.start]=-t.inf
        if name=='pointer':
            self.last=x; self.score=scores
            if self.mode in ('off','cut'):return t.full_like(scores,-t.inf)
        return scores

def pointer(ids,sc,strip=None):
    # target j>=1 has the cue at j-1. Query index 20..79. Include slot 0 as a competitor with no cue.
    q=ids[:,20:,None]; prior=ids[:,None,:-1]
    past=t.arange(79)<t.arange(20,80)[:,None]
    exact=(q==prior)&past
    have=exact.any(-1)
    def top(scores):
        j=scores[:,20:].argmax(-1)
        return (j>0)&(ids.gather(1,(j-1).clamp(min=0))==q.squeeze(-1))
    win=top(sc); assert not (win&~have).any()
    d={'hits':win.sum(1),'can':have.sum(1)}
    if strip is None:return d
    cq=rhy[q]; cp=rhy[prior]; use=past&~exact&(cq!=-1)&(cp!=-1)
    yes=use&(cq==cp); no=use&(cq!=cp)
    compare=have&yes.any(-1)&no.any(-1)
    pairable=have&(cq.squeeze(-1)>=0)
    def cue(score):
        unpos=score[:,20:,1:]-W['position.2'][20:80,1:80]
        def mean(flag):return unpos.masked_fill(~flag,0).sum(2)/flag.sum(2).clamp(min=1)
        return mean(yes)-mean(no)
    regular=cue(sc); change=cue(strip)-regular
    non97=compare&(cq.squeeze(-1)!=97)
    particles=t.tensor([c in '了呢啊呀嗎吧啦嘛也兮的著過麼' for c in V])
    for i,flag in enumerate((compare,non97,non97&~particles[q[:,:,0]])):
        d['n'+str(i)]=flag.sum(1);d['cue'+str(i)]=(regular*flag).sum(1);d['strip'+str(i)]=(change*flag).sum(1)
    d['ch']=pairable.sum(1);d['hitdel']=(top(strip)&pairable).sum(1)-(win&pairable).sum(1)
    return d

def same(ids):
    # Directly test nested softmax reweighting, including the change to copy mass.
    reg=Capture(ms); chg=Capture(mf); k=delta[0].exp(); c={};d={}
    a=reg.forward(ids,c).exp(); b=chg.forward(ids,d).exp()
    assert t.equal(reg.last,chg.last) and t.equal(reg.score,chg.score) and all(t.equal(c[key],d[key]) for key in c if key!='copy')
    copy=t.zeros_like(a).scatter_add_(2,ids[:,None,:].expand_as(c['copy']),c['copy'])
    adjusted=(a-copy)*k+copy; z=adjusted.sum(-1,keepdim=True)
    err=float((b-adjusted/z).abs().max()); budget=float((d['copy']-c['copy']/z).abs().max())
    sr=Capture(ms,'strip'); sf=Capture(mf,'strip');sr.forward(ids);sf.forward(ids)
    assert t.equal(sr.score,sf.score)
    print('Same stock prefixes replayed',ids.numel(),'pre-bias states, cache and pointer scores (also stripped) identical; predictive error',err,'copy error',budget)
    assert max(err,budget)<1e-9
    # Independent power test on the actual same-input replay: change a trained entry and check that the state equality fails.
    alarm=Capture(mf); key='layers.0.heads.0.q';alarm.W[key]=alarm.W[key].clone();alarm.W[key].view(-1)[2266]+=.001; alarm.forward(ids)
    movement=float((alarm.last-reg.last).abs().max());print('Positive control 0.001 query entry 2266 state movement',movement);assert movement>1e-9

def evaluate(m,arm):
    main=texts('main',arm); off=texts('off',arm)
    full=encode(list(main.values())[:10000]); ids=full[:,:80].contiguous();other=encode(off.values())[:,:80].contiguous()
    if arm=='stock': same(ids[:64])
    normal,strip,mute,none,cut=(Capture(m,x) for x in ['normal','strip','mute','off','cut'])
    for seed in (70000112,70002978,70008885):
        assert m.generate('~',80,.85,seed)==main[seed] and none.generate('~',80,.85,seed)==off[seed]
    ritual=m.generate('~',80,.85,20261225).replace('\n','⏎'); assert ritual in (D/'poem.txt').read_text()
    print(arm,'on/off generate spot checks passed; ritual at 0.85:',ritual)
    j=t.arange(80); start=t.where(ids==I['~'],j,0).cummax(1).values
    pos=j-start; stops=(ids==I['。'])&(pos>=1)&(pos<=5)
    d={'pos':pos,'heavy':(full[:,1:]==I['~']).sum(1)>=3,'fN':stops.sum(1)}
    mask1=t.arange(384)==1
    def tilde(logp):return (logp.masked_fill(mask1,-t.inf)/.85).softmax(-1)[:,I['~']]
    def entropy(lp):return -(lp.exp()*lp).sum(2).mean(1)/t.log(t.tensor(2.))
    collector={}; h=t.zeros(128); nstate=0
    for i in range(0,len(ids),80):
        batch=slice(i,i+80); x=ids[batch]; cache={};a=normal.forward(x,cache)
        if i<400:
            h+=normal.last.sum((0,1));nstate+=x.numel()
        strip.forward(x)
        z=pointer(x,normal.score,strip.score)
        z['B']=cache['copy'].sum(-1); z['H']=entropy(a);z['m0']=a[:,:,I['月']].exp().sum(1)
        act=cache['layers.1.mlp'][:,:,125];z['peak']=act.amax(1);z['level']=act.mean(1);z['alive']=(act>0).sum(1)
        z['m1']=mute.forward(x)[:,:,I['月']].exp().sum(1)
        z['Hoff']=entropy(none.forward(other[batch]))
        stop=stops[batch]; raw=(normal.last[stop]@m.unembed.T)+m.W['bias'][0]
        z['f0']=t.zeros(len(x)).scatter_add_(0,stop.nonzero()[:,0],tilde(raw))
        if arm=='stock':
            weights=m.W['bias'][0]+normal.last@m.unembed.T
            z['B_adj']=z['B']/(1+(1-z['B'])*(weights.softmax(-1)[:,:,edit]@(delta[0,edit].exp()-1)))
            z['f0_adj']=t.zeros(len(x)).scatter_add_(0,stop.nonzero()[:,0],tilde(raw+delta[0]))
        for key,val in z.items():collector.setdefault(key,[]).append(val.clone())
        if (i+80)%2000==0:stamp(arm,'poems complete, f2 pending',i+80)
    d.update({k:t.cat(v) for k,v in collector.items()});d['hidden400']=h/nstate
    d['f1']=t.zeros(len(ids));d['f1_adj']=t.zeros(len(ids))
    for step in range(1,80):
        for p in stops[:,step].nonzero().flatten().split(128):
            if not len(p):continue
            cut.start=start[p,step]; lp=cut.forward(ids[p,:step+1])[:,-1]
            d['f1'][p]+=tilde(lp); d['f1_adj'][p]+=tilde(lp+delta[0])
    print(arm,'query hits and counts',int(d['hits'].sum()),int(d['can'].sum()),'rate',float(100*d['hits'].sum()/d['can'].sum()),'budget',float(d['B'].mean()),'Hoff',float(d['Hoff'].mean()),'f2',float(100*d['f1'].sum()/d['fN'].sum()))
    t.save(d,arm+'-audit.pt');stamp(arm,'per-poem stats saved')

def anchors():
    a=texts('anchor'); model=Capture(ms); nums={}
    for k,begin,n in [('D63',50001,400),('D15',1,400),('D16',2001,1000),('D18',180001,1000),('D25',2500001,2000),('D51',5100001,4000)]:
        z=[]; top=0
        for x in encode(a[j] for j in range(begin,begin+n))[:,:80].split(80):
            c={};model.forward(x,c);top=max(top,float(c['layers.1.mlp'][:,:,125].max())); z.append(t.stack(list(pointer(x,model.score).values()),1))
        nums[k]=t.cat(z); h,can=nums[k].sum(0);print(k,'fresh anchor replay',int(h),int(can),f'{100*h/can:.2f}%','peak',f'{top:.4f}')
    t.save(nums,'anchors-audit.pt')
if __name__=='__main__':
    for name,m in [('stock',ms),('fork',mf)]:evaluate(m,name)
    anchors();integrity('end');stamp('forward computation complete')
