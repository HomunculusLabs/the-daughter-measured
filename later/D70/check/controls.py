"""Bounded audit of the control anchors for the remaining families, same shared CPU wrapper."""
import sys
sys.dont_write_bytecode=True
from models import *
from collections import Counter
anchor=texts('anchor')
def pages(first,num):return encode(anchor[i] for i in range(first,first+num))
plain=Capture(ms); bare=Capture(ms,'strip')
# Demonstrate that the measurement really does see a large wrong intervention.
D63=pages(50001,400); totals=Counter()
for x in D63[:,:80].split(80):
    plain.forward(x);bare.forward(x)
    for k,y in pointer(x,plain.score,bare.score).items():totals[k]+=float(y.sum())
strips=[totals[f'strip{i}']/totals[f'n{i}'] for i in range(3)]
ch=100*totals['hitdel']/totals['ch'];raw=[totals[f'cue{i}']/totals[f'n{i}'] for i in range(2)]
print('D63 all / no97 / no97-no particles:',*[int(totals['n'+str(i)]) for i in range(3)],'plain',*[f'{x:.4f}' for x in raw],'strip deltas',*[f'{x:.4f}' for x in strips],'hits delta %.3f'%ch)
assert [round(v,4) for v in raw+strips]==[-.1842,-.0775,-.1552,-.2511,-.2483] and round(ch,3)==-1.875
stamp('D63 anchor and power control PASS')
# D16: actual one-query link removal, with native scoring on each truncated prefix.
x=pages(2001,1000)[:,:80];start=((x==I['~'])*t.arange(80)).cummax(1).values;pos=t.arange(80)-start
qual=(x==I['。'])&(pos>0)&(pos<=5);assert qual.sum()==3425
cut=Capture(ms,'cut');off=Capture(ms,'off');sums=t.zeros(2);att=0.
def tilde(lp):
    logits=lp/.85; logits[:,1]=-t.inf;return logits.softmax(1)[:,0].sum()
for ids,selected in zip(x.split(80),qual.split(80)):
    c={};lp=off.forward(ids,c);sums[0]+=tilde(lp[selected]);r,j=selected.nonzero().T
    earlier=(ids[r]==0)&(t.arange(80)<j[:,None]); op=(earlier*t.arange(80)).amax(1);att+=float(c['layers.0.heads.0'][r,j,op].sum())
for j in range(1,80):
    for ix in qual[:,j].nonzero().flatten().split(100):
        if len(ix):
            cut.start=start[ix,j];sums[1]+=tilde(cut.forward(x[ix,:j+1])[:,-1])
values=sums*100/int(qual.sum());v=list(map(float,values))+[float(values[1]-values[0]),att*100/int(qual.sum())];print('D16 places',int(qual.sum()),'base cut delta attention',*[f'{z:.1f}' for z in v]);assert [round(z,1) for z in v]==[17.8,33.5,15.7,61.4]
stamp('D16 anchor and power control PASS')
# D18: does silencing a different neuron give a clearly larger effect?
moon=[plain,Capture(ms,'mute'),Capture(ms)];key='layers.1.second';moon[-1].W[key]=W[key].clone();moon[-1].W[key][:,41]=0
p=t.zeros(3);peak=0.
for ids in pages(180001,1000)[:,:80].split(80):
    for j,m in enumerate(moon):
        c={};lp=m.forward(ids,c);p[j]+=lp[:,:,I['月']].exp().sum()
        if j==0:peak=max(peak,float(c['layers.1.mlp'][:,:,125].amax()))
u,v=[float(z) for z in (p[1:]/p[0]-1)*100];print('D18 n125 peak %.4f; moon chance relative change, n125 %+.2f%% n41 %+.2f%%'%(peak,u,v));assert round(peak,4)==.7965 and round(u,2)==.12 and abs(v)>.02
stamp('D18 anchor and power control PASS')
# D25: reproduce b9 with exactly the registered subset and all-bin coverage.
x=pages(2500001,2000);bs=[]
for ids in x[:,:80].split(80):
    c={};plain.forward(ids,c);bs.append(c['copy'].sum(2))
bs=t.cat(bs);j=t.arange(80);pos=j-((x[:,:80]==0)*j).cummax(1).values;heavy=(x[:,1:]==0).sum(1)>=3
curves=[];matched=[]
for l,h in [(0,1),(1,2),(2,4),(4,8),(8,16),(16,80)]:
    q=(pos>=l)&(pos<h);curves.append(float(bs[q].mean()));mask=q&heavy[:,None];matched.append(((mask*bs).sum(0)/mask.sum(0))[16:])
matched=t.stack(matched);avail=matched.isfinite().all(0);rise=float((matched[5]-matched[2])[avail].mean());plainrise=curves[5]-curves[2]
print('D25 generated 3+ marks heavy poems',int(heavy.sum()),'bins',*[f'{z:.3f}' for z in curves],'plain and matched %.3f %.3f'%(plainrise,rise));assert [round(v,3) for v in curves+[plainrise,rise]]==[.104,.122,.182,.217,.255,.343,.161,.067]
stamp('D25 anchor PASS');integrity('end');print('Control anchor reruns complete')
