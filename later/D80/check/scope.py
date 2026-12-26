"""Post hoc challenge to the lead's 'more often', not another registered test.
Direct stock prefix rerun on the winter stratum, changing ONLY the final id.
"""
import sys,time
sys.dont_write_bytecode=True
from anchor import corpus,load,sha,wt,expected,root
import torch
sys.stdout=open('output.txt','a',buffering=1)
torch.set_grad_enabled(False); torch.set_default_dtype(torch.double)
assert sha(wt)==expected
print('Post hoc wording challenge; direct stock on H冬. scope.py',sha(__file__))
m=load(threads=1); _,x,src=corpus(m,'on'); assert sha(src) in (root/'output.txt').read_text()
p,t=(x[:,:-1]==m.id['冬']).nonzero(as_tuple=True); rank=t.argsort(); p=p[rank]; t=t[rank]; q=m.id['月']
ver=torch.load('effects.pt',map_location='cpu',weights_only=True)
print('Winter histories:',len(p),'sites in',p.unique().numel(),'poems')
means=[]
for c in '冬歲':
    blocks=[]
    for j in range(0,len(t),48):
        ix=p[j:j+48]; col=t[j:j+48]; row=torch.arange(len(ix))
        prefix=x[ix,:int(col.max())+1].clone(); prefix[row,col]=m.id[c]
        lp=m.forward(prefix)[row,col]
        unmasked=lp[:,q].exp(); temp_only=(lp/.85).softmax(-1)[:,q]
        lp[:,1]=-torch.inf
        masked=lp.softmax(-1)[:,q]; sampled=(lp/.85).softmax(-1)[:,q]
        blocks.append(torch.stack([unmasked,masked,temp_only,sampled],1))
    probs=torch.cat(blocks); means.append(probs.mean(0))
    err=max(float((probs[:,i]-ver[k][ver['winter']][rank]).abs().max()) for i,k in [(0,c),(3,'sample'+c)])
    print(c,'max error raw and sampler vs branching',err); assert err<1e-10
for label,a,b in zip(('T=1 unmasked','T=1 masked','T=0.85 unmasked','T=0.85 masked'),*means):
    print('H冬',label,'冬 %.4f%% 歲 %.4f%% 冬−歲 %+.2fpp'%(100*a,100*b,100*(a-b)))
assert means[0][0]<means[1][0] and means[0][3]>means[1][3]
assert sha(wt)==expected
print('Direct scope check PASS: opposite signs; weights unchanged',sha(wt))
