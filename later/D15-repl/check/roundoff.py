"""Post-replay numerical diagnostic only: trace differences for the unquoted tag-only controls."""
import sys
sys.dont_write_bytecode=True
from auditlib import *
sys.stdout=open('roundoff.txt','w',buffering=1)
m=begin()
import torch as t
_,keys=read_labels(m)
raw=m.W['descriptors'][:96].T.contiguous()
# In statistics_check.py the Gram matrix was formed before dividing by lengths.
gram=raw@raw.T
n=gram.diag().sqrt(); post=gram/(n[:,None]*n[None,:])
unit=raw/t.linalg.vector_norm(raw,dim=1,keepdim=True)
pre=unit@unit.T
diff=float((post-pre).abs().amax()); print('Tag-only cosine max delta normalize-after vs normalize-first',diff); assert diff<1e-13
left,right=t.combinations(t.where(keys[-1]>=0)[0],2).T
ok=keys[0][left]!=keys[0][right]; left=left[ok]; right=right[ok]
def direct(same,sim):
    y=sim[left,right]; x=y[same]; neg=y[~same].sort().values
    a=t.bucketize(x,neg,right=True); b=t.bucketize(x,neg,right=False)
    return float((a+b).sum())/(2*len(x)*len(neg))
controls=(root/'statistics.txt').read_text()
for label,codes in zip(['rhyme','initial','tone'],[keys[3],keys[1],keys[2]]):
    same=codes[left]==codes[right]
    a=direct(same,post); b=direct(same,pre)
    print('Tag-only',label,'normalize after',f'{a:.8f}','normalize first',f'{b:.8f}','absolute difference',f'{abs(a-b):.10f}')
    assert f'full={a:.8f} CHECK' in controls and abs(a-b)<1e-6
    comp(f'AUC same {label}: {b:.3f} ({int(same.sum())} pairs) full={b:.8f}')
assert not mismatches and controls.count(' CHECK')==3
print('All tag-only CHECK rows accounted for by order of normalization before ranking very close values. Not a reported brief number or decision gate.')
gate('post')
