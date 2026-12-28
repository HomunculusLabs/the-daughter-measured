"""Post-reading check on what the original index calls 'image probability'. Not a verdict gate."""
import sys
sys.dont_write_bytecode=True
from stock import IMG,D,corpus,site_lists,load,gate
from pathlib import Path
from collections import defaultdict,Counter
import torch
@torch.inference_mode()
def main():
    gate()
    m=load(threads=1)
    data=corpus('NEW','on')
    within,bound=site_lists(data,374712551)
    # One forward yields both responses by causality. Keep original ten-position matching weights.
    A=Counter((t-1)//10 for i,t in within);B=Counter((t-1)//10 for i,t in bound)
    buckets=defaultdict(list)
    for i,t in within:buckets[t].append(i)
    im=m.encode(IMG);word=[i for i,ch in enumerate(m.vocab) if ch not in '＊~。，？！\n ']
    total=torch.zeros((2,3),dtype=D)
    for t,ix in sorted(buckets.items()):
        b=(t-1)//10;w=B[b]/len(bound)/A[b]
        for i in range(0,len(ix),48):
            prefix=[m.encode(data[p][:t]+'~') for p in ix[i:i+48]]
            logits=m.forward(torch.tensor(prefix))[:,-2:,:]/.85
            logits[:,:,1]=-torch.inf
            p=logits.softmax(-1);a=p[:,:,im].sum(2);v=p[:,:,word].sum(2)
            total+=w*torch.stack([a,v,a/v],2).sum(0)
    print('Post-reading diagnostic, identical NEW ON sites and weights, within',len(within),'matched to between',len(bound))
    for key,v in zip(('base','insert'),total):
        print(key,'P(image next) %.4f%% ; P(word next) %.4f%% ; mean P(image | word next) %.4f%%'%tuple((100*v).tolist()))
    assert '%.4f %.4f'%tuple((100*total[:,2]).tolist())=='8.4729 19.0482'
    print('Conditional comparison rechecked. Unconditional result is verifier-only, not part of the registered decision.')
    gate()
if __name__=='__main__':
    with Path('denominators.log').open('w',buffering=1) as f:sys.stdout=f;main()
