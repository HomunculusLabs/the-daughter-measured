"""Prior sample only. Calibrate once. Use dpy from the run dir."""
import sys, gzip, os
sys.dont_write_bytecode=True
from design import *
from features import contrast,lexicon
import torch

def calibrate():
    assert os.nice(0)>=15 and torch.get_num_threads()==1
    assert sha('PREREG.md')==PRE and sha(WEIGHT)==WH
    assert sha('features.py')=='8c376c796bc66dc3683ee1210b31eb5a1f5658e5471b1ddd3ae93b22f79967a2'
    raw=[]; data=[]
    for arm,h in zip(('ON','CUT'),['7b1eef21fe7cc331836ca0ad868813b786402ec927ba28247d2a3a6dc79dedc5','db3c9bbde162a472e5a91fd194f6d69bfe07f8cd7df80c10a9e077562339e951']):
        f=D34/f'corpus-{arm}.txt.gz'; assert sha(f)==h; data.append(f)
        with gzip.open(f,'rt',encoding='utf8') as g: a=[t.rstrip('\n').replace('⏎','\n') for t in g]
        assert len(a)==3000 and all(t[0]=='~' and len(t)==81 for t in a); raw.append(a)
    lex=lexicon(raw[0][:1000]+raw[1][:1000]); feats={f:[] for f in 'XSEF'}; sizes=[]
    for on,cut in zip(raw[0][1000:],raw[1][1000:]):
        if not early(on,cut): continue
        a,b=mask(cut),mask(on); n=min(len(a),len(b),73); a,b=a[:n],b[:n]; sizes.append(n)
        allx=contrast(a,b,first(a,b),'F',lex)
        for f in feats:
            x=contrast(a,b,first(a,b),f,lex); assert x==allx[:len(x)]
            feats[f].append(x)
    coeff={}
    for f,arr in feats.items():
        x=torch.tensor(arr,dtype=torch.float64); n,k=x.shape
        scale=x.square().mean(0).sqrt(); scale[scale==0]=1; x=x/scale
        w=torch.linalg.solve((x.T@x)/n+0.10*torch.eye(k,dtype=x.dtype),x.mean(0))/scale
        assert w.isfinite().all(); coeff[f]=w.tolist()
    model=dict(lex=lex,coef=coeff)
    save('calibration.json',dumps(model))
    txt=f'D34 archived 3400001..3403000: 1000 pairs pooled dictionary, {n}/2000 early for ridge; calibration lengths {min(sizes)}..{max(sizes)}, 73 or shorter common prefix; mean square + 0.10 L2; dims '+str({f:len(c) for f,c in coeff.items()})+'\n'
    save('calibration.txt',txt); print(txt,end=''); return data

if __name__=='__main__':
    files=calibrate()
    if not P('freeze.lock').exists():
        seal('freeze.lock',files+['PREREG.md','power.py','design.py','features.py','calibrate.py','generate.py','reader.py','calibration.txt','calibration.json'])
    else: print('calibration exact match',check('freeze.lock'))
