"""Post-registration illustration only. Verify the actual first draws on the
stock reader and stock generator; no additional tests or changes to verdict."""
import sys
sys.dont_write_bytecode=True
import torch
from machine import open_model, check_files, load_panel, pretty, TEMP, T, PANEL

m=open_model()
ids=load_panel(m,'fresh')
seed=PANEL['fresh'][0]
print('DESCRIPTIVE APPENDIX | first draws from the saved fresh panel, both ghosts; non-gating')
for ch in '貓幸':
    c=m.id[ch]
    for i in (ids==c).any(dim=1).nonzero().flatten().tolist():
        t=ids[i].tolist().index(c)
        row=ids[i,:t]
        tokens=m.generate('~',n=T,temperature=TEMP,seed=seed+i)
        assert tokens==m.decode(ids[i].tolist())
        lp=m.forward(row[None,:])[0,-1]
        raw=int((lp>lp[c]).sum())+1
        lp[1]=-torch.inf
        allowed=int((lp>lp[c]).sum())+1
        draw=(lp/TEMP).softmax(-1)[c].item()
        print(f'stock replay {ch} seed {seed+i} draw {t} raw {raw}/384 allowed {allowed}/383 q {draw:.8g} prefix {pretty(m.decode(row.tolist()))}')
check_files('POST')
