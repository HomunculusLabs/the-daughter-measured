"""Read-only inputs for matching. No output fields, model, or fresh data."""
from pathlib import Path
import hashlib
ROOT = Path(__file__).resolve().parent
D78 = ROOT.parent/'20261225-burn-D78'
TARGET = (8,106,121)
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def field_rows(name, idx, expected):
    path=D78/name
    assert sha(path)==expected
    with path.open() as f:
        hdr=next(f).rstrip('\n').split('\t',idx)[:idx]
        for line in f:
            yield dict(zip(hdr,line.rstrip('\n').split('\t',idx)[:idx],strict=True))
def profiles():
    C={int(r['neuron']):r for r in field_rows('census.tsv',22,'4fe86fd89c4dac559e43734a0a74b2c0ec1cbb7a12e9990c726d9899cf5ac4fe')}
    Z={}
    for r in field_rows('by_char.tsv',9,'c3cd9f6e7a9634742ecbc483f04483516249fe4fc3a858f785239c74f244f3a5'):
        if r['char']!='。':continue
        j=int(r['neuron']); c=C[j]; a=float(r['input_mean_act'])
        Z[j]=(float(r['frozen_recall']),float(r['frozen_share']),a, a/float(c['act_mean']),c['max_mean_char'], c['top_read'],c['own_K90'])
    assert len(Z)==len(C)==128
    return Z
if __name__=='__main__':
    print('phase 1 preregistered',sha(ROOT/'PREREG.md'))
    print('D78 historic inputs: L0 id recall share mean_act lift max_mean_char top_read K90')
    Z=profiles()
    for j,z in sorted(Z.items(),key=lambda p:-p[1][1]):
        if z[0]>=0.30 or j in TARGET:
            print('n%03d'%j,'%.4f %.4f %.5f %.3f'%z[:4],*z[4:])
