"""Exclusion rehearsal. Only reference excerpts and formatting perturbations, never candidates."""
import sys
sys.dont_write_bytecode=True
from admit import *

def test():
    with gzip.open(ROOT/'ref/classical.txt.gz','rt',encoding='utf8') as f: classical=next(han(x)[:14] for x in f if len(han(x))>=14)
    a=obj(ROOT/'ref/anchors.json'); anchor=han(a['Z01'])[:9]; clone=next(han(s)[:16] for s in stock() if len(han(s))>=16)
    pieces=[classical,'，'.join(classical),anchor,a['uncertain-holdout'],clone,'。'.join(clone),'','~',t2s([classical])[0]]
    got=archive_hits(pieces); result={}
    for i,want in enumerate(['classical','classical','anchor','anchor-clause','stock','stock',None,None,'classical']):
        require((want in got[i] if want else not got[i]),f'archive case {i} expected {want} got {got[i]}'); result[str(i)]=sorted(got[i])
    print('reference-only mutation screen',norm(result))
    pin=['admit.py','test_archive.py','core.py','ref/anchors.json','ref/classical.txt.gz','ref/classical-s.txt.gz','ref/classical.json',str(BANK)]
    return dict(result='PASS',cases=result,hashes={k:sha(ROOT/k) for k in pin})
if __name__=='__main__':
    require(not (ROOT/'MANIFEST.sha256').exists(),'sealed')
    save('archive_check.json',test())
