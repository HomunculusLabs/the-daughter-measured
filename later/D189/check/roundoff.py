"""Supplement only: re-use the pinned study's replay() with original arithmetic order to
check the two order-sensitive roundoff numbers. The independent result is replay.py.
Does not invoke the study's main, Design constructor, sampler or I/O helpers.
"""
import sys
sys.dont_write_bytecode=True
import csv,hashlib,runpy
from pathlib import Path
from types import SimpleNamespace
import torch as t
assert Path.cwd().name=='20261227-burn-D189-v'
src=Path('../20261227-burn-D189'); log=Path('output.txt'); rec=log.read_text()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert 'RECEIPT PASS' in rec and sha(src/'analyze.py')=='400b96de3265ea78203a5df29b1b6afefb9ea13b9ce104644863e4f5022bb132'
for p in src.iterdir():
    if p.is_file():assert str(p)+' '+sha(p) in rec
study=runpy.run_path(str(src/'analyze.py'))
assert sha(study['WEIGHT']) in rec
m=study['load'](threads=1);assert t.get_num_threads()==1 and m.embed.device.type=='cpu'
W=m.W;O=W['output.meaning'];D=W['descriptors'];T=study['T']; r=study['replay']; B=study['B']
config=SimpleNamespace(m=m,lag=t.ones(T,T,dtype=t.bool).tril(-4),
    pos=W['position.1'][:T,:T].masked_fill(t.ones(T,T,dtype=t.bool).triu(1),-t.inf).softmax(-1),
    in_absent=(W['input.word']+W['input.meaning'][:,:96]@D[:96]).T,
    in_sound=(W['input.meaning'][:,96:]@D[96:]).T,
    scale=(m.embed.square().mean(-1,True)+1e-6).sqrt())
with (src/'matches.tsv').open() as fp:
    a,b=t.tensor([m.encode(v['a']+v['b']) for v in csv.DictReader(fp,delimiter='\t')]).T
C=[W['output.word']]+[O[:,l:h]@D[l:h] for l,h in [(0,96),(96,115),(115,128)]]
vecs=[c[:,a]-c[:,b] for c in C]; dv=m.unembed[a].T-m.unembed[b].T; bias=W['bias'][:T,a]-W['bias'][:T,b]
D2=D.clone();D2[96:115]=0; reduced=(W['output.word']+O@D2)[:,t.cat([a,b])]
pages=t.tensor([m.encode(line.replace('⏎','\n').replace('␠',' ')) for line in (src/'fresh.txt').read_text().splitlines()])
first=second=0.
for j in range(0,len(pages),B):
    states,_=r(config,pages[j:j+B,:T],False,j==0)
    odds={key:z@dv+bias for key,z in states.items()}
    for k in ['qk','pos','red']:
        pairs=[(k,k+'_cut')]
        if k!='red': pairs+=[(k+'_ns',k+'_cut'),(k,k+'_ns')]
        for up,down in pairs:
            z=states[up]-states[down]; terms=[z@v for v in vecs]; delta=odds[up]-odds[down]; left,right=(z@reduced).chunk(2,-1)
            first=max(first,float((sum(terms)-delta).abs().max()))
            second=max(second,float((delta-terms[2]-(left-right)).abs().max()))
lines=['Supplement: original source replay() and operation order; order-specific maxima on %d stored pages, batch %d.'%(len(pages),B)]
for label,result in [('exact four-block log-odds identity',first),('subtract final vs direct edited readout',second)]:
    s=label+' %.10g'%result
    assert s in (src/'output.txt').read_text() and result<1e-9,s
    lines.append('Reproduced '+s)
for p in src.iterdir():
    if p.is_file():assert str(p)+' '+sha(p) in rec
assert sha(study['WEIGHT']) in rec
lines+=['roundoff.py sha256 '+sha(__file__),'Source-order checks PASS; source directory hashes and model unchanged '+sha(study['WEIGHT'])]
print(*lines,sep='\n')
with log.open('a') as fp:print(*lines,sep='\n',file=fp)
