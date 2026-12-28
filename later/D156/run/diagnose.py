import sys
sys.dont_write_bytecode=True
import ctypes, math, json, contextlib
from pathlib import Path
import simulate as sim
import torch

def diagnose():
    sim.guard('diagnostic');model=sim.load(threads=1);tags=sim.inputs(model)
    sim.compile_fit();d=sim.D(model,tags);d.seed(1562700);tally={k:0 for k in sim.BINS}
    old=sim.rows('attempt1.tsv');print('already',len(old))
    j=0
    while True:
        w=d.draw()
        if w.bin not in tally or tally[w.bin]==96:continue
        tally[w.bin]+=1
        if j==len(old):break
        assert w.g==float(old[j]['G']);j+=1
    x=w.x(); n=len(x)-8;out=(ctypes.c_double*7)();sim.native(n,(ctypes.c_int*n)(*x[8:]),0,out)
    print('D fit index',j,'G',w.g,'original 6 numbers',list(out),'x',x)
    Path('failure_x.json').write_text(json.dumps(x))
    # Only the definitions for the published grid and fit (no main or side effects).
    env={'torch':torch,'math':math,'F64':torch.float64}
    pub=(sim.ORIG/'analyze.py').read_text().splitlines()
    exec('\n'.join(pub[693:780]),env)
    r=env['fit_safe'](x[8:]);print('archive fit_safe',[(k,r[k]) for k in ('v14','ll','eps','dl','pl','ph')])
    print('top Han',[(sim.V[i],w.t[i],w.s[i]) for i in sorted(sim.HAN,key=lambda i:-w.s[i])[:26]])
    print('tail Han',[(sim.V[i],w.t[i],w.s[i]) for i in sorted(sim.HAN,key=lambda i:w.s[i])[:26]])
    print('largest ratio',sorted([(w.t[i]/max(1,w.s[i]),sim.V[i],w.t[i],w.s[i]) for i in sim.HAN],reverse=True)[:10])
if __name__=='__main__':
    with open('diagnostic.txt','w',buffering=1) as f,contextlib.redirect_stdout(f):diagnose()
