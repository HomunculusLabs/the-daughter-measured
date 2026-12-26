"""D98 — run in this directory using .../20261225/dpy analyze.py .
The full report is output.txt (overwritten), per-pair raw continuations in pairs-*.jsonl.
Dependencies are the two adjacent modules, lane common.py and D53 stock archive.
"""
import sys,os,time
sys.dont_write_bytecode=True
from pathlib import Path
from contextlib import redirect_stdout
import hashlib,gzip,json,traceback,resource
BASE=Path(__file__).resolve().parent
assert BASE==Path.cwd()
sys.path.insert(0,str(BASE.parent.parent/'tools'))
SHA='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
ARCH=BASE.parent/'20261225-wave7-D53'/'poems.jsonl.gz'
DATA='fba3be7c1d77f2e0d7f32e5ca6f3966054b08d95fbebdb59dddadf861ab5f5cf'
FIRST=53000001; N=290000; STAMP=time.monotonic()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def note(k):print('TIMING %.2fs'% (time.monotonic()-STAMP),k,'peak_rss_KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)

def run():
    print('D98 | questions and answers | Daughter EIM-1 | runner-astra | 2026-12-25 | D42 extension | D53 archive')
    for p in ['PREREG.md','analyze.py','natural.py','circuit.py']: print(p,'sha256',sha(p))
    try:
        from common import load,WDIR,torch
        w=Path(WDIR)/'model.safetensors'; h=sha(w); print('weights sha256 START',h,flush=True); assert h==SHA
        m=load(threads=1)
    except Exception as e:
        print('blocked:',repr(e)); raise
    torch.set_grad_enabled(False)
    import natural,circuit
    print('torch',torch.__version__,'CPU threads',torch.get_num_threads(),'nice',os.nice(0),'dtype',m.embed.dtype, 'vocab',len(m.vocab))
    assert m.embed.device.type=='cpu' and torch.get_num_threads()==1 and os.nice(0)>=15
    print('D53 archive',ARCH.name,'sha256',sha(ARCH)); assert sha(ARCH)==DATA
    with gzip.open(ARCH,'rt',encoding='utf8') as f: poems=[json.loads(x) for x in f]
    assert len(poems)==N and all(t[0]=='~' and len(t)==81 for t in poems)
    assert set(''.join(poems))<=set(m.vocab)-{'＊'}
    print(f'poems={N} seeds={FIRST}..{FIRST+N-1} bare ~ plus 80 tokens T=0.85; alphabet and lengths PASS')
    picks=[(N-1)*k//9 for k in range(10)]
    assert all(m.generate('~',80,temperature=.85,seed=FIRST+p)==poems[p] for p in picks)
    print('GATE generate() replay',len(picks),'of',len(picks),'PASS',[FIRST+p for p in picks])
    eng=circuit.Tail(m); eng.check(poems);note('model + corpus gates')
    selected,(A,B,cov)=natural.nat(poems,FIRST);note('natural estimates')
    C,D=circuit.experiment(m,eng,poems,selected,FIRST);note('paired interventions')
    score=sum((A,B,C,D));lim=(len(selected['U'])<500 or cov<.70)
    status='REFUTED' if score==0 else ('SUPPORTED' if score==4 and not lim else 'PARTIALLY SUPPORTED')
    s=m.generate('~',80,temperature=.85,seed=20261225); Path('poem.txt').write_text(s,encoding='utf8')
    print('ritual seed=20261225',repr(s))
    h=sha(w);print('weights sha256 END',h);assert h==SHA
    print('GATES PASS. Matching at least 10 controls per cell. Paired 16 draws; 95% pointwise intervals.')
    print(f'VERDICT {status} {score}/4 A={A} B={B} C={C} D={D} limited_support={lim}',flush=True)
    note('done')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8',buffering=1) as out,redirect_stdout(out):
        try: run()
        except BaseException:
            traceback.print_exc(file=out);raise
