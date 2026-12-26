"""Replay of D66 analysis with only output destinations redirected; independent derivation in analyze.py."""
import sys, os, io, contextlib, hashlib, re
from pathlib import Path
sys.dont_write_bytecode = True
here = Path.cwd()
assert here == Path(__file__).resolve().parent and here.name == '20261225-burn-D66-brief-v'
src = here.with_name('20261225-xmas-D66')
weights = Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
expected = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
assert digest(weights) == expected
script = src / 'analyze.py'
assert digest(script) == '84f3cc98ed83a39e8d3382d30c4176edee8f576e43fd8b8809f98f928dc3e13d'
def enforce(event, args):
    if event == 'open' and isinstance(args[0], (str,bytes)) and args[2] & (os.O_RDWR|os.O_WRONLY|os.O_TRUNC|os.O_CREAT):
        if Path(os.fsdecode(args[0])).resolve().parent != here:
            raise PermissionError(f'outside verification run: {args[0]}')
sys.addaudithook(enforce)
os.environ.update(TMPDIR=str(here), PYTHONDONTWRITEBYTECODE='1')
files = {'output.txt':'replay-output.txt','alphabet.tsv':'replay-alphabet.tsv'}
def scoped_open(p,mode='r',**kw):
    if 'w' in mode:
        assert Path(p).parent == src
        p = here / files[Path(p).name]
    return open(p,mode,**kw)
ns = {'__name__':'__main__','__file__':str(script), 'open':scoped_open}
print('Replaying', script, 'sha256',digest(script),'weights',digest(weights),flush=True)
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(script.read_bytes(), str(script), 'exec'),ns)
ns['OUT'].close()
with open('replay-summary.txt','w') as f:
    def log(*args):
        print(*args,flush=True);print(*args,file=f,flush=True)
    log('Source digest', digest(script), 'unchanged analysis code; routed writes to local replay files only.')
    def drop_clocks(txt): return re.sub(r'(?m)^(?:\d+ s)$|\[\d+ s\]','<time>',txt).splitlines()
    for orig, dst in files.items():
        a,b = (src/orig), (here/dst)
        log(orig, 'source sha256', digest(a), 'replay sha256',digest(b))
        x,y = map(lambda z:drop_clocks(z.read_text()),(a,b))
        d = [i for i,(s,t) in enumerate(zip(x,y),1) if s!=t]
        log('source/replay lines',len(x),len(y),'different excluding runtime:',d)
        for i in d: log('line',i,x[i-1],'vs',y[i-1])
    log('source gates',ns['GATES']); log('replay verdict',ns['VERD'],'direction', ns['DIR'])
    n=ns['UT']; use={k:v for k,v in n.items() if len(k[1])==14 and k[1]<'12-18 16:49:26'}
    log('B, analyze.py: all collected',len(n),'time eligible',len(use),'excluded',len(n)-len(use),'no full time',sum(len(k[1])!=14 for k in n))
    log('B, btest rerun on eligible subset only',ns['btest'](use,60,False),'unfiltered hit counts',*[sum(bool(ns[label].search(' '.join(v))) for v in n.values()) for label in ('DEF','EXC')])
    log('Unrounded loss, gain, half loss:',ns['RES']['loss'],ns['RES']['gain'],ns['RES']['loss']/2)
    log('D53 stored poem, substrings',ns['bigC']['念','花'],'all 念',ns['uni']['念'],'nonterminal 念',sum(v for (c,_),v in ns['bigC'].items() if c=='念'),'暖 in closed stanzas', ns['oc']['暖'],ns['nr']['暖'])
    log('P1a, P1b, P2a, P2b, P3:',*[ns[k] for k in ('P1a','P1b','P2a','P2b','P3')]);log('D66 classification calibration',ns['FA'])
    log('weights unchanged',digest(weights));assert digest(weights)==expected
