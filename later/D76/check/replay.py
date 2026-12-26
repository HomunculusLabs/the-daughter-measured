"""Replay only, separate from independent model and statistics. Run via dpy here.
Keep this run's reproduction of the source and its receipts in a local subdir.
"""
import sys
sys.dont_write_bytecode = True
import hashlib, os, re, runpy, shutil, time
from pathlib import Path
here = Path(__file__).resolve().parent
assert Path.cwd() == here and here.name == '20261225-burn-D76-v'
orig = here.with_name('20261225-burn-D76')
out = here/'replay'
out.mkdir(exist_ok=True)
assert out.resolve().parent == here
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(orig/'analyze.py') == 'd53427ff7cd869f61463940a0a449e7ff53471e37960838fd731b9f19d5c679e'
assert sha(orig/'PREREG.md') == '278b26ed76fd4906032a0fc0afbc41844ab319d62086d9e9b74d8026974ac22f'
assert sha(orig/'output.txt') == 'c9681345529ebb595b5b27ae487cf41ca2b603b82a30ab8e767da972c7314e23'
for name in ('PREREG.md','analyze.py'):
    shutil.copyfile(orig/name,out/name)
    assert sha(out/name)==sha(orig/name)
# The lane loader is one further parent up here than in the worker's directory.
sys.path.insert(0,str(here.parents[1]))
os.chdir(out)
print('D76 exact-source replay, isolated directory',out,flush=True)
runpy.run_path('analyze.py',run_name='__main__')
summary = []
for name in ('poem.txt','trace.tsv','analyze.py','PREREG.md'):
    assert sha(orig/name)==sha(out/name),name
    summary.append(f'{name} exact SHA256 match {sha(out/name)}')
def lines(folder):
    return [re.sub(r'(elapsed|wall)=[0-9.]+s',r'\1=<timing>',s) for s in (folder/'output.txt').read_text().splitlines()]
a,b = lines(orig), lines(out)
bad = [(i,x,y) for i,(x,y) in enumerate(zip(a,b),1) if x!=y]
summary.append(f'Original replay vs source output (only elapsed and wall timing ignored): original={len(a)} replay={len(b)} mismatches={len(bad)}')
summary.extend(str(x) for x in bad)
print(*summary,sep='\n')
(out/'comparison.txt').write_text('\n'.join(summary)+'\n')
assert a==b
