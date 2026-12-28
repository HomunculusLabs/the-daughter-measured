"""D133 post-hoc supplement, run via dpy following analyze.py.
Descriptive counterexamples only, not an effect conditional on success or visibility.
Read canonical tables via csv (some anchors contain literal newlines). Also verify one-byte
repair against the preserved lock. Append a reproducible appendix to the primary output.
"""
from pathlib import Path
import csv, json, hashlib, tarfile, sys, io, contextlib
sys.dont_write_bytecode=True
TAG='\nSUPPLEMENT D133 | post hoc: does the string ever leave?\n'
def sha(b): return hashlib.sha256(b).hexdigest()
def verify_original():
    with tarfile.open('pre-fix.tar','r') as f:
        read=lambda name:f.extractfile(name).read()
        original=read('locked.sha256')
        assert sha(original)=='4316999cc8378c76915f9c4de74102942fe8f618f2bb18600420828e9db0eeb3'
        for line in original.decode().splitlines():
            expected,name=line.split('  '); prev=read(name)
            assert sha(prev)==expected
            if name=='analyze.py':
                assert prev.count(b'80% detection')==1
                prev=prev.replace(b'80% detection',b'80%% detection')
            assert prev==Path(name).read_bytes(),name
        assert read('PREREG.md')==Path('PREREG.md').read_bytes()
        print('Original locked inputs PASS. Change to analyze.py: one escaped percent for design header only. No ratings change. Pre-fix lock',sha(original))

def track(history,anchor,t):
    # Independent _push implementation. history includes starter and ends with restored token 128.
    buf=''; result=[]
    for i,c in enumerate(history):
        if len(buf)==128: buf=buf[64:]
        buf+=c
        if i>=t: result.append(anchor in buf)
    return result

def first_alarm(s):
    # Explicit trailing block scan with no cross-boundary reference.
    e=[0]*len(s)
    for i in range(4,len(s)):
        for lag in range(1,min(32,i-3)+1):
            if s[i-3:i+1]==s[i-3-lag:i+1-lag]: e[i]=1; break
        if i>=63 and sum(e[i-63:i+1])>=32: return i+1
    return 0

def append():
    verify_original()
    data={}
    with open('outcomes.tsv',newline='') as f:
        for row in csv.DictReader(f,delimiter='\t'):
            if row['group']!='case': continue
            data[int(row['seed']),int(row['m']),row['arm']]=row
    cases=[json.loads(line) for fn in json.loads(Path('receipts.json').read_text())['chunks'] for line in Path(fn).read_text().splitlines() if json.loads(line)['type']=='case']
    print('No score during pause. Follow the *string*, replacements allowed, from alarm to release through every restored prediction AND the page after the last draw.')
    print('Continuous visibility and rescue are post-treatment outcomes, not strata for treatment effects. Rescue = any clock loop vs no treated loop.')
    for d in (0,8,32,64,128):
        stats=[]
        for case in cases:
            t=case['t']; prefix=case['source'][:t+1]; seed=case['seed']; tr=data[seed,d,'pause']; on=data[seed,d,'clock']
            a=tr['anchor']; assert a==on['anchor']
            pers=[]
            for x,m in [(tr,d),(on,0)]:
                draws=case['branches'][str(m)][:d+128]
                v=track(prefix+draws,a,t); assert len(v)==d+129 and v[d]==int(x['visible'])
                assert first_alarm(draws[d:])==int(x['first'])
                pers.append(all(v))
            stats.append(dict(seed=seed,cont=pers[0],both=all(pers),rescue=int(on['any']) and not int(tr['any']),
                         clear=not int(tr['any']),old=int(on['old']),linked=int(tr['linked']),peak=int(tr['maxecho']),vis=int(tr['visible']),
                         tloop=int(tr['any']),cloop=int(on['any']),told=int(tr['old']),cold=int(on['old']),
                         tnew=int(tr['replacement']),cnew=int(on['replacement']),dist=int(tr['dist'])))
        n=len(stats); c=[r for r in stats if r['cont']]; rescued=[r for r in stats if r['rescue']]; cc=[r for r in c if r['rescue']]
        strong=[r for r in cc if r['both'] and r['old'] and not r['linked']]
        print('m',d,'continuous',f'{len(c)}/{n}','continuous clear',sum(r['clear'] for r in c),'continuous rescues',f'{len(cc)}/{len(rescued)}' if rescued else 'none eligible',
              'both continuous clock old -> treated clear even linked',len(strong))
        if strong:
            r=min(strong,key=lambda v:v['peak']); print(' lowest post peak within that last subset: seed',r['seed'],'max echoes',r['peak'],'of 64')
        print('    any loops by actual visibility (absent, present):',*[f"{sum(r['tloop'] for r in stats if r['vis']==v)}/{sum(r['vis']==v for r in stats)}" if any(r['vis']==v for r in stats) else 'empty' for v in [0,1]])
        for lo,hi in [(0,15),(16,31),(32,47),(48,64)]:
            ss=[r for r in stats if lo<=r['dist']<=hi]
            print(f'    trigger distance {lo}..{hi} any stock -> pause',*(f'{sum(r[k] for r in ss)}/{len(ss)}' for k in ['cloop','tloop']))
        print('    stock -> pause absolute reductions, percentage points:',*(f'{k} {100*sum(r["c"+k]-r["t"+k] for r in stats)/n:.2f}' for k in ['old','new','loop']))
        if d==128:
            assert sum(r['told'] for r in stats)==0
            p=1-.05**(1/n)
            print(f'    exact 95% one-sided upper limit on zero old relapses under iid case sampling: {p:.5f} ({p:.2%})')
    print('End supplemental independent first-window and release-page checks PASS')

if __name__=='__main__':
    f=Path('output.txt'); raw=f.read_text().split(TAG)[0]
    assert sha(raw.encode())=='95fa5d8c0a8778babb9071ee49e4d40ab980ee663ff31cb696a6c107ccf23093'
    assert sha(Path('outcomes.tsv').read_bytes())=='fcb98e600486245ca58005a8f1d212c3c7b82d43f10986492601ac9afc5ab6ad'
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf): append()
    dest=raw+TAG+buf.getvalue(); f.write_text(dest)
    print(buf.getvalue(),sha(dest.encode()))
