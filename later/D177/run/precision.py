"""D177 numerical appendix: dpy precision.py once after stats.py. See PRECISION.md."""
import sys
sys.dont_write_bytecode=True
import io,re,contextlib,math
from pathlib import Path
from sample import t,sha,PINS,W
from stats import load_table
out=Path('output.txt'); text=out.read_text()
assert 'D177 END PASS' in text and 'PRECISION APPENDIX' not in text and sha('pairs.tsv.gz') in text
assert all(sha(k)==PINS[k] for k in (W,Path('PREREG.md')))
b=io.StringIO()
with contextlib.redirect_stdout(b):
    print('\nPRECISION APPENDIX — 2026-12-27 EST. Primary text before appendix sha256',sha(out))
    print('PRECISION.md sha256',sha('PRECISION.md'),'precision.py sha256',sha('precision.py'))
    print('Registered estimates as percentages (from primary text; not new analyses):')
    for line in text.splitlines():
        if any(k in line for k in [' share P/D:', 'prev minus cue share:', '/G:']):
            tag,nums=line.split(': '); vals=[float(v) for v in re.findall(r'-?\d+\.\d+',nums)]; assert len(vals)==3
            print(f'{tag} (%): {vals[0]:.2%} [{vals[1]:.2%}, {vals[2]:.2%}]')
        elif ' mean peaks 0 1 and TV 0 1 ' in line or ' mean peak E P ' in line:
            print(line.split(' mean')[0],'mean peaks',*[f'{float(x):.2%}' for x in re.findall(r'0\.\d{7}',line)[:2]])
    print('POST HOC precision check of E/P dominance only. No change to registered votes.')
    h,a=load_table('pairs.tsv.gz'); cols=['M001','X001','M110','X110']
    z=a[:,[h.index(k) for k in cols]]; n=len(z); print('columns',cols,'n',n)
    sign=t.tensor([1.,-1.,-1.,1.]); center=z.mean(0); point=float(center.log() @ sign)
    assert f'E/P B-S = exchanged log gap: {point:.7f}' in text
    se=float(((z/center) @ sign).std())/math.sqrt(n)
    print(f'paired influence SE {se:.9f} approximate 95% normal [{point-1.96*se:.9f}, {point+1.96*se:.9f}]')
    g=t.Generator().manual_seed(17706); samples=[]
    for j in range(400):
        r=t.randint(n,(100,n),generator=g); wt=t.zeros(100,n).scatter_add_(1,r,t.ones(100,n))
        samples.append((wt @ z).log() @ sign)
    draws=t.cat(samples); assert len(draws)==40000 and t.isfinite(draws).all()
    l,u=t.quantile(draws,t.tensor([.025,.975])).tolist()
    print(f'E/P B-S seed 17706 whole-pair 40000 resamples: {point:.9f} [{l:.9f}, {u:.9f}]')
    print('Weights sha256',sha(W),'PREREG.md sha256',sha('PREREG.md'))
    print('No registered deviations. Only post hoc diagnostic: precision of the E/P comparison. End D177.')
with out.open('a') as f: f.write(b.getvalue())
print(b.getvalue())
