"""Table consistency, compact SVG, and optional number check. No model or third-party dependencies."""
import csv
from collections import defaultdict
import hashlib
from html import escape
import json
import math
from pathlib import Path
import re
import statistics as st
import sys
import xml.etree.ElementTree as ET

assert Path.cwd()==Path(__file__).resolve().parent
log=Path('output.txt').read_text()
assert 'GATES ALL PASS' in log
assert 'Traceback' not in log

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for f in ['PREREG.md','analyze.py','spectra.tsv','norms.tsv','cuts.tsv','poem_costs.tsv','atlas.tsv','poem.txt']:
    assert sha(f) in log,f
print('Registered protocol, script and all logged artifact digests match.')

def read(name):
    with open(name+'.tsv',encoding='utf-8') as f: return list(csv.DictReader(f,delimiter='\t'))

def close(a,b,tol=1e-8):
    assert math.isclose(float(a),float(b),abs_tol=tol,rel_tol=tol),(a,b)

def g(row,key): return float(row[key])

def cv(xs): return st.pstdev(xs)/st.mean(xs)

atlas=read('atlas'); assert len(atlas)==26
spectra=defaultdict(list); norms=defaultdict(list); cuts=defaultdict(dict)
for item in read('spectra'): spectra[item['matrix']].append(item)
for item in read('norms'): norms[(item['matrix'],item['axis'])].append(item)
for item,pc in zip(read('cuts'),read('poem_costs'),strict=True):
    k=item['matrix']; cut=item['cut']
    assert pc.pop('matrix')==k and pc.pop('cut')==cut and cut not in cuts[k]
    ar=list(map(float,pc.values())); assert len(ar)==96
    for sub,key in [(ar,'mean'),(ar[:48],'first'),(ar[48:],'last')]: close(st.mean(sub),item[key],1e-12)
    assert g(item,'lo95')<=g(item,'mean')<=g(item,'hi95')
    cuts[k][cut]=g(item,'mean')
assert len(cuts['ALL'])==7
counts=[0,0,0,0]
for d in atlas:
    k=d['matrix']; s=spectra[k]; c=cuts[k]
    assert len(s)==len(norms[(k,'row')])==128 and len(c)==26
    assert len(norms[(k,'col')])==(384 if k.endswith('.word') else 128)
    assert [int(x['rank1']) for x in s]==list(range(1,129))
    for key in ['sigma','G_median','S_median','P_median']:
        v=[g(a,key) for a in s]; assert min(v)>0 and v==sorted(v,reverse=True)
    for kind in 'GPS':
        for item in s: assert g(item,kind+'_q025')<=g(item,kind+'_median')<=g(item,kind+'_q975')
    E=sum(g(item,'sigma')**2 for item in s)
    for axis in ('row','col'):
        close(sum(g(item,'L2')**2 for item in norms[k,axis]),E)
        close(sum(g(item,'fraction_sq') for item in norms[k,axis]),1)
    close(sum(g(item,'local_share') for item in s),1)
    weights=[g(item,'sigma')**2/E for item in s]
    for item,w in zip(s,weights): close(g(item,'weight_share'),w)
    close(1/sum(w*w for w in weights),d['pr']); close(1/weights[0],d['stable'])
    close(100*sum(weights[-32:]),d['tail_pct']); close(100*sum(g(item,'local_share') for item in s[-32:]),d['local_pct'])
    for key,threshold in [('k90',.90),('k99',.99)]:
        ix=int(d[key]); assert sum(weights[:ix-1])<threshold<=sum(weights[:ix])
    part=log.split('M '+k+' shape=',1)[1].split('\n\n',1)[0]
    pS,pP=map(float,re.search(r'REG .*?pS=(\S+) .*?pP=(\S+)',part).groups())
    prnull=float(re.search(r'S PR=\[[^,]+,([^,]+),',part).group(1))
    cvnull=float(re.search(r'P rowCV=.*?max_scaledCV=\[[^,]+,([^,]+),',part).group(1))
    m=max(cv([g(a,'L2') for a in norms[k,axis]])*math.sqrt(len(norms[k,other])) for axis,other in [('row','col'),('col','row')])
    close(g(d,'pr')/prnull,d['r1'],1e-6); close(m/cvnull,d['r2'],1e-6)
    r=st.median(c[f'random{i}'] for i in range(8)); z=st.median(c[f'equal_spectrum{i}'] for i in range(8))
    for exp,field in [(r,'rand'),(z,'eq'),(c['first32'],'head'),(c['last32'],'tail'),(c['last32']/r,'ratio'),(c['last32']/z,'eqratio')]: close(exp,d[field],1e-12)
    passed=[pS<=.05/26 and g(d,'r1')<=.80,pP<=.05/26 and g(d,'r2')>=1.30,c['last32']<=min(.001,r/4) and r>.001]
    for i,ok in enumerate(passed):
        assert d['h'+str(i+1)]==str(ok)
        counts[i]+=int(ok)
paths=re.findall(r'^PATH (\S+) F2=\S+ .*?gain=(\S+) p=(\S+) .*?H4=([01])$',log,re.M)
assert len(paths)==14
for name,gain,p,ok in paths:
    assert int(ok)==int(float(gain)>=1.25 and float(p)<=.05/14); counts[3]+=int(ok)
assert f'counts={counts}' in log
print('Matrix coverage, spectrum and length energies, local shares, cut means, median controls, H1-H4 counts match:',counts)

# An accessible standalone view. No inferred values written back to the model log.
W,H=1420,1235
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">',
     '<title id="title">D96 · The Daughter — spectral atlas of all trained matrices</title>',
     '<desc id="desc">Each row shows raw participation ratio, ratios against nulls, weight energy, costs of consecutive singular band ablations and of deleting the tail. Darker and warmer cells are higher costs.</desc>']
def box(x,y,w,h,fill,title=None):
    el=f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{fill}"'
    svg.append(el+'/>' if title is None else el+'><title>'+escape(title)+'</title></rect>')
def text(x,y,t,size=15,col='#15364a',bold=False,right=False,mono=False):
    anchor='end' if right else 'start'; font='monospace' if mono else 'sans-serif'; weight='bold' if bold else 'normal'
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="{font}" font-size="{size}" font-weight="{weight}" fill="{col}">{escape(str(t))}</text>')
colours=['#e4f0ef','#b0d9d2','#66b6ae','#23788a','#1d4767','#9b4d36','#c53827']
thresholds=[1e-7,1e-6,1e-5,1e-4,1e-3,1e-2]
def heat(n): return colours[sum(n>=v for v in thresholds)]
box(0,0,W,H,'#fcfaf5'); box(0,0,W,100,'#142e42')
text(35,43,'D96   /   How much does each direction matter?',30,'white',True)
text(36,75,'EIM-1     •     26 trained matrices     /     Rank 1 is the largest singular mode.     /     Hover a cell for the deletion cost.',17,'#cef0e8')
text(32,135,'STORED MATRIX',15,bold=True); text(340,135,'SPECTRUM',15,bold=True,right=True)
text(615,135,'TAIL WEIGHT',15,bold=True,right=True); text(666,135,'CUT ONE BAND OF 16',15,bold=True)
text(1368,135,'CUT LAST 32',15,bold=True,right=True)
for x,t in [(280,'PR'),(375,'PR / S'),(485,'CV / P'),(615,'F² %'),(1182,'Mean KL'),(1368,'Random KL')]: text(x,166,t,15,right=True)
for i in range(8): text(685+44*i,166,str(i*16+1),13,right=True,mono=True)
for r,d in enumerate(atlas):
    y=180+34*r; k=d['matrix']; c=cuts[k]
    if r%2==0: box(22,y,1375,32,'#edf1f0')
    text(34,y+22,k,15,mono=True)
    for x,t,on in [(280,f"{g(d,'pr'):.5f}",False),(375,f"{g(d,'r1'):.6f}",d['h1']=='True'),(485,f"{g(d,'r2'):.6f}",d['h2']=='True'),(615,f"{g(d,'tail_pct'):.5f}",False),(1182,f"{g(d,'tail'):.9f}",d['h3']=='True'),(1368,f"{g(d,'rand'):.9f}",False)]:
        text(x,y+22,t,15,'#00695f' if on else '#203c4c',on,True,True)
    for i in range(8):
        label=f'{16*i+1}:{16*i+16}'; cost=c[label]
        box(650+44*i,y+3,41,26,heat(cost),f'{k} ranks {label}   KL = {cost:.9f} nats/step')
text(34,1098,'KL, nats / step',15,bold=True)
for j,(colour,t) in enumerate(zip(colours,['<1e-7','≥1e-7','≥1e-6','≥1e-5','≥1e-4','≥1e-3','≥1e-2'])):
    box(195+j*139,1080,34,22,colour); text(237+j*139,1097,t,14,mono=True)
text(34,1140,'Bold teal passes the registered matrix test. PR / S compares participation ratio to the median after sign flips; CV / P compares scaled norm dispersion to entry shuffles.',15)
text(34,1170,'Band labels are the first rank removed. The right columns compare the last 32 modes against the median of 8 random sets of 32. F² % is the last 32 modes’ weight share.',15)
text(34,1200,'Raw next-character KL(stock || edit), 96 stock poems on fixed prefixes. Not a generation test. Numeric detail: atlas.tsv, cuts.tsv, spectra.tsv, norms.tsv.',15)
svg.append('</svg>'); chart='\n'.join(svg)
ET.fromstring(chart)
assert chart.count('nats/step</title>')==26*8
Path('atlas.svg').write_text(chart+'\n')
print('atlas.svg XML parsed, all band labels present.')
if '--texts' in sys.argv:
    brief=Path('brief.md').read_text(); line=Path('index_line.txt').read_text()
    assert len(line.splitlines())==1 and 'interim' not in line.lower()
    assert all(x in brief for x in ['tags: [daughter-eim1, brief, runner-astra]','## Verified','## What it means','## Open questions'])
    assert len(json.loads(Path('followups.json').read_text()))<=2
    for label,doc in [('brief',brief),('index',line)]:
        tokens=re.findall(r'\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?',doc)
        absent=sorted(set(t for t in tokens if t not in log))
        print(label,'numeric literals',len(tokens),'missing:',absent)
        assert not absent
print('Receipt consistency PASS')
