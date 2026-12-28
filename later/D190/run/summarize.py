"""Post-result display for D190. Run with campaign dpy after analyze.py."""
import sys
sys.dont_write_bytecode=True
import json,gzip,hashlib,io,contextlib,csv,math,itertools
from pathlib import Path
from collections import defaultdict, Counter
import xml.etree.ElementTree as ET
import warnings
warnings.filterwarnings('ignore',message='Failed to initialize NumPy')
import torch as t
t.set_num_threads(1);t.set_default_dtype(t.float64)
base=Path('output.txt');txt=base.read_text();assert 'D190 COMPLETE' in txt and '== Display check' not in txt
assert hashlib.sha256(Path('analyze.py').read_bytes()).hexdigest() in txt
assert hashlib.sha256(Path('PREREG.md').read_bytes()).hexdigest() in txt
file=Path('scores.jsonl.gz');keys=Path('natural.json.gz')
panels=Counter();seen=set();scores=defaultdict(dict);nat=defaultdict(set);orig={}
grid=(3,6,8,10,11,12,13,14,16); pq=[''.join(c) for c in itertools.product('。？！',repeat=2)]
mods='live cut ctrl K U KU Ucut mass Kall'.split(); maxerr=0
with gzip.open(file,'rt') as f:
    for line in f:
        panel,s,j,e,k,origpq,x,c,vec=json.loads(line); ix=(panel,s,j,e,c)
        assert e-j-1==k and ix not in seen and len(vec)==len(mods)
        seen.add(ix);panels[panel]+=1
        if panel=='grid':
            assert k in grid and c in pq and s not in scores[k,c]
            scores[k,c][s]=[u[:3] for u in vec]
        else:
            nat[panel].add((s,j,e));orig[s,j,e]=[origpq,x]
            if panel=='obs': assert c==origpq
        for u in vec:
            g,rn,rt,at,an,ltt,lnt,ltn,lnn,ptt,pnt,ptn,pnn=u
            maxerr=max(maxerr,abs(g-rn+rt),abs(rt-ltn+ltt),abs(rn-lnn+lnt))
            assert 0<=at<=1 and 0<=an<=1 and all(0<p<1 for p in (ptt,pnt,ptn,pnn))
        assert vec[1][3:5]==[0,0] and vec[6][3:5]==[0,0] and vec[3][3:5]==vec[8][3:5]
assert maxerr<3e-10 and str(sum(panels.values())) in txt
with gzip.open(keys,'rt') as f:idx=json.load(f)
for b in ('short','long'):
    assert set(map(tuple,idx['full'][b]))==nat['nat'+b] and panels['nat'+b]==192*len(pq)
expected={tuple(s) for cell in idx['observed'].values() for s in cell}; npairs=0
for name,pairs in idx['matched'].items():
    assert len({s[0] for pair in pairs for s in pair})==2*len(pairs)
    for p,q in pairs:
        p=tuple(p);q=tuple(q);expected.update([p,q]);npairs+=1
        assert p[1:]==q[1:] and orig[p][0]==name[-2:] and orig[q][0]=='。。' and orig[p][1]==orig[q][1]
assert nat['obs']==expected
n=384; ids=sorted(scores[grid[0],pq[0]]);assert len(ids)==n
assert all(sorted(scores[k,c])==ids for k in grid for c in pq)
assert panels['grid']==n*len(pq)*len(grid)
arr=t.tensor([[[scores[k,c][s] for k in grid] for c in pq] for s in ids])  # n,c,k,edit,g/rn/rt
gen=t.Generator().manual_seed(n+190027);draw=t.randint(n,(2000,n),generator=gen)
w=t.zeros(draw.shape).scatter_add_(1,draw,t.ones(draw.shape))/n
G=arr[...,0];mu=arr.mean(0); res=(w@G.reshape(n,-1)).reshape(2000,*G.shape[1:]); lo,hi=t.quantile(res,t.tensor([.025,.975]),dim=0)
fmt=lambda v:f'{float(v):+.5f}';lines=io.StringIO()
with contextlib.redirect_stdout(lines):
    print('\n== Display check 2026-12-27 post-result, no new votes ==')
    print('Archive rows',sum(panels.values()),dict(panels),'site pairs matched across observed groups',npairs,'max rounded identity error %.3e'%maxerr)
    print('Controlled:',n,'sources, 24 Han in ribbon, 8..40 prior tokens,',len(grid),'gaps,',len(pq),'pairs of marks,',2*len(pq),'prefixes per gap and source; rescue bar 50%.')
    for c,target in [('？。','。。'),('。？','。。'),('？？','。。'),('？？','。？'),('！。','。。'),('！！','。。')]:
        d=(G[:,pq.index(c)]-G[:,pq.index(target),:,0:1]).abs().mean((0,1));print('error closed',c,'to',target,end='')
        for m in ['K','Kall','U','KU','mass']:
            fr=1-float(d[mods.index(m)]/d[0]);assert m+'='+fmt(fr) in next(z for z in txt.splitlines() if z.startswith('CLOSURE grid '+c+' to '+target+' '))
            print(f' {m}={100*fr:.2f}%',end='')
        print()
    ok=0
    with open('gaps.tsv','w',encoding='utf8') as f:
        wr=csv.writer(f,delimiter='\t',lineterminator='\n');wr.writerow(['P','Q','edit','k','G','G_lo','G_hi','R_newline','R_stanza'])
        for i,c in enumerate(pq):
            for m,mode in enumerate(mods):
                seq=' '.join(fmt(a) for a in mu[i,:,m,0]);assert 'curve '+c+' '+mode+' '+seq in txt;ok+=1
                for h,k in enumerate(grid):
                    g,rn,rt=mu[i,h,m];bounds=(lo[i,h,m],hi[i,h,m]); wr.writerow([*c,mode,k,*map(fmt,[g,*bounds,rn,rt])])
                    if mode=='live' and c in ['。。','？。','。？','？？'] and k in [6,8,10,11,12]:
                        print(c,'k',k,fmt(g),'['+fmt(bounds[0])+', '+fmt(bounds[1])+']')
    print('All plotted mean arrays match output, checked grid curves',ok,'PASS')
    print('All saved natural selections and exact matched pairs checked PASS')
    print('Script sha256',hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
# Original static chart. All means and intervals are from the archived, ten-decimal vectors above.
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="730" viewBox="0 0 1200 730" role="img" aria-labelledby="title desc">',
    '<title id="title">D190 | A question and the stanza clock</title>',
    '<desc id="desc">G is negative at short distances and positive later. The current question changes G more than the earlier question. In a two-question pair, transplanting the full-stop query brings the curve closer than transplanting the predecessor key alone.</desc>',
    '<rect width="1200" height="730" fill="#fbfaf6"/>',
    '<g font-family="DejaVu Sans, sans-serif" fill="#172f3b">']
def text(x,y,s,size=15,weight=400,align='start'):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{align}">{s}</text>')
def line(x,y,u,v,col,wd=1,more=''):
    svg.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{col}" stroke-width="{wd}" {more}/>')
text(46,45,'D190    /    Which mark changes the reach of a stanza break?',27,700)
text(46,79,'Positive G: a tilt toward repeating the earlier format. Negative G: a tilt away. Vocabulary only; copying off.',17)
colors=['#223947','#c25020','#14776d','#794ea0','#a6385a']
left=[('。。','live','stop / stop'),('？。','live','question / stop'),('。？','live','stop / question'),('？？','live','question / question')]
right=[('。。','live','stop / stop target'),('？？','K','key half'),('？？','U','query'),('？？','live','no patch'),('？？','KU','key half + query')]
for panel,items in enumerate((left,right)):
    x0=92+panel*584
    text(x0-45,132,['Earlier mark / current mark','Two questions: full-stop patches'][panel],21,700)
    X=lambda k:x0+(k-3)*464/13
    Y=lambda z:221+(.18-float(z))*540
    for h in range(-4,2):
        y=Y(h/10);line(x0,y,x0+464,y,'#83979b' if not h else '#d6dfdf',1.6 if not h else 1)
        text(x0-11,y+5,f'{h/10:.1f}',14,400,'end')
    for k in grid:text(X(k),590,str(k),14,400,'middle')
    text(x0+232,619,'Han characters between the break and the current mark',14,400,'middle')
    text(x0-36,222,'G',14,700)
    for a,(c,mode,name) in enumerate(items):
        i=pq.index(c);m=mods.index(mode);col=colors[a]; mx=x0-37+(a%3)*178; my=166+(a//3)*25
        dash='stroke-dasharray="6 3"' if a==0 else ''
        line(mx,my-4,mx+24,my-4,col,3,dash);text(mx+30,my,name,13)
        pts=' '.join(f'{X(k):.2f},{Y(mu[i,b,m,0]):.2f}' for b,k in enumerate(grid))
        svg.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.5" {dash}/>')
        for b,k in enumerate(grid):
            x=X(k);y=Y(mu[i,b,m,0]);line(x,Y(lo[i,b,m]),x,Y(hi[i,b,m]),col,1.5)
            svg.append(f'<circle cx="{x}" cy="{y}" r="3.3" fill="{col}"/>')
text(46,665,'G = change in log(newline / stanza mark) when the earlier break changes from a stanza mark to a newline.',15)
text(46,691,'384 matched histories. Bars: pointwise 95% source bootstrap. Lines join tested means; no threshold fitted.',15)
svg.extend(['</g>','</svg>']);chart='\n'.join(svg); root=ET.fromstring(chart)
assert len(root.findall('.//{*}circle'))==len(grid)*(len(left)+len(right))
Path('clock.svg').write_text(chart)
assert txt==base.read_text()
with base.open('a') as f:f.write(lines.getvalue())
print(lines.getvalue())
