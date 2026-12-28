"""D142 post hoc: match on the actual PC comparison pages. Run via campaign dpy.
Keeps the first gates in full and appends the separately named secondary panel.
"""
import sys, hashlib
from pathlib import Path
sys.dont_write_bytecode=True
f=Path('analyze.py'); assert hashlib.sha256(f.read_bytes()).hexdigest()=='51a765f02a1cdc9753d502775f39e22a8256451689a5590539d6eca40e9adb0c'
# Use the identical (pinned, local) simulation definitions, not the experiment driver.
src=f.read_text(); lib=src[:src.index('cal=anchor()')]+src[src.index('def collect('):src.index('reader_text=')]
exec(compile(lib,'analyze.py','exec'))
def load_data(p): return t.load(p,map_location='cpu',weights_only=True)
original=Path('output.txt').read_text().split('\nPOST HOC TV REMATCH')[0]
assert hashlib.sha256(original.encode()).hexdigest()=='81d2cbdb92099ca853fcd877e10b7ccddc8b837cc2bc075054eb00ba36c30c69'
assert sha('controls.tsv')=='aaae7d40b68695c500861b0f72cfd90fd5ca6e2493f762369719c78ac8ea88a0'
main=load_data('main.pt'); stock=main['seq']['B'][:C]; base=law(m.forward(stock[:,:-1]))
arms=['AO','AM','SO','SM','HO','HM']; targets={a:float(main['tv'][a][:C].mean()) for a in arms}
def tune(v,a,x0,z0):
    target=targets[a]; sign=-1 if a[1]=='O' else 1
    x=x0; z=z0; xx=0.; zz=0.
    for j in range(10):
        if abs(z/target-1)<.001: return x,z
        step=(target-z)*(x-xx)/(z-zz); xx,zz=x,z; x+=step
        assert 0<x<5
        n=shift(a[0],v,sign*x); z=float(.5*(law(n.forward(stock[:,:-1]))-base).abs().sum(-1).mean())
    raise ValueError(a,x,z,target)
def summarize(stats):
    def l(a):
        old,new,_=stats[a][:C].sum(0).tolist(); return math.log(old/new)
    d={}
    for r in 'ASH':
        for k,s in [('F',''),('K',':K'),('RB',':B')]: d[r+'.'+k]=l(r+'O'+s)-l(r+'M'+s)
    for lay in 'OM': d['A.R'+lay]=l('AO:'+lay)-l('AM:'+lay)
    q=.5*(d['A.RO']+d['A.RM']); diag=l('AO:O')-l('AM:M')
    d['A.R']=(q*2+d['A.RB'])/3; d['A.E']=d['A.F']-d['A.K']; d['A.Atn']=d['A.F']-d['A.R']; d['A.L']=diag-q; d['A.F-Diag']=d['A.F']-diag
    return d
ref=summarize(main['stats']); other=[]; dev=[]; refreshed=0; allcells=0; verified=0
G=t.Generator().manual_seed(1422703)
with open('rematched.tsv','w') as o:
    print('axis',*[a+'.'+q for a in arms for q in ('absAmp','TV')],*ref,sep='\t',file=o)
    print('PC',*[z for a in arms for z in (.2,targets[a])],*ref.values(),sep='\t',file=o)
    for i in range(19):
        v=t.randn(128,generator=G); v/=v.norm(); d=load_data(f'control{i:02}.pt'); ys=d['seq']; zs=d['stats']
        fits={a:tune(v,a,d['fits'][a][0],d['tv'][a]) for a in arms}
        ns=edits(v,{a:fits[a][0] for a in arms}); changed={a for a in arms if fits[a][0]!=d['fits'][a][0]}; refreshed+=len(changed)
        for a,n in ns.items():
            p=law(n.forward(stock[:,:-1])); tv0=float((p-base).abs().sum(-1).mean()*.5)
            assert abs(tv0-fits[a][1])<1e-10; dev.append(abs(tv0/targets[a]-1)); assert dev[-1]<.001
            if a in changed:
                zs[a+':K']=(p@indicator).sum(1); collect(ys,zs,a,n,count=C); collect(ys,zs,a+':B',n,stock,C); allcells+=2
        for a in ('AO','AM'):
            for lay in 'OM':
                if a in changed or 'A'+lay in changed:
                    collect(ys,zs,a+':'+lay,ns[a],ys['A'+lay],C); allcells+=1
        for key,y0 in ys.items():
            p=law(ns[key[:2]].forward(y0[:2,:-1]))
            if ':' in key:
                don=stock if key[-1]=='B' else ys['A'+key[-1]]; assert t.equal(layout(don),layout(y0))
                mass=conditional(p,y0[:2,1:])
            else: mass=p@indicator
            assert float((mass.sum(1)-zs[key][:2]).abs().max())<1e-9; verified+=1
        q=summarize(zs); other.append(q)
        print(i,*[u for a in arms for u in fits[a]],*q.values(),sep='\t',file=o,flush=True)
        print('matched in-sample',i+1,'/19',round(time.monotonic()-start,2),flush=True)
assert sha(wt)==SHA
lines=['POST HOC TV REMATCH | sensitivity, no change to the registered test','SHA256 rematch.py '+sha('rematch.py')+' rematched.tsv '+sha('rematched.tsv')+' EXTRA.md '+sha('EXTRA.md'),
       f'Same 19 axes and 96 seeds; targets and calibration on those same 96 stock pages. In-sample not held out. Refitted {refreshed}/{len(dev)} pushes, regenerated {allcells} cells. {len(dev)}/{len(dev)} within 0.1% relative mean TV; worst miss {100*max(dev):.4f}%.',
       f'Full causal forward marker sums checked on 2 rows per control cell, {verified} cells. SHA256 unchanged {SHA}']
for k,v in ref.items():
    a=sorted(abs(r[k]) for r in other); beaten=sum(z>=abs(v) for z in a)
    lines.append(f'{k} PC {v:+.4f} rematched abs median {a[9]:.4f} max {a[-1]:.4f} >=PC {beaten}/19')
extra='\n'.join(lines)+'\n'; Path('output.txt').write_text(original+'\n'+extra); print(extra)
