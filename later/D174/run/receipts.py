"""D174 numeric consistency and display only. After analyze.py run dpy receipts.py, no model."""
import csv, json, gzip, hashlib, math, statistics as st
from collections import defaultdict
from pathlib import Path

def h(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
config=Path('~/Projects/daughter-eim1/weights/daughter-eim1/config.json')
vocab=json.loads(config.read_text())['vocab']
out=Path('output.txt').read_text()
assert 'PASS technical gates' in out
for p in ['PREREG.md','analyze.py','pair_means.tsv','intervals.tsv','trials.jsonl.gz','templates.jsonl','blocks.tsv',config,config.with_name('model.safetensors')]:
    assert h(p) in out, p
with open('pair_means.tsv') as f:
    pairs={(r['panel'],int(r['far']),int(r['pair'])):r for r in csv.DictReader(f,delimiter='\t')}
byrole={}; pages={}; ct=0; messages=[]; anchor=None
with gzip.open('trials.jsonl.gz','rt') as f:
    for line in f:
        r=json.loads(line)
        lab,bi,far,tr=r['kind'],r['block'],r['far'],r['trade']
        ii=2*bi+tr
        pair=pairs[lab,far,ii]
        other=pairs[lab,far,ii^1]
        A,B=int(pair['cue1']),int(pair['cue2'])
        C,D=int(other['cue1']),int(other['cue2'])
        data=defaultdict(list)
        for i,(x,cols) in enumerate(zip(r['prefix_plus_ABCD'],r['cols'],strict=True)):
            p,q,u,v=cols
            assert x[p]==x[q] and len({x[p],x[u],x[v]})==3 and abs(p-q)>=6
            assert set(x[-4:-2])=={A,B} and set(x[-2:])=={C,D}
            assert [x[j-1] for j in cols]==x[-4:] and all(x.count(z)==2 for z in x[-4:])
            bare=x[:-4]
            for j in cols: bare[j-1]=-1
            assert pages.setdefault((lab,bi,i),(cols,bare))==(cols,bare)
            for sham in (0,1):
                d={tag:[row[sham*2:sham*2+2] for row in z[i]] for tag,z in r['d'].items()}
                def T(tag):
                    (a,b),(c,e)=d[tag]
                    return (a-b-c+e)*.25
                def wins(tag,anti=False):
                    (a,b),(c,e)=d[tag]
                    return ((a<0<b)+(c>0>e))/2 if anti else ((a>0>b)+(c<0<e))/2
                k=(T('off')-T('opposite'))/2
                for name,val in {'stockT':T('stock'),'stockWin':wins('stock'),'K':k,'T':T('off'),'win':wins('off'),
                              'fixedWin':(wins('off')+wins('opposite',True))/2,
                              'phiW':(T('off')-T('W')+T('D')-T('V'))/4,
                              'phiD':(T('off')-T('D')+T('W')-T('V'))/4,
                              'transferV':(T('off')-T('V'))/2}.items():
                    data[sham,name].append(val)
                if anchor is None:
                    anchor=(vocab[x[p]],p,q,vocab[A],vocab[B],d['off'],k)
            ct+=1
        byrole[lab,far,ii]=data
assert byrole.keys()==pairs.keys()
errs=[]
for (lab,far,ii),row in pairs.items():
    for (sham,key),vals in byrole[lab,far,ii].items():
        if sham: continue
        true=st.fmean(vals); control=st.fmean(byrole[lab,far,ii^1][1,key])
        for tag,z in [('',true),('.sham',control),('.gap',true-control),('.pageSham',st.fmean(byrole[lab,far,ii][1,key]))]:
            errs.append(abs(float(row[key+tag])-z))
assert max(errs)<1e-12
messages.append(f'Post-run display and scalar checks (receipts.py), no new model results. Pair-role rows {len(pairs)}, pair-pages {ct}, forced endings {ct*8}, values checked {len(errs)}, max mean error {max(errs):.4g}.')
y,p,q,a,b,dd,k=anchor
messages.append(f'Illustration, first panel first pair first template: {a}{y} and {b}{y} at y slots {p} and {q}; gap = earlier minus later for this page. After swap {b}{y} and {a}{y}. K {k:.6f}.')
for j,(da,db) in enumerate(dd): messages.append(f'Illustration h{j}: off d({a}) {da:+.6f} d({b}) {db:+.6f}.')
first=pairs['main',0,0]
messages.append('First nearest pair '+first['chars']+' cosine %.6f; mean K %.6f; strict %.3f%% vs %.3f%% sham (display only).'%(float(first['cos']),float(first['K']),100*float(first['win']),100*float(first['win.sham'])))
messages.append('Checks passed; receipts.py sha256 '+h('receipts.py'))
if 'Post-run display and scalar checks' not in out:
    with open('output.txt','a') as f: print(*messages,sep='\n',file=f)
else:
    assert all(m in out for m in messages)
print(*messages,sep='\n')
