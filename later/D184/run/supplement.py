"""dpy supplement.py after analyze.py. Post-results diagnostics only, no new samples.
Record percentages here so every brief number is checkable.
"""
import sys
sys.dont_write_bytecode=True
import json,math,re,csv,hashlib,itertools,io
from pathlib import Path
from collections import Counter,defaultdict
from statistics import fmean
O=Path('output.txt'); out=io.StringIO(); mono='月兒'
WF=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def show(*items): print(*items,file=out)
def pct(x): return f'{x*100:.2f}%'

def verify():
    # Parse closed strings by regex lookahead within each stanza, separate from generate.lines.
    refs={}; results=defaultdict(set); tuples=defaultdict(Counter)
    with open('free.tsv') as f:
        for row in csv.DictReader(f,delimiter='\t'):
            if row['xy']==mono:
                refs[int(row['seed']),row['arm']]=[int(row[k]) for k in ('trip','other','contains','moonreturn','refrain','otherreturn','anyreturn','other_n','contains_n','moon_n','otherret_n')]
    patt=re.compile(r'([^。，？！ \n~]+)(?=[。，？！ \n~])')
    extra={s:(t,r) for x,s,t,r,z in map(json.loads,Path('extra.jsonl').read_text().splitlines()) if x==mono}
    nn=0
    with open('eval.jsonl') as f:
        for s,stock,pair in map(json.loads,f):
            for a,text in zip('SGTR',(stock,pair,*extra.get(s,(pair,pair)))):
                st=[patt.findall(y) for y in re.findall(r'[^~]*~|[^~]+$',text)]
                n=sum(y.count(mono)>=3 for y in st)
                tail=[x for y in st for x in y]
                begins=[x for x in tail if x.startswith('月') and x!=mono]
                inside=[x for x in tail if '月' in x and x!=mono]
                mult=Counter(x for y in st for x in set(y)); echoes={x for x in mult if mult[x]>1}
                other=echoes&set(begins)
                checks=[n>0,bool(begins),bool(inside),mono in echoes,any(len(x)>=3 for x in echoes),bool(other),bool(echoes),len(begins),len(inside),tail.count(mono),len(other)]
                assert refs[s,a]==checks
                if n:results[a].add(s)
                tuples[a]['triple stanzas']+=n
                nn+=1
    assert nn==len(refs)
    show('Free text check PASS',nn,'moon arm records, same totals for all registered trip/return/other line counters')
    for a in 'SGTR':show(a,'tripled poems',len(results[a]),'triple stanzas',tuples[a]['triple stanzas'])
    for a,b in ['SG','GT','GR','RT']:
        base=len(results[a]); before=results[a]; after=results[b]
        show(a,'to',b,'exact paired tripled poems retained',f'{len(before&after)}/{base}',pct(len(before&after)/base),'ratio of incidences',pct(len(after)/base),'relative loss',pct(1-len(after)/base),'net loss',base-len(after))
    show('specificity as pct of G',pct((len(results['R'])-len(results['T']))/len(results['G'])))

def readpages():
    by=defaultdict(list)
    with open('pages.tsv') as f:
        for row in csv.DictReader(f,delimiter='\t'):
            vals={k:float(v) for k,v in row.items() if k not in ('label','xy','boundary')}; by[row['xy'],row['label']].append(vals)
    for lab in 'GS':
        data=by[mono,lab]; mean=lambda k:fmean(r[k] for r in data)
        show('Readable probabilities on',lab,'opportunities',len(data))
        for a in 'SGV':
            p,q,r=(mean(a+k) for k in ['a','ab','abc'])
            show(a,'chain X / Y / end / line',*(pct(x) for x in (p,q/p,r/q,r)),'plain steps',*(pct(mean(a+k)) for k in 'abc'))
        for key in ['Data','Vata','Rentry','Vatb','Satb','Datc','Vatc']:
            show(key,'whole line',pct(mean(key)),'relative loss from G',pct(1-mean(key)/mean('Gabc')))
        show('X-only cut start',pct(mean('Da')),'R opening',pct(mean('Ra')),'cut sign copies close',pct(mean('Dc')))
        show('raw copy part of X',pct(mean('copyX')/(mean('copyX')+mean('vocabX'))),'earlier X starts fraction',pct(mean('openingX')/mean('copyX')),'earlier pair fraction',pct(mean('pairX')/mean('copyX')),'same-page R overlap',pct(mean('overlap')/mean('copyX')))
    for xy in [mono,'月影','我也','一年']:
        data=by[xy,'G']; mean=lambda k:fmean(r[k] for r in data)
        show('Nearest panel G',xy,'P(X)',pct(mean('Ga')),'P(Y|X)',pct(mean('Gab')/mean('Ga')),'end',pct(mean('Gabc')/mean('Gab')),'entry T loss',pct(1-mean('Data')/mean('Gabc')))
    return by

def mix(by):
    cal,ev=[json.loads(Path(file).read_text()) for file in ['calibration.json','evaluation.json']]
    pool={xy:[r for r in rr if r['first']] for (xy,label),rr in by.items() if label=='G'}
    candidates=sorted(xy for xy,rr in pool.items() if len(rr)>=40 and xy!=mono)
    coords={}
    for xy in candidates+[mono]:
        f,_,b=cal[xy]; fe,_,be=ev[xy]
        coords[xy]=[f,b,fe,be,fmean(r['Gabc'] for r in pool[xy]),fmean(r['Data'] for r in pool[xy])]
    want=coords[mono]; f,b=want[:2]
    def dist(x):return math.log2(x[0]/f)**2+((x[1]-b)/.15)**2
    def weights(tri):
        # Oriented areas against origin after subtracting target F, B.
        (x,y),(u,v),(q,r)=[(coords[xy][0]-f,coords[xy][1]-b) for xy in tri]
        w=[u*r-v*q,q*y-r*x,x*v-y*u]; d=sum(w)
        if abs(d)<1e-12:return None
        w=[x/d for x in w]
        if min(w)<0:return None
        return w
    totals=[]
    for tri in itertools.combinations(candidates,3):
        w=weights(tri)
        if w is None:continue
        c=[sum(coords[k][j]*wt for k,wt in zip(tri,w)) for j in range(6)]
        assert abs(c[0]-f)<1e-7 and abs(c[1]-b)<1e-10
        loss=1-c[5]/c[4]; d=sum(dist(coords[k])*wt for k,wt in zip(tri,w))
        totals.append((d,tri,w,c,loss))
    show('Post hoc, first G opportunity only; calibration F and B weighted means matched exactly; eligible',len(candidates),'feasible triples',len(totals))
    if not totals:return
    d,tri,w,c,loss=min(totals)
    show('Minimum weighted distance',f'{d:.6f}',*(f'{k}={wt:.6f}' for k,wt in zip(tri,w)))
    for label,z in [('moon',want),('mixture',c)]:
        show(label,*(f'{k}={v:.6f}' for k,v in zip(['cal_F','cal_B','eval_F','eval_B','G','T'],z)),'entry loss',pct(1-z[5]/z[4]))
    show('All feasible three-line mixtures range, relative entry loss',pct(min(x[-1] for x in totals)),pct(max(x[-1] for x in totals)))
    with open('pooled.tsv','w') as f:
        wri=csv.writer(f,delimiter='\t',lineterminator='\n'); wri.writerow('distance2 x y z wx wy wz cal_F cal_B eval_F eval_B G T loss'.split())
        for d,tri,w,c,loss in sorted(totals):wri.writerow([d,*tri,*w,*c,loss])
    show('pooled.tsv SHA256',sha('pooled.tsv'))

if __name__=='__main__':
    pre=O.read_text().split('\nSUPPLEMENT D184')[0]
    assert 'END PASS integrity' in pre
    for path in ['pages.tsv','free.tsv','eval.jsonl','extra.jsonl','calibration.json','evaluation.json','analyze.py','generate.py',WF]:assert sha(path) in pre
    show('\nSUPPLEMENT D184 | post-results checks not decision rules. Main output SHA256',hashlib.sha256(pre.encode()).hexdigest())
    show('supplement.py SHA256',sha('supplement.py'),'expanded EXPLORATORY.md SHA256',sha('EXPLORATORY.md'))
    verify(); by=readpages(); mix(by)
    show('weights unchanged',sha(WF),'supplement PASS')
    if pre==O.read_text():
        with O.open('a') as f:f.write(out.getvalue())
    else: assert pre+out.getvalue()==O.read_text()
    print(out.getvalue())
