"""Presentation from raw paired tables. Only the explicitly labeled comparisons are additions."""
import sys
sys.dont_write_bytecode=True
import csv
from statistics121 import *


def show(k,y,scale=1,dec=4,unit='',signed=True):
    a,se,l,h=CI(y,scale)
    spec=('+' if signed else '')+f'.{dec}f'
    print(k,format(a,spec)+unit,'['+format(l,spec)+', '+format(h,spec)+']')

def pct(k,y,d):
    r=y.mean()/d.mean()
    show(k,r+(y-r*d)/d.mean(),100,2,'%',False)

def digest():
    print('Display units (unrounded numbers above), and labelled post hoc contrasts. See NOTES.md.')
    print('digest.py',sha('digest.py'),'NOTES.md',sha('NOTES.md'))
    print('D121 table: 98.75% paired intervals; percentages of qualifying sites or of page term as labelled.')
    with open('local.tsv') as f: allrows=list(csv.DictReader(f,delimiter='\t'))
    for a in range(2):
        d=[r for r in allrows if int(r['mode'])==a]
        y=lambda k:t.tensor([float(r[k]) for r in d]); print('case' if not a else 'matched control',len(d))
        for name in ['p_stock','p_cut','any_f00','any_f10','any_f11']:
            show(name,y(name),100,2,'%',False)
        for name in ['delta_p','any_closure_delta','any_full']: show(name,y(name),100,2,' pp')
        for name in ['count_force~','count_force_g0','count_f00','count_f10','count_f11']:
            show(name,y(name),1,4,'',False)
        for name in ['count_g0_minus_~','count_closure_delta','count_closure_g1','count_nonclosure','count_full','short_closure_delta']:
            show(name,y(name)); show(name+' per 100',y(name),100,2)
    with open('rolls.tsv') as f: rows=list(csv.DictReader(f,delimiter='\t'))
    assert len(rows)==N*NA
    col=lambda k:t.tensor([float(r[k]) for r in rows]).reshape(N,NA)
    x=col('pageScore'); y=col('count'); sites=col('periods_after_pair'); cls=col('closes_after_pair')
    print('B policy | pairs | fraction with pair | P(~|愛你。) | fixed-reader score')
    for i,label in enumerate(ARM):
        print(label,'%.4f %.2f%% %.2f%% %.4f'%(y[:,i].mean(),100*(y[:,i]>0).double().mean(),100*cls[:,i].sum()/sites[:,i].sum(),x[:,i].mean()))
    d=x[:,7]-x[:,0]; S=(x[:,3]-x[:,0]+x[:,7]-x[:,4])/2; C=(x[:,1]-x[:,0]+x[:,3]-x[:,2]+x[:,5]-x[:,4]+x[:,7]-x[:,6])/4
    P=(x[:,8]-x[:,0]+x[:,7]-x[:,9])/2
    show('observed all - none',y[:,7]-y[:,0]); show('observed S alone',y[:,3]-y[:,0]); show('observed E alone',y[:,4]-y[:,0]); show('observed additional repeats',(y[:,7]-1).clamp_min(0)-(y[:,0]-1).clamp_min(0))
    expected=col('u1v1')[:,7]-col('u0v0')[:,0]
    show('expected all - none',expected); show('page',d); pct('page / expected',d,expected)
    for label,z in [('S',S),('E',d-S),('C',C),('R',S-C),('Pre',P),('Post',d-P)]:
        show('page '+label,z); pct(label+' / page',z,d)
    show('C less quarter',C-.25*d); show('Pre less half',P-.50*d)
    # First divergence is about text under this choice of random coupling only.
    n=0; before=0
    with gzip.open('rollouts.jsonl.gz','rt') as f:
        for line in f:
            a=json.loads(line)[1:]; s,b=a[0],a[7]
            where=min((v.index('愛你') for v in (s,b) if '愛你' in v),default=None)
            if where is not None: n+=1; before+=s[:where]!=b[:where]
    print('strictly earlier mismatch when either had 愛你',f'{before}/{n}',f'{100*before/n:.2f}%')
    print('POST HOC descriptive: later steps other than S, no new decision, intervals not simultaneous')
    for k,v in [('Post minus S (S also cut, Pre intact)',x[:,9]-x[:,3]),('E minus Pre (S intact, Pre also cut)',x[:,4]-x[:,8])]:
        row(k,v); show(k,v)
