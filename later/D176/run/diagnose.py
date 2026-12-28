"""D176 post-result diagnostic; only consumes the fixed panels. Run with dpy after analyze.py."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import io,csv,itertools
import analyze as a
from prepare import sha,stamp
import torch as t

t.set_num_threads(1);t.set_num_interop_threads(1);t.set_default_dtype(t.float64);a.t=t

def records(p):
    with open(p,encoding='utf8',newline='') as f:return list(csv.DictReader(f,delimiter='\t'))

def main():
    original=Path('output.txt').read_text(encoding='utf8')
    assert original.endswith('ALL CHECKS PASS\n') and 'EXPLORATORY DIAGNOSTIC' not in original
    for path in ('sites.tsv','matched.tsv','analyze.py','PREREG.md'):
        assert sha(path) in original
    log('=== EXPLORATORY DIAGNOSTIC D176 (after results, no change to verdict)',stamp())
    log('registered block sha256',sha('output.txt'))
    for path in ('ADDENDUM.md','diagnose.py'):log(path,sha(path))
    rows=records('sites.tsv');matches=records('matched.tsv')
    def col(k):return t.tensor([float(r[k]) for r in rows])
    def level(k):return col(k)/100
    V=[1-level('g0')];V.append(V[0]*col('dLogV').exp())
    C=[level('g0')];C.append(C[0]*col('dLogC').exp())
    D=[C[j]*level('dot_r'+str(j)) for j in (0,1)];O=[C[j]-D[j] for j in (0,1)]
    vp={l:[V[j]*level(l+'_v'+str(j)) for j in (0,1)] for l in ('dot','PERSON')}
    sp=[C[j]*level('PERSON_r'+str(j)) for j in (0,1)]
    assert all((o>0).all() for o in O)
    g={};pd={};pp={};r={};err=0.
    for z in itertools.product((0,1),repeat=3):
        i,j,k=z; norm=V[i]+D[j]+O[k]
        g[z]=100*(D[j]+O[k])/norm;pd[z]=100*(vp['dot'][i]+D[j])/norm
        pp[z]=100*(vp['PERSON'][i]+sp[k])/norm;r[z]=100*D[j]/(D[j]+O[k])
    u=(0,0,0);w=(1,1,1)
    for j in (0,1):
        z=(j,j,j);err=max(err,a.maxerr(pd[z]-col('dot_p'+str(j)),pp[z]-col('PERSON_p'+str(j)),g[z]-col('g'+str(j)),r[z]-col('dot_r'+str(j))))
    for label,p in [('dot',pd),('PERSON',pp)]:
        for x,y in itertools.product((0,1),repeat=2):
            err=max(err,a.maxerr(p[x,y,y]-p[u]-col(f'{label}_patch{x}{y}{y}')))
    assert err<1e-8
    log('Raw grouping: vocabulary, copy slots bearing 。, remaining copy slots. Check normalized endpoints, vocab, pointer and joint patches max pp error',f'{err:.5g}')
    log('UNNORMALIZED swaps: 1 means edited score bank, 0 means intact. Bits Vocab / 。 slots / other slots. NOT the primary patch code. Changes and contributions pp.')
    for key,name in (((0,1,0),'dotOnly'),((0,0,1),'otherCopyOnly'),((0,1,1),'allCopyOnly'),((1,0,1),'allButDot'),((1,1,0),'allButOtherCopy'),(w,'full')):
        a.bars('RAW '+name,a.boot({k:x[key]-x[u] for k,x in [('dg',g),('dot',pd),('PERSON',pp),('drDot',r)]}))
    a.bars('RAW restoreDotFromFull',a.boot({k:x[1,0,1]-x[w] for k,x in [('dg',g),('dot',pd),('PERSON',pp),('drDot',r)]}))
    # Allocate probability terms at the registered symmetric leverage, now
    # averaging all 6 orders of a different, disjoint score-bank grouping.
    lev=(level('dot_r0')+level('dot_r1')-level('dot_v0')-level('dot_v1'))/2
    gb=(level('g0')+level('g1'))/2
    parts=[a.shapley(x) for x in (g,r,pd,pp)]
    agg=[]
    for name,(dg,dr,fd,fp) in zip(('vocab','dotSlots','otherCopy'),zip(*parts)):
        x={'dg':dg,'G':dg*lev,'T':dr*gb,'dotFull':fd,'personFull':fp};agg.append(x)
        a.bars('RAW all-order '+name,a.boot(x))
    for key,original_key in [('dg','dg'),('G','dot_G'),('T','dot_T'),('dotFull','dot_dp'),('personFull','PERSON_dp')]:
        assert a.maxerr(sum(q[key] for q in agg)-col(original_key))<1e-8
    ids=[int(x['seed_sign']) for x in matches if x['sign']=='。' and x['method']=='across']
    keep=t.tensor([int(x['seed']) in set(ids) for x in rows]);assert int(keep.sum())==len(set(ids))==len(ids)
    for name,mask in [('all',t.ones_like(keep)),('matchedCases',keep),('unmatchedAsCase',~keep)]:
        v=a.boot({k:col('dot_'+k)[mask] for k in ('G','T','GQ','TQ')})
        v['gateLossLead']=-v['G']-v['T'].abs();v['queryGateLossLead']=-v['GQ']-v['TQ'].abs()
        a.bars('SENS '+name+' n='+str(int(mask.sum())),v)
    log('Post hoc results only; primary D176 decision unchanged.')
    log('ALL CHECKS PASS')

if __name__=='__main__':
    f=io.StringIO()
    def log(*xs):print(*xs,file=f)
    a.log=log
    main();out=f.getvalue();print(out,end='')
    with open('output.txt','a',encoding='utf8') as fp:fp.write(out)
