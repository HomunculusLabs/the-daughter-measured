"""D125 2026-12-27 EST post hoc sensitivity after seeing 年年 dominate the
pointer-off appendix. Reuse the saved free runs. Remove from the count (not
from the input or denominator) endpoints ending four consecutive 年, and
then any four identical characters. No tests added to registered verdict.
Resample matched seeds as before. Run dpy residual.py after explore.py.
"""
import sys
sys.dont_write_bytecode=True
import io,contextlib
from writer import N,T,CORNERS,sha,WT,WFILE,th,D,HERE
from analyze import BOOT,BSEED,fmt
from explore import read_totals,gzip,json
from collections import defaultdict

@th.inference_mode()
def main():
    th.set_num_threads(1)
    output=HERE/'output.txt'; report=output.read_text(); capture=io.StringIO()
    assert 'D125 post hoc diagnostics complete' in report and '[RESIDUAL]' not in report
    assert sha('by_seed.tsv.gz') in report and sha('pages.jsonl.gz') in report and sha(WFILE)==WT
    stats=read_totals(); rows=defaultdict(list)
    with gzip.open('pages.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            seed,c,poem=json.loads(line)
            if c not in CORNERS:continue
            x=poem[1:]; assert len(x)==T
            ycount=constant=0
            for t in range(3,T):
                four=x[t-3:t+1];ycount+=four=='年年年年';constant+=len(set(four))==1
            alln=int(float(stats[len(rows[c])][c+'.total']))
            assert 0<=ycount<=constant<=alln
            rows[c].append([alln,ycount,constant,alln-ycount,alln-constant,int(ycount>0)])
    ids=th.randint(N,(BOOT,N),generator=th.Generator().manual_seed(BSEED))
    w=th.zeros((BOOT+1,N),dtype=D);w[0]=1;w[1:].scatter_add_(1,ids,th.ones_like(ids,dtype=D))
    sums={c:w@th.tensor(rows[c],dtype=D) for c in CORNERS}
    with contextlib.redirect_stdout(capture):
        print('[RESIDUAL] exploratory count exclusions, 2026-12-27, secondary to 年年 finding; no re-generation or masking.')
        print('residual.py SHA256',sha(__file__),'input output.txt SHA256',sha(output))
        print('cell all 年年年年 anyFourEqual noYearFour noFourEqual poemsWithYearFour')
        for c in CORNERS:print(c,*sums[c][0].long().tolist())
        for i,label in enumerate(['all','年年年年','anyFourEqual','noYearFour','noFourEqual']):
            on,off=[(sums['both_'+s][:,i]-sums['keep_'+s][:,i])/(T*N) for s in ['on','off']]
            print(label,'joint Δon',fmt(on),'Δoff',fmt(off),'off/on',fmt(off/on) if (on>0).all() else 'unstable')
        for s in ['on','off']:
            d=sums['both_'+s]-sums['keep_'+s]
            print(s,'Δ rate of poems with 年年年年',fmt(d[:,5]/N),'share of net endpoints year',fmt(d[:,1]/d[:,0]),'anyFourEqual',fmt(d[:,2]/d[:,0]))
        print('D125 end SHA256',sha(WFILE),'primary registration',sha('PREREG.md')); assert sha(WFILE)==WT
    with output.open('a',encoding='utf8') as f:f.write('\n'+capture.getvalue())
    print(capture.getvalue())
if __name__=='__main__':main()
