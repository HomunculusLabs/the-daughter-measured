"""Post-inspection numerical audit for D86 F32. No verdict or design changes.
The direct sum p log(p/q) in replicate.py has small absolute cancellation.
Re-evaluate without *any* logarithms using an independent power series.
"""
import os,sys
sys.dont_write_bytecode=True
from pathlib import Path
os.environ['TMPDIR']=os.environ['XDG_CACHE_HOME']=str(Path.cwd())
from replicate import Writer,noise,distribution,common,loadstats,wt,sha,approved,t,refline,fmt,M,L,batch
from datetime import datetime

def line(*args): print(*args,file=f,flush=True)

@t.inference_mode()
def run():
    line('F32 cancellation audit',datetime.now().astimezone().isoformat(),'start',sha(wt)); assert sha(wt)==approved
    try:
        stock=common.load(threads=1)
        simple=common.Daughter.load(common.WDIR,dtype=t.float32)
    except Exception as e:
        line('blocked:',repr(e)); raise
    assert t.get_num_threads()==1 and stock.embed.device.type=='cpu'
    A,_=loadstats(); checks=t.tensor(A['F32'],dtype=fmt)
    m=Writer(stock); rmax=0; totals=[]
    for start in range(0,M,batch):
        x=m.write(noise(start,batch))
        for b in x[:,:L].split(64):
            p=distribution(stock,b)[0]; q=distribution(simple,b)[0]
            # r=(p-q)/q. The unknown is masked in both; define r=0 there.
            r=p-q; denom=q.clone(); denom[...,1]=1; r.div_(denom)
            rmax=max(rmax,float(r.abs().max())); assert rmax<1e-3
            # q*((1+r)log(1+r)-r) = q*sum_{j>=2} (-r)^j/(j*(j-1)).
            poly=1/(8*7)
            for j in range(7,1,-1): poly=1/(j*(j-1))-r*poly
            d=(q*r.square()*poly).sum((1,2))
            totals.append(d)
        if (start+batch)%512==0: print('degree-8 independent KL, n',start+batch,flush=True)
    dist=t.cat(totals); err=float((dist-checks[:,1]).abs().max())
    trunc=L*rmax**9/(9*8*(1-rmax))
    line('Checked pages',len(dist),'prefixes',len(dist)*L,'max |r|',rmax,'degree 8 series tail bound per poem (not arithmetic roundoff)',trunc)
    line('max abs per-poem discrepancy vs original generalized KL',err,'mean',float(dist.mean()),'mean from records',float(checks[:,1].mean()))
    g=t.Generator().manual_seed(860001)
    rows=t.randint(M,(2000,M),generator=g); y=dist[rows].mean(1).sort().values
    def percentile(x):
        a=(len(y)-1)*x; i=int(a); return float(y[i])+(a-i)*float(y[i+1]-y[i])
    line('2000 resamples 95% interval',percentile(.025),percentile(.975))
    s=f'A.seq_KL F32 {dist.mean():.9g} [{percentile(.025):.9g}, {percentile(.975):.9g}] margin=0.020 PASS'
    line('Independent series',s); line('Original receipt',refline('A.seq_KL F32'))
    assert s==refline('A.seq_KL F32') and err<1e-19
    line('F32 stable check PASS')
if __name__=='__main__':
    with open('small_kl.txt','w') as f:
        try: run()
        finally:
            line('end',sha(wt)); assert sha(wt)==approved
    # Join text receipts within this dpy slot, after the audit log is closed.
    import finish
