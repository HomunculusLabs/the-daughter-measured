"""Aggregation and exact printed-digit D37 gates. Units are percent unless noted."""
import sys
sys.dont_write_bytecode=True
import csv
from setup_d37 import *
from engine import Engine, rms

EXPECTED_COUNTS=[[[2042,611],[283,13],[7609,96],[389,2]],
                 [[1110,88],[409,6],[3856,17],[110,0]],
                 [[2489,547],[191,16],[7136,186],[477,5]],
                 [[2435,773],[405,12],[7356,138],[165,0]],
                 [[2078,758],[306,11],[7324,116],[315,2]]]


def is_han(c):return '\u4e00'<=c<='\u9fff'
def label(c):return {'\n':'⏎',' ':'␣'}.get(c,c)

def interval(series,fmt='.2f'):
    lo,hi=series[1:].quantile(torch.tensor([.025,.975],dtype=F))
    return f'{series[0]:{fmt}}% [{lo:{fmt}}, {hi:{fmt}}]'

def ci_low(x):return float(x[1:].quantile(.025))
def ci_high(x):return float(x[1:].quantile(.975))

def boot(seed):
    # Row zero is the actual sample, followed by whole-poem resamples.
    g=torch.Generator().manual_seed(seed)
    rows=torch.randint(SIZE,(2000,SIZE),generator=g)
    z=torch.zeros((2001,SIZE),dtype=F)
    z[0]=1
    z[1:].scatter_add_(1,rows,torch.ones_like(rows,dtype=F))
    return z

class Matches:
    def __init__(self):self.checks=[]
    def want(self,key,got,expected):
        self.checks.append((key,got==expected))
        if got!=expected:log('ANCHOR MISMATCH',key,'measured',got,'target',expected)
    def finish(self):
        q=sum(b for _,b in self.checks)
        ok=q==len(self.checks)
        log('Phase 1 headline groups',str(q)+'/'+str(len(self.checks)), 'PASS' if ok else 'FAIL')
        log('Matched: '+', '.join(k for k,b in self.checks if b))
        return ok


def pctvec(x,decimals):return [f'{i:.{decimals}f}' for i in x]


def write_rows(path,headers,*data):
    with open(path,'w',encoding='utf8',newline='') as out:
        writer=csv.writer(out,delimiter='\t',lineterminator='\n')
        writer.writerow(headers)
        writer.writerows(zip(*[t.tolist() if isinstance(t,torch.Tensor) else t for t in data],strict=True))


def summarise(phase,m,seq,st,checker):
    base=phase=='anchor'
    s=20261224 if base else 17439997
    b=boot(s)
    masks=preds(m,seq)
    pool=masks[:,:,:4].any(-1)
    mask=torch.cat((pool[:,:,None],masks),dim=-1)
    totals=mask.sum(1).double()
    conditions=(*ARMS,'a0','sample')
    names=['pool',*CUES,'冬','明','歲歲','年歲','other→歲']
    moons=torch.stack([st[a]['moon'] if a!='sample' else st[a] for a in conditions],2)
    sums=torch.bmm(mask.transpose(1,2).double(),moons)
    n=b@totals
    rate=100*(b@sums.flatten(1)).reshape(len(b),len(names),-1)/n[:,:,None]
    losses=100*(1-rate/rate[:,:,:1])
    observed=st['written'].sum(0)
    keep=observed[:,:,0].amin(0)>=20
    assert torch.equal(totals[:,1:5].long(),st['written'][:,0,:,0])
    log('\n'+phase.upper(),'on',SIZE,'poems /',SIZE*T,'positions,',START[phase],'to',START[phase]+SIZE-1)
    log('Intervals: 95% paired percentile | 2000 seed-level replicates | RNG',s)
    log('Fixed sites: mean P(月) and 1−ratio loss on intact text; sampler = ＊ mask and 0.85.')
    for j,nm in enumerate(names):
        row=[f'{nm} n={int(n[0,j])}',f'poems={int((totals[:,j]>0).sum())}',f'intact {interval(rate[:,j,0])}']
        for k,a in enumerate(conditions[1:6],1):
            row.append(f'{a} {rate[0,j,k]:.2f}% loss {interval(losses[:,j,k],".1f")}')
        row.append('sampler '+interval(rate[:,j,6]))
        log(' | '.join(row))
    log('Fixed table loss minus competitor falls (percentage points):')
    contrasted=[]
    for k in (2,3,4):
        c=losses[:,0,1]-losses[:,0,k]
        log('table vs',conditions[k],interval(c,'.1f').replace('%',' pp'))
        contrasted.append(ci_low(c)>0)
    p1=all(contrasted)
    p2=bool((losses[0,0,1:4]>losses[0,0,2:5]).all())
    p3=bool(losses[0,0,1]>=50)
    log('Fixed order by loss:', ' > '.join(conditions[k+1] for k in losses[0,0,1:5].argsort(descending=True)))
    log('Free: counts 月 / opportunities, standardizing to intact cue weights; kept',*[CUES[j] for j in range(4) if keep[j]])
    f=(b@st['written'].double().flatten(1)).reshape(len(b),len(ARMS),4,2)[:,:,keep,:]
    r=f[...,1]/f[...,0]
    w=f[:,0,:,0]
    free=100*(r*w[:,None,:]).sum(-1)/w.sum(1,keepdim=True)
    lossfree=100*(1-free/free[:,:1])
    for k,a in enumerate(ARMS):
        desc=' '.join(f'{cue} {int(y)}/{int(x)}' for cue,(x,y) in zip(CUES,observed[k]))
        log(a,desc,'| weighted',interval(free[:,k]),'loss',interval(lossfree[:,k],'.1f'),'| 歲 alone',interval(100*r[:,k,0]))
    delta=free[:,1]-free[:,0]
    log('Free weighted table−intact:',interval(delta).replace('%',' pp'))
    p4=bool(keep.all() and (free[0,1]<free[0,2:]).all() and ci_high(delta)<0)
    ps=[p1,p2,p3,p4]
    log('D37 criteria:', ' '.join(f'P{i+1}={v}' for i,v in enumerate(ps)),f'{sum(ps)}/4')
    A=ps==[True,False,True,True]
    if base:
        checker.want('all 40 cue counts',observed.tolist(),EXPECTED_COUNTS)
        checker.want('pooled n',int(n[0,0]),10323)
        checker.want('fixed means',pctvec(rate[0,0,:5],2),['5.78','1.87','5.90','5.45','6.39'])
        checker.want('fixed losses',pctvec(losses[0,0,1:5],1),['67.7','-2.1','5.7','-10.6'])
        checker.want('free means',pctvec(free[0],2),['6.99','1.93','6.54','7.74','8.51'])
        checker.want('free losses',pctvec(lossfree[0,1:],1),['72.4','6.5','-10.7','-21.6'])
        checker.want('P1..4',A,True)
        checker.want('S1 cues',pctvec(rate[0,1:6,0],2),['22.76','2.57','1.58','1.10','36.04'])
        checker.want('歲 loss',f'{losses[0,1,1]:.1f}','68.9')
    e=Engine(m)
    ix=m.id['歲']; moon=m.id['月']
    bare=e.bare(e.e)
    bp=[100*e.bare(x[ix])[moon] for x in (e.e,e.d,e.u)]
    log('Layer-free 歲→月 | full, projected only, learned only (each with own RMS):',*(f'{q:.2f}%' for q in bp))
    gap=bp[0]-rate[:,1,0]
    log('Bare minus intact',interval(gap).replace('%',' pp'),'| ratio',f'{bp[0]/rate[0,1,0]:.3f}')
    Bmain=bool((ci_low(gap)>=10) and (rate[0,1,0]>rate[0,2:5,0]).all() and losses[0,1,1]>=50)
    if base:checker.want('E2 bare trio',pctvec(bp,2),['42.16','23.16','31.43'])
    check=stock('bare')
    x=torch.arange(e.v).view(-1,1)
    err=(check.forward(x)[:,0].exp()-bare).abs().max()
    log('Bare vs stock, both blocks and pointer disabled on every input:',f'{err:.2e}')
    assert err<1e-9
    for part in (e.d,e.u):
        check.embed=part
        assert (check.forward(x)[:,0].exp()-e.bare(part)).abs().max()<1e-9
    nread=seq[:,:-1].flatten().bincount(minlength=e.v)
    probs=torch.stack([st[a]['totals'] for a in ARMS])/nread.clamp_min(1)[None,:,None]
    for a in range(5):
        assert (probs[a].sum(-1)-(nread>0).double()).abs().max()<1e-10
    eligible=(nread>=100).nonzero().flatten()
    order=eligible[probs[0,eligible,moon].argsort(descending=True)]
    log('Top 月 cues with ≥100 reads:',*[f'{label(m.vocab[i])} {100*probs[0,i,moon]:.2f}% ({int(nread[i])})' for i in order[:5]])
    full_col=probs[0,eligible,moon]; bare_col=bare[eligible,moon]
    ranks=[z.argsort().argsort().double() for z in (full_col,bare_col)]
    assert all(x.unique().numel()==len(x) for x in (full_col,bare_col))
    rho=torch.corrcoef(torch.stack(ranks))[0,1]
    log('E2 rank rho',f'{rho:+.3f}','eligible',len(eligible))
    # Re-select S7 comparison pairs independently, not from the published list.
    peak=probs[0].masked_fill((nread<200)[:,None],-1).max(0)
    rows=[]
    for j,c in enumerate(m.vocab):
        if is_han(c) and j!=moon and peak.values[j]>=.1:
            i=peak.indices[j].item()
            ok=probs[:,i,j]
            rows.append((label(m.vocab[i])+c,nread[i].item(),ok[0].item(),bare[i,j].item(),*(100*(1-ok[1:]/ok[0])).tolist()))
    q=torch.tensor([r[4] for r in rows],dtype=F).quantile(.5)
    frac=torch.tensor([r[3]/r[2] for r in rows],dtype=F).quantile(.5)
    write_rows(f'{phase}-pairs.tsv',['pair','reads','full','bare','loss_table','loss_m0','loss_m1','loss_ptr'],*list(zip(*rows)))
    log('S7 qualifying other targets',len(rows),'median loss',f'{q:.1f}%','median bare/full',f'{frac:.2f}')
    log('S7 pairs:',*[r[0] for r in rows])
    if base:
        checker.want('冬 strongest',m.vocab[order[0]],'冬')
        checker.want('E2 rho',f'{rho:.3f}','0.865')
        checker.want('S7 count and median',(len(rows),f'{q:.1f}'),(47,'71.2'))
    payload=torch.cat((totals,sums.flatten(1),st['written'].flatten(1).double()),1)
    headers=['n_'+n for n in names]+['sum_'+n+'_'+a for n in names for a in conditions]+['free_'+a+'_'+cue+'_'+entry for a in ARMS for cue in CUES for entry in ('n','月')]
    write_rows(phase+'-poems.tsv',['seed',*headers],range(START[phase],START[phase]+SIZE),*payload.T)
    return A,Bmain,b
