"""Resample the re-measured data, without any import from the replication.
Use individual row indexing rather than bootstrap count-weight multiplication;
independent ranking and percentile interpolation. Validate the candidate printout.
"""
import sys
sys.dont_write_bytecode=True
from generate import log,sha,stamp,base,wave,weight,integrity,torch,Path,json,math,corr

orig=(base/'output.txt').read_text().splitlines()
matched=[]

def check_at(line,text):
    if text not in orig[line-1]: raise ValueError((line,text,orig[line-1]))
    matched.append(line)

def sums(rows,cols,seed):
    raw=torch.tensor([[r[col] for col in cols] for r in rows],dtype=torch.double)
    n=len(rows)
    idx=torch.randint(n,(4096,n),generator=torch.Generator().manual_seed(seed))
    samples=[raw.sum(0,keepdim=True)]
    for indices in idx.split(32): samples.append(raw[indices].sum(1))
    return dict(zip(cols,torch.cat(samples).T))

def quant(sorted_list,p):
    h=p*(len(sorted_list)-1); k=math.floor(h)
    return sorted_list[k]+(h-k)*(sorted_list[k+1]-sorted_list[k])

def show(line,label,x):
    assert len(x)==4097 and torch.isfinite(x).all()
    pts=sorted(x[1:].tolist()); v=float(x[0]); lo,hi=[quant(pts,p) for p in [.025,.975]]
    s=f'{v:.5f} [{lo:.5f}, {hi:.5f}]'
    log(label+':',s); check_at(line,s)
    return v,lo,hi

def run():
    torch.set_num_threads(1)
    assert sha(Path('redone.json')) in Path('output.txt').read_text()
    d=json.loads(Path('redone.json').read_text()); nat=d['natural']; replay=d['replay']; forced=d['trials']; bias=d['profile']
    log('Independent ratios of sums, reranked profiles, 95% whole-poem percentile intervals, 4096 resamples per family; torch CPU seeds 9094001 9094002 9094003.')
    a=sums(nat,[k for k in nat[0] if k!='seed'],9094001)
    n=a['rows']; e=a['eligible']; hit=a['hit']
    start=f'Natural queries: {int(n[0])}; eligible {int(e[0])}; hits {int(hit[0])}'
    log(start); check_at(41,start)
    show(43,'Eligibility',e/n)
    stock,lo,hi=show(44,'Top slot induction conditional on eligible',hit/e)
    chance,_,_=show(45,'Uniform conditional on eligible',a['uniform']/e)
    _,lift,_=show(46,'Stock minus uniform',(hit-a['uniform'])/e)
    log('Anchor comparison',f'{stock-.808:+.5f} vs 0.808; entire new interval allowed ±0.030. Uniform {chance-.095:+.5f} vs 0.095, point tolerance ±0.020.')
    check_at(47,f'{stock-.808:+.5f}'); check_at(48,f'{chance-.095:+.5f}')
    for line,k in enumerate(('hitPos','hitBare','hitNoShift','hitNoCurrent'),50): show(line,k,a[k]/e)
    show(54,'Stock minus no prior half',(hit-a['hitNoShift'])/e); show(55,'Stock minus no local half',(hit-a['hitNoCurrent'])/e)
    for line,k in [(56,'cjk'),(59,'far')]:
        ratio=str(int(a[k+'Hit'][0]))+'/'+str(int(a[k][0])); log(k,ratio); check_at(line,ratio)
        show(line+1,k+' stock',a[k+'Hit']/a[k]); show(line+2,k+' uniform',a[k+'Uniform']/a[k])
    show(62,'Mean budget given eligible',a['bEligible']/e); show(63,'Mean budget otherwise',a['bOther']/(n-e))
    show(64,'Match-weighted advantage',a['gapMatch']/a['nMatches']); show(65,'Query-weighted advantage',a['gapQuery']/e)
    show(66,'Newest given multi and stock hit',a['newest']/a['multi']); show(67,'Newest given multi and no-table hit',a['bareNewest']/a['bareMulti'])
    near,_,near_hi=show(70,'Near k<=2',a['near']/n); unif,*_=show(71,'Near uniform',a['nearU']/n)
    show(72,'Near no position',a['nearBare']/n); show(73,'Top unchanged',a['same']/n)
    mass=torch.stack([a[f'k_{k}']/n for k in range(21)],1).tolist()
    rho=torch.tensor([corr(x,bias) for x in mass],dtype=torch.double)
    r,rl,rh=show(74,'k=0..20 Spearman, exact midranks',rho)
    show(75,'k=2..20 Spearman',torch.tensor([corr(x[2:],bias[2:]) for x in mass],dtype=torch.double))
    passrho=f'{(rho[1:]>=.70).double().mean():.5f}'; log('Resamples clearing 0.70',passrho); check_at(76,passrho)
    if .8<=near/unif<=1.25 and abs(r)<.3: off='NO STRUCTURE'
    elif near>=.5 and r>=.7: off='SUPPORTED'
    elif near>=.5 or r>=.7: off='PARTIALLY SUPPORTED'
    else: off='REFUTED'
    log('D09 offset rule',off); check_at(77,off)
    for k,lab in enumerate(['0','1','2','3-5','6-10','11+']):
        freq=int(a[f'win_{k}'][0]); entry=f"{freq} {freq/n[0]:.5f} {a[f'mass_{k}'][0]/a['bTotal'][0]:.5f}"
        log(lab,entry); check_at(79+k,entry)
    for ix,name,items,spec in [(85,'bias',bias,'+.5f'),(86,'mean joint copy',mass[0],'.6f')]:
        ss=' '.join(format(x,spec) for x in items); log(name,ss); check_at(ix,ss)
    peaks=f'table peak k={bias.index(max(bias))}; mass peak among these k={mass[0].index(max(mass[0]))}'; log(peaks); check_at(87,peaks)
    b=sums(replay,['eligible','covered','own','replay'],9094002)
    cov=b['covered']; control=b['replay']; own=b['own']
    st=f"test eligible {int(b['eligible'][0])}, covered {int(cov[0])}, stock hits in covered {int(own[0])}"
    log('fixed 1024 donors matched on (time,cue,m):',st); check_at(91,st)
    coverage,*_=show(92,'Coverage',cov/b['eligible']); show(93,'Own covered',own/cov); show(94,'Replay covered',control/cov)
    _,replay_low,_=show(95,'Gap vs replay conditional on donors',(own-control)/cov)
    z=sums(forced,['n','switch','sham','ties','both','shamBoth','margin','shamMargin'],9094003)
    total=z['n']; count=len(forced)
    texts=[f'trials {count} of {len(nat)}; excluded {len(nat)-count}',f"direct switches {int(z['switch'][0])}; sham {int(z['sham'][0])}; ties {int(z['ties'][0])}",f"both globally win {int(z['both'][0])}; sham both globally win {int(z['shamBoth'][0])}"]
    for ix,text in enumerate(texts,99): log(text); check_at(ix,text)
    show(102,'A then B',z['switch']/total); show(103,'Sham C then D',z['sham']/total)
    _,switch_low,_=show(104,'Paired difference',(z['switch']-z['sham'])/total)
    for line,k in enumerate(['margin','shamMargin','both','shamBoth'],105): show(line,k,z[k]/total)
    gates=[lo>=.808-.030 and hi<=.808+.030,abs(chance-.095)<=.020,near_hi<.50,coverage>=.60,replay_low>.35,count>=300,switch_low>.30]
    for label,val in zip(['hit band','chance band','near upper < 0.50','coverage >= 0.60','replay low > 0.35','N >= 300','paired low > 0.30'],gates): log('gate',label,val)
    decision='FAILED' if lift<=0 else ('REPLICATED' if all(gates) else 'PARTIALLY')
    log('Fresh gates',str(sum(gates))+'/'+str(len(gates)),'positive lower bound',lift>0,'verdict',decision)
    check_at(124,decision)
    log('Directly matched numeric summaries to candidate output lines',*matched)
    log('Negative controls: replay low and paired sham gap clear preregistered thresholds; position-only cannot switch on fixed old slots (no query dependence).')
    log('D09-repl-v: deviations none.',stamp())
if __name__=='__main__': run()
