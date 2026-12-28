"""Registered endpoints. Monte Carlo units are complete paths, NOT steps."""
from analyze import Path,t,T,K,PRE,json,log,gold,sha
import math

def mean(x): return x.double().mean().item()
def se(x): return float(x.double().std()/math.sqrt(len(x)))
def ci(y): return tuple(t.quantile(y,t.tensor([.025,.975],dtype=t.float64)).tolist())
def limits(y,scale=1):
    a,b=ci(y*scale); return f'[{a:.6g}, {b:.6g}]'

def boot(x,g):
    # x: N x features; paired resampling only within a single trajectory panel
    return t.cat([x[t.randint(len(x),(25,len(x)),generator=g)].mean(1) for _ in range(80)])

def result(label,x,rep):
    print(label,'N',len(x),'mean',f'{mean(x):.10g}','SE',f'{se(x):.6g}','95%',limits(rep),
          'compact',f'{mean(x):.6g}','percent',f'{mean(x)*100:.6g}%','per-million',f'{mean(x)*1e6:.6g}',limits(rep,1e6))

def concentration(label,x):
    n=len(x); positive=int((x>0).sum())
    if positive:
        largest=float(x.max()/x.sum()); ess=float(x.sum().square()/x.square().sum())
        print(label,'nonzero paths',positive,'of',n,'max share',f'{largest:.5%}','mass ESS',f'{ess:.2f}',
              'RSE',f'{se(x)/mean(x):.4%}','SPARSE/CONCENTRATED' if positive<30 or ess<30 or largest>.1 else 'observed only')
    else:
        print(label,'nonzero paths 0 of',n,'one-sided 95% upper on positive PROPOSAL path frequency',f'{1-.05**(1/n):.9g}','NOT a bound of zero risk')

def make_table(m,search):
    ids=m.encode(search['text']); k=search['k']; ranks=[]; prod=1.
    with open('witness.tsv','w') as f:
        print('draw\tprefix\tnext\trank_ge\tties_including_this\tq_at_k\tq_at_200\tlog_gap_to_kplus1\tprob_path_to_here_at_k',file=f)
        for j in range(1,len(ids)):
            lp=m.forward(t.tensor([ids[:j]]))[0,-1]; lp[1]=-t.inf; ch=ids[j]
            score=lp[ch]; r=int((lp>=score).sum()); ranks.append(r)
            p=float(gold(lp,k)[ch]); prod*=p; p2=float(gold(lp,200)[ch]); gap=float(score-lp.sort(descending=True).values[k])
            assert gap>0 and p>0 and p2>0
            print(j,repr(m.decode(ids[:j])),repr(m.vocab[ch]),r,int((lp==score).sum()),p,p2,gap,prod,sep='\t',file=f)
    assert max(ranks)==k and ranks==search['ranks'] and math.isclose(prod,search['prob'][str(k)],rel_tol=1e-10,abs_tol=0.)
    print('witness.tsv stock PASS',len(ranks),'of',len(ranks),'sha256',sha('witness.tsv'),'text',search['text'],'k',k,'path probability',f'{prod:.6g}')

def incidental(m,num,a):
    # Verification supplement only. Never search from a sampled prefix. Audit all
    # cat-arm candidates that could improve the *prior* 191, not just our new k.
    rows=[(i,j,False) for i,j in (a['rank']<191).nonzero().tolist()]
    if num==8:
        rows.extend((i,j,True) for i,j in ((a['pd']>0)&(a['brank']<191)).nonzero().tolist())
    name=f'incidental-{num}.tsv'; seen=0; peak=0.
    with open(name,'w') as f:
        print('row0\tbranch\ttext\tancestral_max\tcat_rank\twhole_k\tstock_ranks_in_order',file=f,sep='\t')
        for i,j,br in rows:
            prefix=a['ids'][i,:j+1].tolist()+([m.id['的']] if br else [])
            seq=prefix+[m.id['貓']]; assert m.id['貓'] not in prefix
            lp=t.stack([m.forward(t.tensor([seq[:u]]))[0,-1] for u in range(1,len(seq))]); lp[:,1]=-t.inf
            p=gold(lp,a['k'])
            rs=(lp>=lp.gather(1,t.tensor(seq[1:])[:,None])).sum(1).tolist()
            assert rs[-1]==int(a['brank' if br else 'rank'][i,j])
            peak=max(peak,float((p[:j+1,m.id['貓']]-a['q'][i,:j+1]).abs().max()))
            if br: peak=max(peak,abs(float(p[-1,m.id['貓']]-a['qd'][i,j])),abs(float(p[-2,m.id['的']]-a['pd'][i,j])))
            print(i,br,repr(m.decode(seq)),max(rs[:-1],default=0),rs[-1],max(rs),rs,file=f,sep='\t')
            seen+=int(max(rs)<191)
    assert peak<1.e-10
    print('verification supplement arm',num,'incidental terminal ranks <191 checked stock prefix-by-prefix',len(rows),'whole <191',seen,'(not optimized; overlapping branches possible)','max |dq|',f'{peak:.4g}',name,sha(name))

def report(m):
    g=t.Generator().manual_seed(1592999)
    search=json.loads(Path('search.json').read_text()); assert search['pre']==PRE
    make_table(m,search)
    log('Monte Carlo. 2000 whole-path percentile bootstrap replicates; seed 1592999. Approximate 95% intervals conditional on observed variation, not guarantees for unobserved tails.')
    X={}; R={}; bad={}; exact=search['exact']; de=m.id['的']; totalN=0
    for num in range(1,9):
        name=f'arm{num}.pt'; a=t.load(name,weights_only=True,map_location='cpu')
        assert a['pre']==PRE and a['arm']==num
        x=a['total']; q=a['q']; n=a['n']; ids=a['ids'].long(); totalN+=n
        assert ids.shape==(n,T+1) and q.shape==(n,T)
        label=f"arm {num} {a['token']} {'top-200' if a['k'] else 'full'} {'plain' if a['cond'] else 'direct'}"
        print('\n',name,'sha256',sha(name))
        if num in (7,8): incidental(m,num,a)
        if a['cond']:
            s=t.cat((t.ones_like(q[:,:1]),(1.-q[:,:-1]).cumprod(-1)),-1)
            parts=q*s
            assert (parts.sum(1)-x).abs().max().item()<1.e-10
            if num in (1,2): bad[num]=q.sum(1)
            ix=ids[:,:-1]==de
            print('  positive hazard visits',int((q>0).sum()),'of',q.numel(),'after 的',int(((q>0)&ix).sum()),'mass fraction after 的',f'{float(parts[ix].sum()/parts.sum()):.5%}' if x.sum()>0 else 'NA')
            print('  draw 1..20 vs 21..80 means',f'{mean(parts[:,:20].sum(1)):.8g}',f'{mean(parts[:,20:].sum(1)):.8g}')
        else:
            assert t.equal(x.bool(),ids.eq(m.id['月']).any(1)); print('  direct hits',int(x.sum()),'of',n)
        cols=[x]
        if num==8:
            # q[j] predicts draw j+1. The branch anchored at index j prices draws
            # j+1 (的), then j+2 (貓). Its multiplier is survival BEFORE j+1.
            via=s[:,:-1]*a['pd']*a['qd']
            other=parts*(~ix)
            # Exact draw 1..3 and draw 4 via 的; no reuse of sampled versions.
            main=exact+other[:,3:].sum(1)+via[:,3:].sum(1)
            # second construction starting from plain, subtracting overlapping cells
            check=x-parts[:,:3].sum(1)-(ix[:,3:]*parts[:,3:]).sum(1)+exact+via[:,3:].sum(1)
            assert (main-check).abs().max().item()<1.e-15
            assert search['parts'][:3]==[0.,0.,0.]
            cols.extend((main,via[:,3:].sum(1),other[:,3:].sum(1),main-x))
            print('  cutoff',K,'positive plain hazards by draw',[(j+1,int(v)) for j,v in enumerate((q>0).sum(0)) if v])
            print('  legal positive 的 lookaheads',int((via>0).sum()),'of',via.numel(),'draws 5..80',int((via[:,3:]>0).sum()))
            print('  by cat draw',[(j+2,int(v)) for j,v in enumerate((via>0).sum(0)) if v])
        reps=boot(t.stack(cols,1),g)
        result(label,x,reps[:,0]); concentration(label,x)
        X[num]=x; R[num]=reps[:,0]
        if num==8:
            result('貓 top-200 PRIMARY integrated',main,reps[:,1]); concentration('integrated, subtract fixed constant',main-exact)
            result('貓 via 的, draws 5..80',cols[2],reps[:,2]); concentration('的 after exact region',cols[2]); concentration('other, draws 4..80',cols[3]); result('貓 non-的, draws 4..80',cols[3],reps[:,3])
            result('paired integrated minus plain',cols[4],reps[:,4]); print('plain SE / integrated SE',f'{se(x)/se(main):.5g}' if se(main)>0 else 'NA')
            print('  fixed early',f'{exact:.9g}','fraction',f'{exact/mean(main):.4%}','estimated 的 fraction incl. exact',f'{(exact+mean(cols[2]))/mean(main):.4%}')
            for a0,b0 in [(1,4),(5,10),(11,20),(21,40),(41,80),(1,20),(21,80)]:
                # Clip both start and stop past the already-enumerated positions.
                otherhit=other[:,max(3,a0-1):b0].sum(1)
                dehit=via[:,max(3,a0-2):b0-1].sum(1)
                fixed=exact if a0<=4<=b0 else 0.
                sub=otherhit+dehit
                print(f'  cat draws {a0}..{b0}',f'{mean(sub)+fixed:.7g}',f'{(mean(sub)+fixed)/mean(main):.3%}','positive MC paths',int((sub>0).sum()))
                if not sub.any() and not fixed: concentration('  this slice',sub)
            print('  primary independent block means', ' '.join(f'{mean(block):.6g}' for block in main.chunk(8)))
            X[9]=main; R[9]=reps[:,1]
    print('\nControl: 月 survival vs independent direct. Need |z| <= 3, SE <= 0.02; omitted survival |z| > 5')
    gate=True
    for i in (1,2):
        ref=X[i+2]
        s=math.hypot(se(X[i]),se(ref)); z=abs(mean(X[i])-mean(ref))/s
        sb=math.hypot(se(bad[i]),se(ref)); zb=abs(mean(bad[i])-mean(ref))/sb
        ok=z<=3 and s<=.02 and zb>5; gate &= ok
        print('月',('full' if i==1 else 'top-200'),'weighted',f'{mean(X[i]):.6f}','direct',f'{mean(ref):.6f}','combined SE',f'{s:.6f}','abs z',f'{z:.3f}','unweighted',f'{mean(bad[i]):.6f}','unweighted combined SE',f'{sb:.6f}','abs z',f'{zb:.3f}','PASS' if ok else 'FAIL')
    print('\nRatios of independent panel means top-200 / full. 月 controls are separate; no direct ghost count used.')
    rat={}
    for i,j,label in [(2,1,'月'),(6,5,'幸'),(8,7,'貓 plain'),(9,7,'貓 PRIMARY')]:
        rr=R[i]/R[j]; rat[i]=rr; eff=mean(X[i])/mean(X[j])
        print(label,'ratio',f'{eff:.7g}',limits(rr),'percent',f'{100*eff:.6g}%',limits(rr,100),'loss',f'{100*(1-eff):.6g}%')
    diff=rat[6]-rat[9]; point=mean(X[6])/mean(X[5])-mean(X[9])/mean(X[7])
    print('幸 retention minus 貓 retention',f'{point:.7g}',limits(diff),'pp',f'{point*100:.6g}',limits(diff,100))
    def decide(delta):
        if not gate: return 'PROVISIONAL'
        a,b=ci(delta); return 'SUPPORTED' if a>0 else 'OPPOSITE' if b<0 else 'UNRESOLVED'
    print('R: 貓 retention <1%',decide(.01-rat[9]),'; 幸 retention larger',decide(diff),'; bootstrap criterion, can miss unsampled tail.')
    print('Approximate per 100 million poems (means only):', ' '.join(f'{i}={mean(X[i])*1e8:.6g}' for i in [5,6,7,8,9]))
    log('stats PASS total independent trajectories',totalN,'of which direct controls',len(X[3])+len(X[4]),'control gate',gate)
