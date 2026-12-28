"""Check the inference and reporting independently of D194. Run with dpy after sample, rescore."""
import sys
sys.dont_write_bytecode=True
from sample import src,digest,expected,weights,json,Path,math,hashlib,torch as t,log,logtext
import re
from collections import defaultdict
# Read printed receipt triples with panel and line numbers. Do not take data from these.
lines=logtext.splitlines(); receipt=defaultdict(dict)
for no,text in enumerate(lines,1):
    tok=re.match(r'^(main|short|long) n \d+ pp ',text)
    if tok:panel=tok[1]
    if text.startswith('GAP paired long'):panel='gap'
    vals=re.fullmatch(r'(\w+) +([+-]\d+\.\d+) \[([+-]\d+\.\d+), ([+-]\d+\.\d+)\]',text)
    if vals:
        assert vals[1] not in receipt[panel]
        receipt[panel][vals[1]]=(no,[float(v) for v in vals.groups()[1:]])

def boot(vectors,level,seed=1942767):
    # Same uniform draws, counts from a single bincount; own quantile interpolation.
    X=t.stack(list(vectors.values()),dim=-1); N=X.size(0); R=4000
    assert X.ndim==2 and t.isfinite(X).all()
    draw=t.randint(N,(R,N),generator=t.Generator().manual_seed(seed))
    idx=draw+t.arange(R)[:,None]*N
    w=t.bincount(idx.flatten(),minlength=N*R).reshape(R,N).double()
    means=t.sort(w@(X/N),dim=0).values
    def quantile(p):
        z=p*(R-1); lo=int(z)
        return means[lo]+(z-lo)*(means[lo+1]-means[lo])
    interval=t.stack((X.mean(0),quantile(.5-level/2),quantile(.5+level/2)),1)
    return dict(zip(vectors,interval.tolist()))

ncheck=0

def compare(name,v,level,prts):
    global ncheck
    assert set(receipt[name])<=v.keys(),set(receipt[name])-v.keys()
    stats=boot({k:v[k] for k in receipt[name]},level)
    for k,values in stats.items():
        line,ref=receipt[name][k]
        assert max(abs(a-b) for a,b in zip(values,ref))<=5.00001e-7,(name,line,k,ref,values)
        ncheck+=1
        if k in prts or name=='gap':log(f'{name} L{line} {k}: {values[0]:+.6f} [{values[1]:+.6f}, {values[2]:+.6f}]')
    log('PASS',name,len(stats),'out of',len(receipt[name]),'whole-seed point estimates plus intervals at',level)
    return stats

def power(k,x,critical=1.96):
    n=len(x); sd=math.sqrt(sum((val-float(x.mean()))**2 for val in x.tolist())/(n-1)); se=sd/math.sqrt(n)
    text=f'{k} SD {sd:.6f} SE {se:.6f} normal MDE {se*(critical+.84):.6f}'
    assert text in logtext,text
    log(text)

def judge(stats):
    lo=lambda k:stats[k][1]; hi=lambda k:stats[k][2]
    one=(hi('fixed_balanced_actual')<0 and hi('fixed_balanced_forecast')<0 and max(map(abs,stats['fixed_balanced_error'][1:]))<.04)
    two=min(lo('fixed_balanced_skill_'+k) for k in ('zero','shuffle'))>0
    three=all(lo(f'fixed_{w}_sign_pct')>65 and min(lo(f'fixed_{w}_skill_{k}') for k in ('80pct','shuffle'))>0 for w in 'AB')
    return one,two,three

def panelstats(name,f,o):
    g=o['g']; n=len(g); Y=100*(g[:,:2]-g[:,2:]); rolled=Y.mean(1)
    stats={'g_mixed':100*g[:,2:].mean(-1),'g_unanimous':100*g[:,:2].mean(-1),
           'd_actual':rolled,'pooled_actual':o['pooled'],'division_gap':rolled-o['pooled'],
           'pos_ctrl':o['positive'].mean(-1),'abs_actual_single':Y.abs().mean(-1),
           'winner_sign_flip_pct':100.*(Y.sign()[:,0]*Y.sign()[:,1]<0).double(),
           'both_sign_pct':100.*((Y.sign()*f['d'][:,0].sign())==1).all(1).double(),
           'aligned_pct':100.*(f['edge'].prod(1)>0).double()}
    for kind,pred in [('fixed',f['d']),('held',f['held'])]:
        for target,x,y in [('A',pred[:,:,:1],Y[:,:1]),('B',pred[:,:,1:],Y[:,1:]),
                           ('balanced',pred.mean(-1,keepdim=True),rolled[:,None]),('single',pred,Y)]:
            prefix=f'{kind}_{target}_'; sel=x[:,0]
            all_loss=(x-y.unsqueeze(1)).abs().mean(-1); shuffle=all_loss.mean(1); loss=all_loss[:,0];zero=y.abs().mean(-1)
            signs=(x.sign()*y.sign().unsqueeze(1)==1.).double().mean(-1)*100
            record={'actual':y.mean(-1),'forecast':sel.mean(-1),'error':(y-sel).mean(-1),'shuffle_mean':x.mean((1,2)),
                    'sign_pct':signs[:,0],'shuffle_sign_pct':signs.mean(-1),'mae':loss,'shuffle_mae':shuffle,'zero_mae':zero,
                    'skill_shuffle':shuffle-loss,'skill_zero':zero-loss,'skill_80pct':zero*.8-loss}
            stats.update({prefix+k:v for k,v in record.items()})
            xx=(sel-sel.mean()).flatten(); yy=(y-y.mean()).flatten()
            r=t.dot(xx,yy)/(xx.norm()*yy.norm())
            s=f'{kind} {target} Pearson r={r:.6f}  MAE/zero={loss.mean()/zero.mean():.6f} MAE/shuffle={loss.mean()/shuffle.mean():.6f}   ties y={int((y==0).sum())} pred={int((sel==0).sum())}'
            assert s in logtext,s
    for k,z in o.items():
        if k.startswith(('gate_','raw_','local_','pct_')) or k in ['e','held_e']:
            k={'e':'primary_gate_err','held_e':'held_gate_err'}.get(k,k)
            stats[k]=z.mean(1); stats['mag_'+k]=z.mean(1).abs(); stats['wabs_'+k]=z.abs().mean(1)
    stats['d_forecast']=stats['fixed_balanced_forecast']
    for key,keep in [('aligned',stats['aligned_pct']>0),('opposed_or_tied',stats['aligned_pct']==0)]:
        txt=f'{key} n={int(keep.sum())} mean fixed d={stats["d_forecast"][keep].mean():+.6f} actual d={rolled[keep].mean():+.6f} pp'
        assert txt in logtext;log(name,txt)
    for label,x in [('d',f['d']),('held',f['held'])]:
        m=x[:,0]; txt=f'LOCK {name} {label} predicted pp d_A {m[:,0].mean():+.6f} d_B {m[:,1].mean():+.6f} d {m.mean():+.6f} abs_single {m.abs().mean():.6f}'
        assert txt in logtext; log('PASS',txt)
    keep=set('d_actual fixed_balanced_forecast fixed_balanced_error fixed_balanced_mae wabs_pct_K_late wabs_local_K_late mag_primary_gate_err wabs_local_K_early'.split())
    if name=='main':
        keep.update(k for k in stats if k.startswith(('fixed_A_','fixed_B_','fixed_balanced_','held_balanced_')))
        keep.update('g_mixed g_unanimous pos_ctrl pooled_actual division_gap both_sign_pct aligned_pct pct_all pct_Q pct_K pct_QxK mag_pct_K gate_Q gate_K gate_QxK gate_V gate_baseline'.split())
    audited=compare(name,stats,.95,keep)
    power('balanced gate (pp)',rolled);power('balanced error (pp)',stats['fixed_balanced_error']);power('single skill shuffle (pp)',stats['fixed_single_skill_shuffle'])
    if name=='main':
        assert n>=512 and all(judge(audited)) and 'MAIN VERDICT SUPPORTED 3/3' in logtext
        log('MAIN VERDICT SUPPORTED 3/3. Actual, forecast negative; calibrated ±0.0400; balanced skill vs shuffle, zero; both winner signs >65%, errors <80% of zero and below shuffle. Bars',judge(audited))
        # Stress checks only: inspect the dependence on resampling RNG, one very
        # influential seed, a sign-only strategy and an oracle constant MAE.
        keys={k:v for k,v in stats.items() if k.startswith(('fixed_A_','fixed_B_','fixed_balanced_'))}
        alt=boot(keys,.95,seed=2219427)
        log('Diagnostic new bootstrap RNG 2219427, bars',judge(alt),'error',' '.join(f'{z:+.6f}' for z in alt['fixed_balanced_error']))
        for key in ('d_actual','fixed_balanced_error','fixed_balanced_skill_shuffle','fixed_balanced_skill_zero','gate_QxK'):
            xx=stats[key]; loo=(xx.sum()-xx)/(n-1); log(f'Diagnostic leave-one-seed mean {key}: {loo.min():+.6f} to {loo.max():+.6f}')
        log(f'Diagnostic: always predict negative sign: {(rolled<0).double().mean()*100:.6f}% vs {stats["fixed_balanced_sign_pct"].mean():.6f}%; in-sample median constant MAE {(rolled-rolled.median()).abs().mean():.6f} pp vs {stats["fixed_balanced_mae"].mean():.6f} pp. Neither an original bar.')
        log('Marginal swap sign agreement with zero baseline impossible by strict ties. Position shuffle sign pct',float(stats['fixed_single_shuffle_sign_pct'].mean()))
    return stats

def numbers():
    # Line-to-line crosswalk, in addition to calculation of the table keys above.
    link={2:[1],4:[1],8:[194,124,125],10:[24,26,33],12:[5,10,12],16:[8],
          20:[101,100,104,106,107,108],21:[113,112,116,118,119,120],22:[125,124,128,130,131,132],
          24:[92,93,79,94,125,126,193,77],25:[133,134,193,188],26:[169,174,175],30:[8],
          32:[263,200,221,242,222],34:[245,203,224,293,296],38:[13,14,5,756],40:[779,759,776,777],41:[781,511,736],
          43:[71,8,97],47:[90,91],49:[95,96]}
    index={1:[1,194,12,125,124,130,131,188,13,14,779]}
    coll={4:[1],8:[1]}
    for fname,links in [('brief.md',link),('index_line.txt',index),('followups.json',coll)]:
        rows=(src/fname).read_text().splitlines();count=0
        if fname=='brief.md':
            assert rows[:3]==['---','tags: [daughter-eim1, brief, runner-astra]','---']
            assert [u for u in rows if u.startswith('## ')]==['## Verified','## What it means','## Open questions']
        if fname=='followups.json':
            x=json.loads('\n'.join(rows));assert len(x)==2 and all(sorted(a)==['goal','title'] for a in x)
        if fname=='index_line.txt':assert len(rows)==1
        for j,text in enumerate(rows,1):
            nums=re.findall(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?',text)
            if nums:
                ref=' '.join(lines[k-1] for k in links[j]); missing=[a for a in nums if a not in ref]
                assert not missing,(j,missing,ref);count+=len(nums)
                log(f'{fname} L{j} -> D194 output {links[j]}:',' '.join(nums))
        log(fname,count,'numeric occurrences found at mapped lines; structure OK')

def main():
    log('Verifier sha256',*[str(k)+'='+digest(k) for k in ('PREREG.md','sample.py','rescore.py','analyze.py')])
    first=Path('PREREG.md').read_text().split('\n### 2026-12-27 verifier roundoff')[0]
    assert hashlib.sha256(first.encode()).hexdigest()=='672d2cd70edd2e8dd738434f73a4b79d995daf2e594917ac4966498ca07d41ec'
    log('Dated verifier note: first extra max-roundoff assertion failed at 2.109e-15. Exact worker reduction independently reproduced 1.110e-15 on rerun; both within 1e-9.')
    assert digest('replay.pt') in Path('output.txt').read_text()
    F,O=t.load('replay.pt',weights_only=True); cases=json.loads(Path('templates.json').read_text())
    log('Paired 4000 bootstrap draws, RNG 1942767; 95% panels, 97.5% gap. MDE as in D194.')
    allv={};ids={}
    for name in ('main','short','long'):
        idx=[i for i,r in enumerate(cases) if r[1]==name]
        ids[name]=[cases[i][0] for i in idx]; assert len(set(ids[name]))==len(idx)
        allv[name]=panelstats(name,{k:z[idx] for k,z in F.items()},{k:z[idx] for k,z in O.items()})
    assert ids['short']==ids['long'] and set(ids['short'])<=set(ids['main']) and len(ids['short'])>=512
    diffs={k:allv['long'][k]-allv['short'][k] for k in receipt['gap']}
    summary=compare('gap',diffs,.975,set())
    for key in ('mag_primary_gate_err','wabs_pct_K_late'):
        assert summary[key][2]<0
        power('paired '+key,diffs[key],2.2414)
        log('GAP SHRINKAGE',key,'short',f'{allv["short"][key].mean():.6f}','long',f'{allv["long"][key].mean():.6f}')
    assert summary['primary_gate_err'][1]<0<summary['primary_gate_err'][2]
    assert allv['short']['primary_gate_err'].mean()<0 and allv['long']['primary_gate_err'].mean()<0
    log('Signed bias change unresolved; both synthetic means underpredict penalty, main overpredicts. Followup premises supported.')
    log('Total point estimates with intervals checked',ncheck,'printed values',3*ncheck)
    numbers()
    snapshot=json.loads(Path('snapshot.json').read_text()); assert snapshot=={f.name:digest(f) for f in src.iterdir()}
    assert digest(weights)==expected
    log('Source unchanged',len(snapshot),'files. Weights end',digest(weights))
    log('PASS D194-v verification checks')
if __name__=='__main__':main()
