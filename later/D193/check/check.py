"""Receipt and independent estimator checks. Run with dpy only, after replay.py."""
import sys
sys.dont_write_bytecode=True
import re,json,csv,math,hashlib,importlib.util
from collections import Counter,defaultdict
from pathlib import Path
import torch as t
t.set_num_threads(1);t.set_default_dtype(t.float64);t.set_grad_enabled(False)
base=Path('../20261227-burn-D193')
source=(base/'output.txt').read_text(); rec=source.splitlines()
replay=Path('replay.txt').read_text();assert 'REPLAY PASS' in replay
out=Path('output.txt').open('w');out.write(replay)
def log(*args):print(*args,file=out,flush=True)
def sha(b):return hashlib.sha256(b).hexdigest()
def found(text):
    assert text in source, text
    log(text)
def same(x,y):assert abs(x-y)<1e-11,(x,y)
log('\nD193-v: source chronology, artifact and receipt checks')
pr=(base/'PREREG.md').read_bytes(); orig=pr.split(b'### 2026-12-27, pre-load')[0].rstrip(b'\n')
versions=[sha(orig+b'\n'*i) for i in range(3)]
origsha=next(x for x in versions if x in pr.decode())
log('Initial registration digest reproduced from prefix:',origsha)
log('NumPy installed in dpy environment?',importlib.util.find_spec('numpy') is not None)
block=source.split('\nPOST HOC descriptive')[0]
assert sha(block.encode()) in source and sha(block.encode()) in (base/'POSTHOC.md').read_text()
log('Pre-addendum output digest matches POSTHOC and final output',sha(block.encode()))
for p in sorted(base.iterdir()):
    assert 'source '+p.name+' '+sha(p.read_bytes()) in replay
    log('mtime_ns',p.name,p.stat().st_mtime_ns)
mtime=lambda f:(base/f).stat().st_mtime_ns
log('Chronology checks: design -> final registration -> script -> saved trace -> addendum -> conditioning -> final output -> brief',
    mtime('design.py')<mtime('PREREG.md')<mtime('analyze.py')<mtime('trace.tsv')<mtime('POSTHOC.md')<mtime('conditioning.py')<mtime('output.txt')<mtime('brief.md'))
brief=(base/'brief.md').read_text(); index=(base/'index_line.txt').read_text()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
assert re.findall('^## (.*)$',brief,re.M)==['Verified','What it means','Open questions'] and len(index.splitlines())==1
follow=json.loads((base/'followups.json').read_text())
assert len(follow)<=2 and all(set(item)=={'title','goal'} and all(isinstance(x,str) and x.strip() for x in item.values()) for item in follow)
log('Follow-up proposals checked',len(follow),[x['title'] for x in follow])
prev=(Path('../20261225-burn-D76')/'output.txt').read_text()
beta=float(re.search(r'^log1p_distinct_followers\s+([-.0-9]+)',prev,re.M).group(1))
found('Scale only: D76 output.txt log1p_distinct_followers %s one vs two unclipped term %+.4f pp'%(beta,beta*100*math.log(2/3)))
assert json.loads(Path('../20261227-burn-D124-v/VERDICT.json').read_text())['verdict']=='PASS'
assert 'D193' in source and 'D124' in source and 'D76' in source
with (base/'trace.tsv').open(newline='') as f:
    full=list(csv.DictReader(f,delimiter='\t'))
for r in full:
    r['prefix_json']=json.loads(r['prefix_json'])
    for k in ('p','q','gap','seed','cell_n','primary','third'):r[k]=int(r[k])
    for k in list(r)[12:]:r[k]=float(r[k])

def cells(rows,keys,cut):
    pool=defaultdict(list)
    for r in rows:pool[tuple(r[k] for k in keys)].append(r)
    return [pool[k] for k in sorted(pool) if len(pool[k])>=cut]
key=['X','gap']; groups=cells(full,key,12)
kept=[r for r in full if r['primary']]
assert sorted(r['seed'] for r in kept)==sorted(r['seed'] for group in groups for r in group)
N=len(kept)
count=Counter(r['X'] for r in kept); nsets=len(groups)
found(f'unique prefixes {len(set(r["prefix_json"] for r in full))} unique cues {len(set(r["X"] for r in full))}')
found(f'cells before support cut {len(cells(full,key,1))} primary cells {nsets} primary stops {N} primary excluded {len(full)-N}')
found(f'primary N {N} n_strata {len(groups)} cues {len(count)} distinct prefixes {len(set(r["prefix_json"] for r in kept))} cell size range {min(map(len,groups))} {max(map(len,groups))}')
found('cue counts '+str(dict(count.most_common())))
found('gap counts '+str(dict(sorted(Counter(r['gap'] for r in kept).items()))))
found('q range %d %d third range %d %d'%(min(r['q'] for r in kept),max(r['q'] for r in kept),min(r['third'] for r in kept),max(r['third'] for r in kept)))
x=kept[0]; assert x['prefix_json'].endswith('又是我') and x['X']+x['A']=='我不' and x['B']=='的'
first=json.loads(next(line.split('scores) ')[1] for line in rec if line.startswith('First retained prefix')))
assert {**{k:v for k,v in x.items() if k!='prefix_json'},'text':x['prefix_json']}==first
log('Example',json.dumps(first,ensure_ascii=False))
found('ON/VOC/SHUF/SWAP early, late AA/AB/BB/BA, first retained in % '+' '.join(f'{k}={100*x[k]:.4f}' for k in ['on','voc','shuf','swap','AA','AB','BB','BA']))
assert all(r['third']-r['q']==12 for r in full)
found('fresh bare ~ temperature 0.85 seeds from 193270001 target 6144 limit 12288')
found('stop q=12..40 first eligible Han second hit, A Han gap=6..20. bridge 清霜照舊橋寒燈隨舟遠 reverse halves 寒燈隨舟遠清霜照舊橋 bridge length 10 second gap 12')
found('Design: at SD=0.15 n=4096 detection size %.7f, SD=0.05 %.7f'%(2.802*.15/64,2.802*.05/64))

# Independent statistics: combine explicit normalized per-seed weights, not ratios of
# estimated moments. Match random streams, including original cell and row order.
P='on voc shuf swap shuf2 uniform'.split()
plain=P+'H g2 slot copyA D mirror Dstar absD absDstar flip shuf_tv swap_tv'.split()
Y='H D AA AB H4 Hrev Hsham noP noQ noPQ old recent g2 slot copyA'.split()
B=3000; R=1999
br=t.Generator().manual_seed(1932001); prng=t.Generator().manual_seed(1932002)
res=defaultdict(lambda:t.zeros(B+1)); ess=Counter(); null=t.zeros(R)
checks=defaultdict(float); per_cue=defaultdict(Counter)
def checkdiff(name,vec):
    z=float(vec.abs().max());assert z<1.e-12,(name,z);checks[name]=max(z,checks[name])
def normalized(m):return m/m.sum(1,keepdim=True)
for block in groups:
    n=len(block); frac=n/N
    a={k:t.tensor([r[k] for r in block]) for k in set(plain+Y+['BB','BA'])}
    a['H']=(a['AA']+a['AB'])/2
    a['D']=a['AA']-a['AB']; a['mirror']=a['BB']-a['BA']
    a['Dstar']=(a['AA']+a['BB']-a['AB']-a['BA'])/2
    a['H4']=(a['AA']+a['BB']+a['AB']+a['BA'])/4
    ix=t.randint(n,(B,n),generator=br)+n*t.arange(B)[:,None]
    mult=t.bincount(ix.flatten(),minlength=n*B).reshape(B,n)
    w=t.vstack((t.ones(n),mult))/n
    summary={name:w@a[name] for name in plain}
    den=summary['on']*(1-summary['on'])
    def normweights(u):return normalized(w*u),normalized(w*(1-u))
    h=a['H']
    const=normweights(t.full_like(h,a['on'].mean().item()))
    checkdiff('constant selection',(const[0]-const[1])@h)
    for k in P:
        pos,neg=normweights(a[k]); diff=pos-neg
        for tag,weights in [('match',pos),('other',neg)]:
            checkdiff('normalized weights',weights.sum(-1)-1)
            ess[k,tag]+=float(((weights[0]*frac)**2).sum())
        summary['M_'+k]=pos@h; summary['N_'+k]=neg@h;summary['S_'+k]=diff@h
        summary['K_'+k]=(w*(a[k]-summary[k][:,None]))@h/den
        if k=='on':
            for y in Y:
                summary['L_'+y]=diff@a[y]
                if y in ('D','AA','AB'):
                    summary['M_'+y]=pos@a[y];summary['N_'+y]=neg@a[y]
            summary['T']=pos@a['AA']-neg@a['AB']
            summary['W']=((pos+neg)/2)@a['D']
            perms=t.rand((R,n),generator=prng).argsort(dim=1)
            null+=frac*(h[perms]@diff[0])
    for k in ['shuf','voc','swap']:summary['on_minus_'+k]=summary['S_on']-summary['S_'+k]
    for k in ['shuf','voc']:summary['match_gain_'+k]=w@(a['on']-a[k])
    summary['K_route']=(w*(a['on']-a['swap']-(w@(a['on']-a['swap']))[:,None]))@h/den
    summary['K_rest']=summary['K_swap']-summary['K_shuf']
    for k,z in [('main_minus_sham','L_Hsham'),('drop_p_cost','L_noP'),('drop_q_cost','L_noQ'),('S_minus_D','D'),('S_minus_Dstar','Dstar'),('S_minus_W','W')]:summary[k]=summary['S_on']-summary[z]
    checkdiff('T-S-W',summary['T']-summary['S_on']-summary['W'])
    checkdiff('K route',summary['K_route']+summary['K_rest']+summary['K_shuf']-summary['S_on'])
    checkdiff('mean of branch contrasts',.5*(summary['L_AA']+summary['L_AB'])-summary['S_on'])
    checkdiff('injected agreement', w@((a['AA']+.01-a['AB']+a['BB']+.01-a['BA'])/2)-summary['Dstar']-.01)
    for k,v in summary.items():res[k]+=frac*v
    cue=block[0]['X']
    for k in ('W','T','Dstar','S_on','on_minus_voc','on_minus_shuf'):per_cue[cue][k]+=frac*summary[k][0].item()
for k in P:found('ESS %-8s match %.2f other %.2f'%(k,1/ess[k,'match'],1/ess[k,'other']))
log('Independent estimator max abs identity errors',dict(checks))
assert min(1/ess['on',u] for u in ['match','other'])>=500 and N>=2048
q=t.tensor([.025,.975]);pv=(1+int((null>=res['S_on'][0]).sum()))/(R+1)
quant=t.quantile(100*null,q)
found('permutation within cells R=%d S_on null mean %+.4f pp central95 [%+.4f, %+.4f] pp one-sided p=%.5f'%(R,100*null.mean(),quant[0],quant[1],pv))
found('bootstrap R=3000 seed=1932001; null seed=1932002; MDE=2.802 SD.')
statlines={s.split()[0]:s for s in rec if ' SD ' in s and ' MDE ' in s}
assert set(statlines)==set(res),set(statlines)^set(res)
ci={}
for k,line in statlines.items():
    z=res[k]*100
    lo,hi=ci[k]=t.quantile(z[1:],q).tolist(); sd=t.std(z[1:]).item()
    calc=f'{k:20s} {z[0]:+.4f} [{lo:+.4f}, {hi:+.4f}] SD {sd:.4f} MDE {sd*2.802:.4f}'
    assert calc==line,(calc,line)
    log(calc)
log('Checked primary rows',len(res),'point / 95% bounds / SD / MDE values',len(res)*5)
thresholds={'S_on':1,'on_minus_voc':0,'on_minus_shuf':0,'K_route':0}
gates={k:('pass' if ci[k][0]>v else 'fail' if ci[k][1]<v else 'uncertain') for k,v in thresholds.items()}
result='REFUTED' if 'fail' in gates.values() else ('SUPPORTED' if set(gates.values())=={'pass'} and pv<.05 else 'UNRESOLVED')
assert min(ci['T'][0],ci['S_on'][0])>0 and max(abs(v) for k in ('W','Dstar') for v in ci[k])<1
assert ci['S_minus_W'][0]>0 and ci['W'][0]>0 and ci['Dstar'][0]>0
log('material gates',gates,'permutation p<0.05',pv<.05)
found(f'VERDICTS material targeting: {result} ; selection suffices at 1 pp: SUPPORTED')

# Separate scalar path for the descriptive subset checks; use centered covariance.
def mean(c,k):return math.fsum(r[k] for r in c)/len(c)
def centered(c,k):
    u=mean(c,k);h=mean(c,'H')
    return math.fsum((r[k]-u)*(r['H']-h) for r in c)/len(c)
def var(c,k):
    u=mean(c,k);return u*(1-u)
def scalars(groups):
    nt=sum(map(len,groups)); y=Counter()
    for c in groups:
        w=len(c)*100/nt
        for k in ('on','voc','shuf'):y['S_'+k]+=w*centered(c,k)/var(c,k)
        y['K_route']+=w*(centered(c,'on')-centered(c,'swap'))/var(c,'on')
        for k in ['D','Dstar']:y[k]+=w*mean(c,k)
        y['T']+=w*(sum(r['AA']*r['on'] for r in c)/sum(r['on'] for r in c)-sum(r['AB']*(1-r['on']) for r in c)/sum(1-r['on'] for r in c))
    y['W']=y['T']-y['S_on'];return y
for fields in [[],key+['A'],key+['q'],key+['q','A']]:
    cut=4 if fields else 1
    fine=cells(kept,fields,cut);sub=[r for c in fine for r in c]; y=scalars(fine)
    found('cells %s min_n %s count %s N %s '%('+'.join(fields) or 'pooled',cut,len(fine),len(sub))+' '.join(f'{k}={y[k]:+.4f}' for k in 'S_on S_voc S_shuf K_route D Dstar T W'.split()))
    if len(fields)==3:
        tag=fields[-1];coarse=cells(sub,key,1); z=scalars(coarse)
        multi=sum(len(c) for c in coarse if len(set(x[tag] for x in c))>1)
        found(f'add {tag}: N={len(sub)} outer cells={len(coarse)} inner cells={len(fine)} seeds in outer cells with multiple inner groups={multi}')
        for k in ('S_on','S_voc','S_shuf'):found(f'{k} same support: cue+gap {z[k]:+.4f} vs cue+gap+{tag} {y[k]:+.4f}')
        within=sum(len(f)*centered(f,'on')/var(c,'on') for c in coarse for f in cells(c,[tag],1))*100/len(sub)
        found(f'S_on covariance split, fixed cue+gap denominators: within {tag} {within:+.4f}, between {tag} {z["S_on"]-within:+.4f}, sum {z["S_on"]:+.4f}')
# Line-specific provenance: restrict each token to the corresponding source receipt(s),
# then compare actual positions and units by hand. A literal substring match alone is weak.
links={2:[1],4:[1],10:[59,102,103],16:[26],18:[35],20:[39,57,58,59],21:[40,82,83,84],22:[41,86,87,88],24:[6],26:[7,13,15,21,22,33,36,118],30:[49,50,51,52,54],32:[102,103],36:[104,105,116],38:[72,73,74,75,80,107],40:[119,169,170],42:[123,124],44:[144]}
for fname,data,restriction in [('brief.md',brief,links),('index_line.txt',index,{1:[1,21,51,59,84,88,102,103]})]:
    total=0
    for i,line in enumerate(data.splitlines(),1):
        nums=re.findall(r'D\d+|[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?',line)
        if not nums:continue
        src=restriction[i]; tokens=' '.join(rec[j-1] for j in src)
        assert all(n in tokens for n in nums),(i,nums,src)
        log(fname,'line',i,'<- source output lines',src,' '.join(nums));total+=len(nums)
    log(fname,'numeric references',total,'missing 0')
# Stress check after the primary replay. Not a replacement for the registered support.
log('Post-hoc verifier sensitivity: delete one supported cue (range of point values in pp)')
for k in next(iter(per_cue.values())):
    loo={cue:100*(res[k][0].item()-d[k])/(1-count[cue]/N) for cue,d in per_cue.items()}
    log(k,f'{min(loo.values()):+.4f} to {max(loo.values()):+.4f}')
weight=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors');h=sha(weight.read_bytes());assert 'weights after '+h in replay
log('stock SHA256 after stats',h)
log('CHECK PASS: all registered decisions reproduced; original output checked with source, model replay and separate statistics code.')
out.close(); print('CHECK PASS',len(res),'primary rows,',len(full),'trace rows; gates',gates,'material:',result,'sufficiency: SUPPORTED')
