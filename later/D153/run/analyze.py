"""D153: run from this directory with dispatcher/dpy analyze.py.
Raw receipts include one row per poem (or non-reused poem pair), all log contrasts unrounded.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import collections, csv, datetime, hashlib, json, math, os, random, time, traceback
from dataclasses import dataclass, replace
import torch
from reader import Reader, BREAKS, generation_gate, stock_poems

HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
sys.path.insert(0,str(HERE.parents[1]/'tools'))
from common import load, WDIR
WFILE = Path(WDIR)/'model.safetensors'
HIST = HERE.parent/'20261225-burn-D15-repl.cut1'
EXPECTED = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
PLAN = '9628b7eaee83bf074acef4871df5e80cc5431996262ea5c295f039fa3bc3b1cd'
OLD_HASH = {'fresh.txt':'13cb86a4ccc3c4dd38afef5c9a90b5dc583bd135da1d57d5a19b11b3d1f829d0',
            'donor_slots.tsv':'0a230a73d56f009fa531021eeea4edcbfa40478cd71fda31eb40de799d8eb401',
            'output.txt':'a2120329ff3752a298d2ab3049bca3286a30cbe96cee4b3e8a27094b243010d2'}
EXCLUDE = '了呢啊呀嗎吧啦嘛也兮的著過麼兒二耳而'
N = 1536
BASE = 1530867001
BANK = 1530870001
OLD = 615150001
RNG = 1530862001
ROOT_DONOR = 1530861001
MODES = ('full','off','cut','retag')
START = time.monotonic()

def log(*xs):
    text = ' '.join(str(x) for x in xs)
    print(text,flush=True)
    with open('output.txt','a',encoding='utf8') as f:
        print(text,file=f)

def sha(file): return hashlib.sha256(Path(file).read_bytes()).hexdigest()

def seal(where):
    w, r = sha(WFILE), sha('PREREG.md')
    log(where,datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
        'weights sha256',w,'PREREG sha256',r, 'elapsed_s',round(time.monotonic()-START,2))
    assert w==EXPECTED and r==PLAN

def save(file, rows):
    with open(file,'w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(rows)
    log('table',file,'rows',len(rows),'sha256',sha(file))

def han(ch): return '\u4e00'<=ch<='\u9fff'

def ends(page):
    prev = None; last = None
    for j, ch in enumerate(page):
        if han(ch): last = j
        elif ch in BREAKS:
            if last is not None:
                yield prev,last
                prev = last
            last = None
            if ch == '~': prev = None

def principal(page):
    return next(((i,j) for i,j in ends(page) if i is not None and page[i] not in EXCLUDE and page[j+1] in BREAKS),None)

@dataclass(frozen=True)
class Site:
    seed: int
    pref: str
    i: int
    donors: tuple
    left: tuple
    right: tuple
    @property
    def candidates(self): return self.left+self.right
    @property
    def lag(self): return len(self.pref)-self.i
    @property
    def cue(self): return self.pref[self.i]
    @property
    def follower(self): return self.pref[self.i+1]
    @property
    def direct(self): return self.follower in BREAKS
    @property
    def sign(self): return next(ch for ch in self.pref[self.i+1:] if ch in BREAKS)

class Families:
    def __init__(self,m):
        self.m = m
        self.row = (m.W['descriptors'][96:115].argmax(0)+96).tolist()
        self.pot = [k for k,ch in enumerate(m.vocab) if han(ch) and ch not in EXCLUDE]
        self.members = {r:[x for x in self.pot if self.row[x]==r] for r in range(96,115)}
        log('Families: argmax input rows 96-114; exclude',EXCLUDE,'Han eligible',len(self.pot),
            'by row',*[f'{k}:{len(v)}' for k,v in self.members.items()])

    def draw(self, generator, seed, pref, i, strict):
        seen = set(self.m.encode(pref))
        skipped = self.row[self.m.id[pref[i]]]
        pool = [x for x in self.pot if self.row[x]!=skipped and (not strict or x not in seen)]
        for _ in range(10000):
            a,b = generator.sample(pool,2)
            if self.row[a]==self.row[b]: continue
            A,B = [tuple(x for x in self.members[self.row[d]] if x not in seen and x!=d) for d in (a,b)]
            if A and B:
                assert not set(A+B).intersection(seen|{a,b}) and not set(A).intersection(B)
                return Site(seed,pref,i,(a,b),A,B)
        raise ValueError('no legal donor')

    def metadata(self,s):
        a,b = s.donors
        return dict(seed=s.seed,previous_index=s.i,endpoint_index=len(s.pref),previous=s.cue,
                    donor_A=self.m.vocab[a],donor_B=self.m.vocab[b],row_A=self.row[a],row_B=self.row[b],
                    n_A=len(s.left),n_B=len(s.right),lag=s.lag,follower=s.follower.replace('\n','⏎'),
                    seen_donor=int(any(x in s.pref for x in self.m.decode(s.donors))),
                    members_A=self.m.decode(s.left),members_B=self.m.decode(s.right))

# Log ratios are always positive probabilities contrasted within site, never ratios of aggregate totals.
def contrast(M):
    L=M.log()
    x=.5*(L[...,0,0]+L[...,1,1]-L[...,0,1]-L[...,1,0])
    return float(x) if x.ndim==0 else x

def mass(x,k): return torch.stack([x[:,:k].sum(1),x[:,k:].sum(1)],dim=-1)

def simple(data, k):
    p = data['p']; q = data['full']
    M = mass(p*q,k)
    J,T = contrast(M),contrast(mass(p,k))
    return dict(zip(('joint_AA','joint_AB','joint_BA','joint_BB'),M.flatten().tolist())) | dict(J=J,T=T,R=J-T)

def fixed(data,k,weights=None):
    p = data['p']
    if weights is None: weights = torch.sqrt(p[0]*p[1])
    # Equal family influence. Dividing both rows by each column's weight sum cancels in D.
    W = weights[None,:]
    result = simple(data,k)
    for mode in MODES:
        suffix = '' if mode=='full' else '_'+mode
        q = data[mode]
        result['F'+suffix] = contrast(mass(W*q,k))
        result['exact'+suffix] = contrast(mass(W*data['exact_'+mode],k))
        if suffix: result['R'+suffix] = contrast(mass(p*q,k))-result['T']
    def score(name):
        diff = data[name][0]-data[name][1]
        return float((diff[:k]@weights[:k]/weights[:k].sum()-diff[k:]@weights[k:]/weights[k:].sum())/2)
    result['score'] = score('raw')
    result['predecessor'] = score('shifted')
    result['other_half'] = result['score']-result['predecessor']
    result['equal'] = contrast(mass(data['full'],k))
    f=result['F']
    result.update(mix=result['R']-f, fixed_half=f-0.5*result['R'], loss=f-result['F_cut'],
                  off_loss=f-result['F_off'], value=f-result['F_retag'],
                  off_test=result['F_off']-.5*f, cut_test=result['F_cut']-.5*f)
    return result


def estimate(arr):
    assert torch.isfinite(arr).all() and len(arr)>1
    mu=float(arr.mean()); se=float(arr.std(correction=1))/math.sqrt(len(arr))
    return (mu,mu-1.96*se,mu+1.96*se)

def series(rows,name): return torch.tensor([r[name] for r in rows], dtype=torch.float64)

def show(tag,rows,keys):
    out = {}
    for name in keys.split():
        v = series(rows,name); out[name] = x = estimate(v)
        ratio,lo,hi = map(math.exp,x)
        log(f'{tag} {name} n={len(v)} log={x[0]:+.8f} [{x[1]:+.8f}, {x[2]:+.8f}] factor={ratio:.6f} 95% CI [{lo:.6f}, {hi:.6f}] positive={int((v>0).sum())}/{len(v)} MDE80_log={(x[2]-x[0])*2.8/1.96:.6f}')
    return out


def anchor(m, fam, reader):
    log('PHASE 1 D15-repl Control B only | runs/'+HIST.name,'historical appendix exploratory; not the later D15-repl probe')
    for name,val in OLD_HASH.items():
        log('source',name,'sha256',sha(HIST/name)); assert sha(HIST/name)==val
    with (HIST/'donor_slots.tsv').open(encoding='utf8') as f:
        raw = list(csv.DictReader(f,delimiter='\t'))
    archived = []
    for row in raw:
        j,t = map(float,[row['delta_joint'],row['delta_token']])
        archived.append(dict(J=j,T=t,R=j-t))
    assert len(archived)==1024
    def check(tag,rows):
        obs=show(tag,rows,'J T R')
        values=[f'{math.exp(obs[x][0]):.6f}' for x in ('J','T','R')]
        assert values==['1.018333','1.008232','1.010019'], values
        assert all(x in (HIST/'output.txt').read_text() for x in values)
        return obs['R'][0]
    old_r=check('archived',archived)
    n=int(raw[-1]['seed'])-OLD+1
    texts = (HIST/'fresh.txt').read_text(encoding='utf8').splitlines()[:n]
    pages=stock_poems(m,n,OLD,log)
    assert [p.replace('\n','⏎') for p in pages]==texts
    log('archive prefix corpus byte comparison PASS',n,'texts')
    g=random.Random(615159600); rows=[]; worst=0.; mass_err=0.
    for seed,p in enumerate(pages,OLD):
        loc=principal(p)
        if not loc: continue
        i,j=loc
        s=fam.draw(g,seed,p[:j],i,False)
        info=fam.metadata(s); z=len(rows); ref=raw[z]
        for key in list(info)[:10]: assert str(info[key])==ref[key],(key,z,info,ref)
        data=reader.read(s,s.sign,z%128==0)
        rec=simple(data,len(s.left))
        mass_err=max(mass_err,*(abs(rec[key]-float(ref[key])) for key in rec if key.startswith('joint_')))
        worst=max(worst,abs(rec['J']-float(ref['delta_joint'])),abs(rec['T']-float(ref['delta_token'])))
        rows.append(info|rec)
    assert len(rows)==len(raw) and max(worst,mass_err)<1e-9
    check('replayed',rows)
    log('ANCHOR PASS exact slots, donors, families, sizes',len(rows),'seen donor',sum(r['seen_donor'] for r in rows),
        f'max_mass_error={mass_err:.3g} max_log_effect_error={worst:.3g}')
    log('reader vs stock anchor gates, max_abs',json.dumps(reader.err,sort_keys=True))
    save('anchor.tsv',rows)
    return old_r


def label_control(data,k,g):
    p=data['p']; w=torch.sqrt(p[0]*p[1]); n=p.shape[1]
    # Random subsets of exactly k candidates for A; complementary B. Independent every page.
    pick=torch.rand((199,n), generator=g, dtype=torch.float64).topk(k,dim=1,sorted=False).indices
    G=torch.zeros((199,n),dtype=torch.float64).scatter_(1,pick,1.)
    def permuted(q):
        x=(q*w).T
        return contrast(torch.stack([G@x,(1-G)@x],-1))
    F=permuted(data['full']); cut=permuted(data['cut'])
    return torch.stack([F,F-cut])


def injection(data,k,actual):
    p=data['p'].clone()
    extra=torch.stack([p[0,:k].sum(),p[1,k:].sum()])*.01
    p[0,:k]*=1.01; p[1,k:]*=1.01
    p/=1+extra[:,None]
    planted=simple({'p':p,'full':data['full']},k)
    return max(abs(planted[name]-actual[name]-(0 if name=='R' else math.log(1.01))) for name in ('T','J','R'))


def control_pool(pages, requested):
    # Store only sites matching at least one (lag, original cue). Prefix position is a tie-breaker.
    by_pair=collections.defaultdict(list)
    lags=collections.defaultdict(set)
    for s,_ in requested: lags[s.cue].add(s.lag)
    all_lags=sorted(set.union(*lags.values()))
    for seed,p in enumerate(pages,BANK):
        for _,k in ends(p):
            if p[k+1] not in BREAKS: continue
            for lag in all_lags:
                h=k-lag
                if h<1: break
                if lag in lags.get(p[h],()) and han(p[h+1]) and '~' not in p[h:k]:
                    by_pair[lag,p[h]].append((seed,k))
    return by_pair


def matched(reader,fam,requested,pages):
    pool=control_pool(pages,requested); used=set(); rows=[]; skipped=collections.Counter()
    for s,full in requested:
        donors=fam.m.decode(s.donors)
        choices=pool[s.lag,s.cue]
        best=None
        for seed,k in choices:
            if seed in used: continue
            key=(abs(k-len(s.pref)),seed,k)
            if best is not None and key>=best: continue
            pref=pages[seed-BANK][:k]
            if any(c in pref for c in donors): continue
            seen=set(fam.m.encode(pref))
            a,b = [tuple(w for w in xs if w not in seen) for xs in (s.left,s.right)]
            if not a or not b: continue
            best=key
            mate=Site(seed,pref,k-s.lag,s.donors,a,b)
        if best is None:
            skipped['no_lag_cue' if not choices else 'used_or_ineligible']+=1
            continue
        used.add(mate.seed)
        end=replace(s,left=mate.left,right=mate.right)
        assert end.lag==mate.lag and end.cue==mate.cue and end.direct and not mate.direct and han(mate.follower)
        assert not set(fam.m.decode(mate.candidates+mate.donors)).intersection(end.pref+mate.pref)
        # Restrict the original rows; candidate sets were never allowed to affect one another.
        pos=[s.candidates.index(w) for w in end.candidates]
        data={name:xx[:,pos] for name,xx in full.items()}
        other=reader.read(mate,end.sign,len(rows)%128==0)
        if len(rows)%256==0:
            rerun=reader.read(end,end.sign,True)
            assert max(float(torch.abs(data[k]-v).max()) for k,v in rerun.items())<1e-9
        # Use common token mix in both contexts, before any pointer cuts.
        weights=torch.vstack([data['p'],other['p']]).log().mean(0).exp()
        e=fixed(data,len(end.left),weights); u=fixed(other,len(end.left),weights)
        rec = fam.metadata(end) | dict(control=mate.seed,h=mate.i,k=len(mate.pref),nonbreak=mate.follower,
                                      position_gap=best[0],pointer_lag=mate.lag-1)
        for letter,res in [('end',e),('nonfinal',u)]:
            rec.update({letter+'_'+name:v for name,v in res.items()})
        rec.update(diff_loss=e['loss']-u['loss'],diff_F=e['F']-u['F'],end_value_gain=e['value'],
                   nonfinal_value_gain=-u['value'],diff_cut=e['F_cut']-u['F_cut'],diff_off=e['F_off']-u['F_off'])
        rows.append(rec)
    assert len(used)==len(rows)==len(set(r['seed'] for r in rows)) and not used.intersection(r['seed'] for r in rows)
    log('exact matching kept',f'{len(rows)}/{len(requested)}',f'{len(rows)/len(requested):.2%}','discarded',dict(skipped),'control poems used once',len(used))
    if rows:
        log('balance means: end j %.3f control k %.3f abs gap %.3f median gap %.3f pointer lag both %.3f; equal positions %s; original cue varieties %s'%(
            series(rows,'endpoint_index').mean(),series(rows,'k').mean(),series(rows,'position_gap').mean(),
            torch.quantile(series(rows,'position_gap'),.5),series(rows,'pointer_lag').mean(),int((series(rows,'position_gap')==0).sum()),len(set(r['previous'] for r in rows))))
        save('pairs.tsv',rows)
    return rows


def bootstrap(tag,rows,keys,seed):
    g=torch.Generator().manual_seed(seed)
    arr=torch.stack([series(rows,name) for name in keys.split()],dim=1)
    # Small chunks keep the complete-unit bootstrap cheap in memory.
    avgs=torch.vstack([arr[torch.randint(len(arr),(50,len(arr)),generator=g)].mean(1) for _ in range(40)])
    log(tag,'paired bootstrap draws',len(avgs),'seed',seed)
    for name,(lo,hi) in zip(keys.split(),torch.quantile(avgs,arr.new_tensor([.025,.975]),dim=0).T):
        log(f'bootstrap {tag} {name} 95% log limits [{lo:+.8f}, {hi:+.8f}] factor [{math.exp(lo):.6f}, {math.exp(hi):.6f}]')


def calibrate(direct,shuffled,maxplant):
    assert maxplant<1e-9
    log(f'positive control token multiplier 1.01 renormalized; max error T/J shift and R invariance {maxplant:.3g}')
    null=shuffled/len(direct)
    p={}
    for label,values in zip(('F','loss'),null):
        obs=series(direct,label).mean()
        p[label]=(1+int((values>=obs).sum()))/(1+len(values))
        log(f'shuffled {label} 199 family re-deals log [min {min(values):+.8f}, max {max(values):+.8f}], mean {values.mean():+.8f}; factor range [{math.exp(values.min()):.6f}, {math.exp(values.max()):.6f}] vs {math.exp(obs):.6f}; p={p[label]:.3f}')
    save('label_null.tsv',[dict(deal=j+1,F=a,loss=b) for j,(a,b) in enumerate(null.T.tolist())])
    g=torch.Generator().manual_seed(RNG+1)
    v=series(direct,'F'); signs=2*torch.randint(2,(500,len(v)),generator=g)-1
    tests=v*signs
    lo=tests.mean(1)-1.96*tests.std(1,correction=1)/math.sqrt(len(v))
    fp=int((lo>0).sum()); power=int((lo+math.log(1.01)>0).sum())
    log('500 sign-flip tests lower bound >0: null',f'{fp}/500','synthetic F x1.01',f'{power}/500', 'target <=10% / >=80%')
    return p,(fp<=50 and power>=400)


def assess(literal,strict,direct,pairs,p,power,old_r):
    log('J joint, T token, R=J-T; F fixed, equal unweighted, exact prior sign; mix=R-F. Scores raw logit contrasts. Each CI mean ±1.96 SE; factors exp of log contrasts. 1=no change.')
    a=show('literal',literal,'J T R')
    b=show('strict',strict,'J T R')
    l,u=old_r-.005,old_r+.005
    log(f'A reference log ±0.005 bounds [{l:+.8f}, {u:+.8f}] factors [{math.exp(l):.6f}, {math.exp(u):.6f}]')
    passes_A=all(min(z[v][1] for v in ('J','T','R'))>0 and z['R'][1]>l and z['R'][2]<u for z in (a,b))
    d=show('direct',direct,'T J R F mix equal F_off F_cut F_retag R_off R_cut R_retag exact exact_off exact_cut exact_retag score predecessor other_half loss off_loss value fixed_half off_test cut_test')
    for name in ('F_off','F_cut','F_retag'):
        log(f'direct {name} share of mean net F removed {(1-d[name][0]/d["F"][0]):.3%}')
    log(f'direct fixed/raw net log share {d["F"][0]/d["R"][0]:.3%}')
    passes_B=d['F'][1]>0 and d['fixed_half'][1]>0 and p['F']<=.01 and power
    passes_C=d['off_test'][2]<0 and d['cut_test'][2]<0 and p['loss']<=.01
    bootstrap('strict',strict,'J T R',RNG+2)
    bootstrap('direct',direct,'F loss fixed_half off_test cut_test',RNG+3)
    passes_D=False
    excluded=d['F'][2]<=0 or d['loss'][2]<=0
    if len(pairs)>1:
        y=show('matched',pairs,'end_F end_F_cut end_F_off end_F_retag nonfinal_F nonfinal_F_cut nonfinal_F_off nonfinal_F_retag end_loss nonfinal_loss diff_loss diff_F diff_cut diff_off end_value_gain nonfinal_value_gain end_score end_predecessor end_other_half nonfinal_score nonfinal_predecessor nonfinal_other_half end_exact nonfinal_exact nonfinal_exact_retag')
        passes_D=len(pairs)>=512 and all(y[name][1]>0 for name in ('diff_loss','end_value_gain','nonfinal_value_gain','end_score','nonfinal_score'))
        excluded = excluded or y['diff_loss'][2]<=0
        bootstrap('pairs',pairs,'diff_loss end_value_gain nonfinal_value_gain end_score nonfinal_score',RNG+4)
    flags=[bool(v) for v in [passes_A,passes_B,passes_C,passes_D]]
    log('A replicate',flags[0],'B fixed >half, shuffle p<=0.01, calibration',flags[1], 'C off & cut >half, loss shuffle p<=0.01',flags[2], 'D exact-lag natural pairs >=512, deletion, values, scores',flags[3])
    result='SUPPORTED' if all(flags) else ('REFUTED' if excluded else ('INCONCLUSIVE' if not power and not passes_A else 'PARTIALLY SUPPORTED'))
    log('D153 VERDICT',result,f'{sum(flags)}/4')


def fresh(m,fam,reader,old_r):
    log('PHASE 2 independent fresh stock generation and controls')
    sd=.00133*math.sqrt(1024)/1.96
    log(f'planning: historical approx half-width 0.00133 -> log SD {sd:.6f} -> projected MDE80 1536={2.8*sd/math.sqrt(N):.6f}, conservative 2xSD at 512={2*2.8*sd/math.sqrt(512):.6f}')
    pages=stock_poems(m,2048,BASE,log)
    bank=stock_poems(m,N,BANK,log)
    for filename,items in [('fresh.txt',pages),('bank.txt',bank)]:
        Path(filename).write_text(''.join(p.replace('\n','⏎')+'\n' for p in items),encoding='utf8')
        log(filename,sha(filename))
    g=random.Random(ROOT_DONOR); g2=random.Random(ROOT_DONOR+1); control=torch.Generator().manual_seed(RNG)
    log('donor seeds',ROOT_DONOR,ROOT_DONOR+1,'null RNG start',RNG)
    literal=[]; strict=[];direct=[];requested=[]
    shuffled=torch.zeros((2,199),dtype=torch.float64); maxplant=0.; redraw=0
    for seed,p in enumerate(pages,BASE):
        loc=principal(p)
        if not loc: continue
        i,j=loc
        s=fam.draw(g,seed,p[:j],i,False)
        verify=(len(literal)%128==0)
        data=reader.read(s,s.sign,verify)
        meta=fam.metadata(s)
        literal.append(meta|simple(data,len(s.left)))
        if meta['seen_donor']:
            s=fam.draw(g2,seed,p[:j],i,True)
            data=reader.read(s,s.sign,redraw==0)
            meta=fam.metadata(s);redraw+=1
        assert not meta['seen_donor']
        k=len(s.left)
        rec=meta|simple(data,k)
        strict.append(rec)
        if s.direct:
            rec=meta|fixed(data,k)
            direct.append(rec)
            requested.append((s,data))
            shuffled+=label_control(data,k,control)
            maxplant=max(maxplant,injection(data,k,rec))
        if len(strict)%512==0: log('processed',len(strict),'elapsed_s',round(time.monotonic()-START,2))
        if len(strict)==N: break
    log('literal slots',len(literal),'last seed',literal[-1]['seed'],'redrawn seen donors',redraw,'strict seen donors',sum(r['seen_donor'] for r in strict))
    log('strict direct',f'{len(direct)}/{len(strict)}',f'{len(direct)/len(strict):.2%}','total candidate exposures',sum(r['n_A']+r['n_B'] for r in direct),'breaks',dict(collections.Counter(r['follower'] for r in direct)))
    save('literal.tsv',literal); save('strict.tsv',strict); save('direct.tsv',direct)
    pairs=matched(reader,fam,requested,bank)
    log('reader vs stock all gates PASS max_abs',json.dumps(reader.err,sort_keys=True))
    p,power=calibrate(direct,shuffled,maxplant)
    assess(literal,strict,direct,pairs,p,power,old_r)


def main():
    Path('output.txt').touch(exist_ok=False)
    log('D153 | EIM-1 | runner-astra | D15-repl.cut1 | single occurrence sound code and copied punctuation')
    seal('START')
    try:
        for f in ('analyze.py','reader.py',Path(WDIR).parents[1]/'daughter.py'):
            log('source',Path(f).name,sha(f))
        with torch.inference_mode():
            m=load(threads=1)
            assert torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==torch.float64
            log('torch',torch.__version__,'threads',torch.get_num_threads(),'CPU float64 nice',os.nice(0))
            log('stepper all log probabilities vs stock max_abs',generation_gate(m),'PASS tolerance 1e-9')
            fam=Families(m); reader=Reader(m)
            old_r=anchor(m,fam,reader)
            seal('ANCHOR END')
            fresh(m,fam,reader,old_r)
            Path('poem.txt').write_text(m.generate('~',80,temperature=.85,seed=20261227)+'\n',encoding='utf8')
            log('ritual only, seed 20261227 sha256',sha('poem.txt'))
            log('deviations:',Path('DEVIATIONS.md').read_text() if Path('DEVIATIONS.md').exists() else 'none')
    except Exception:
        log('INTERRUPTED',traceback.format_exc());raise
    finally: seal('END')

if __name__=='__main__': main()
