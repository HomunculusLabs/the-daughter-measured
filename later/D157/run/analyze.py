"""D157. Run with the 20261227 campaign's dpy analyze.py from this directory.
All edits in memory. Only archive inputs are text/data; never run the old code.
Plan and block tables are sufficient to replay the donor and inference designs.
"""
import sys
sys.dont_write_bytecode = True
import csv
import datetime
import gzip
import hashlib
import math
import os
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd()
sys.path.insert(0, str(HERE.parents[1] / 'tools'))
import torch
from common import Daughter, WDIR, load

SOURCE = HERE.parent / '20261225-burn-D39-repl.cut1'
CORPUS = SOURCE / 'p2-intact.txt.gz'
CONTROL = SOURCE / 'p2-controls.tsv'
LOG = SOURCE / 'output.txt'
WEIGHT = Path(WDIR) / 'model.safetensors'
REG = HERE / 'PREREG.md'
PLAN = HERE / 'groups.tsv.gz'
EXPECTED = {
    WEIGHT: '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
    REG: '420226c9c637423cdc40017ff0d38f02b897338eeefd6497761b2fc5b4a16de6',
    CONTROL: '31ce84e45e7abb670756cce09a049676a4385d841f7b1d94009004551de9a77e',
    CORPUS: '8e43f1294a5c0b0424956daf00f610ef1fa922bdc0fb252877224a280f3a9768',
    LOG: '70259fd1f27c401f9c25dcef09ed82b68d165d977201cd01314e8508ee2072c1',
}
FIRST, NB, BS, T, V = 843930001, 32, 128, 80, 384
REPS, SEED = 4000, 390027
F = torch.float64
LABEL = ('D','C','S','N','Tie')
ORDER = ('11','10','01','00')
NAMES = dict(zip(ORDER,['full','vocabulary-history','copy-history','neither']))
METRIC = (*LABEL, 'hurtD','hurtC','hurtS','NLL','NLL_D','NLL_C','NLL_S','vocabGap','boostC','boostD')
START = time.monotonic()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def note(*s):
    print(*s, file=out, flush=True)


def check(test, label):
    if not test:
        raise RuntimeError('FAIL ' + label)


def clock():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def fingerprints(phase):
    note(phase, clock(), 'sha256:')
    for p, target in EXPECTED.items():
        got = sha(p)
        note(' ', ('cut1/' if p.parent == SOURCE else '') + p.name, got, 'match', got == target)
        check(got == target, 'input changed: ' + p.name)


def check_archive():
    # Reconstruct the claim strictly from the ORIGINAL block sums, not rounded shares.
    text = LOG.read_text(encoding='utf8')
    note('Source', SOURCE.name, 'unverified cut draft, not the later D39-repl. Rechecking its P2, not endorsing its P1.')
    for phrase in ('ANCHOR 29/30', 'ANCHOR 30/30', 'REGISTERED VERDICT:', 'CORRECTED-RUN VERDICT:', 'R-B D-C pp'):
        hits = [l for l in text.splitlines() if phrase in l]
        check(len(hits) == 1, 'source line ' + phrase)
        note(' cut1 |', hits[0].strip())
    with CONTROL.open(encoding='utf8') as f:
        old = [{k:float(v) for k,v in r.items()} for r in csv.DictReader(f,delimiter='\t')]
    check([r['block'] for r in old] == list(range(1,NB+1)), 'archive blocks')
    n = sum(r['n'] for r in old)
    margin = {a:100*math.fsum(r[a+'D']-r[a+'C'] for r in old)/n for a in 'RB'}
    delta = margin['R'] - margin['B']
    note(f" from cut1 block sums: n={int(n)} R={margin['R']:.8f} B={margin['B']:.8f} Δ={delta:.8f} pp ({delta:.2f})")
    check(f'{delta:.2f}' == '28.27' and f'{delta:.6f}' in hits[0], 'draft premise')
    return old


def build_models(stock):
    edits = {'D':('descriptors',), 'C':('bias',), 'S':('input.word','output.word')}
    models = [stock]
    for name, drop in edits.items():
        w = {k:v.clone() for k,v in stock.W.items()}
        for key in drop:
            w[key].zero_()
        m = Daughter(w, {'config':stock.c,'vocab':stock.vocab}, dtype=F)
        diff = {key for key in w if not torch.equal(m.W[key],stock.W[key])}
        check(diff == set(drop) and all(m.W[key].count_nonzero()==0 for key in drop), 'edit '+name)
        note('Edit',name,'only:',','.join(sorted(diff)))
        models.append(m)
    return models


def freeze(m, old):
    raw = gzip.decompress(CORPUS.read_bytes())
    h = hashlib.sha256(raw).hexdigest()
    check(h in LOG.read_text(), 'decompressed corpus provenance')
    rows = raw.decode('utf8').split('\n')
    check(rows.pop() == '' and len(rows)==NB*BS, 'serialized rows')
    poems = [s.replace('⏎','\n') for s in rows]
    ints = [[m.id[c] for c in s] for s in poems]
    check(all(m.decode(a)==s for a,s in zip(ints,poems)), 'round trip')
    ids = torch.tensor(ints,dtype=torch.long)
    check(ids.shape==(NB*BS,T+1) and ids[:,0].eq(0).all() and not ids.eq(1).any(), 'corpus, mask')
    note(f'Poems {len(rows)} ({len(rows):,}) x {T} draws after ~, temperature 0.85, seeds {FIRST}..{FIRST+len(rows)-1}, decoded sha256 {h}')
    # Persist all groups, not an arbitrary single draw. Global index and step
    # select the exact receiver prefix in the pinned archive, even for duplicates.
    lines = ['block_1\tstep_1\tlast_id\tother_count\tmembers_global_index_0:target_id\n']
    for b in range(NB):
        for t in range(T):
            by = defaultdict(list)
            for i in range(b*BS,(b+1)*BS):
                by[ints[i][t]].append((i,ints[i][t+1]))
            for ch, members in sorted(by.items()):
                if len(members)>1:
                    cells = ' '.join(f'{i}:{y}' for i,y in members)
                    lines.append(f'{b+1}\t{t+1}\t{ch}\t{len(members)-1}\t{cells}\n')
    planbytes = ''.join(lines).encode('ascii')
    PLAN.write_bytes(gzip.compress(planbytes,compresslevel=5,mtime=0))
    EXPECTED[PLAN] = sha(PLAN)
    note('FROZEN before model scores',PLAN.name,'sha256',EXPECTED[PLAN], 'groups', len(lines)-1)
    note('Each member: R own label, B each other member label with weight 1/other_count, identical values retained.')
    # Rebuild eligibility, denominators and a combinatorial positive control
    # *from the saved plan*, not from any model predictions.
    den = torch.zeros((NB*BS,T),dtype=torch.long)
    mism = [0.]*NB
    with gzip.open(PLAN, 'rt', encoding='ascii') as f:
        next(f)
        for line in f:
            b,t,last,k,cells = line.split('\t')
            b,t,last,k = int(b)-1,int(t)-1,int(last),int(k)
            c = Counter()
            for s in cells.split():
                i,y = map(int,s.split(':'))
                check(i//BS==b and ints[i][t]==last and ints[i][t+1]==y and not den[i,t], 'plan identity')
                den[i,t]=k
                c[y]+=1
            check(sum(c.values())==k+1 and k>0, 'group size')
            mism[b] += sum(v*(k+1-v) for v in c.values()) / k
    ids = ids.view(NB,BS,T+1)
    den = den.view(NB,BS,T)
    n = int((den>0).sum())
    note(f'Eligible {n} / {den.numel()} = {n:,} / {den.numel():,} = {100*n/den.numel():.2f}% . Directed donor edges {int(den.sum()):,}.')
    plans = []
    errors = []
    for b in range(NB):
        x = ids[b,:,:-1]
        y = ids[b,:,1:].reshape(-1)
        # Expand a sparse edge list in a second way: equal observed last ids.
        eq = (x[:,:,None] == x.T[None,:,:])
        check(torch.equal(eq.sum(-1)-1,den[b]), 'plan agrees with every possible group')
        i,t,j = torch.where(eq & (den[b]>0).unsqueeze(-1))
        r,d = i*T+t,j*T+t           # receiver, donor; includes own edge for R
        own = (r==d)
        key = torch.full((BS*T,),-1,dtype=torch.long)
        key[r[own]] = torch.where(own)[0]
        ref = key[d]                 # donor's OWN edge, same target, different context
        target = y[d]
        check((ref>=0).all() and torch.equal(r[ref],d) and torch.equal(target[ref],target), 'diagonal pairing')
        w = (~own).to(F) / den[b].reshape(-1)[r]
        ok = (den[b]>0).reshape(-1).to(F)
        check(int(ok.sum())==int(own.sum())==old[b]['n'] and ok.numel()==old[b]['all'], 'coverage')
        for ix in (r,d):
            errors.append(float((torch.zeros_like(ok).scatter_add_(0,ix,w)-ok).abs().max()))
        # Preserve the whole (t,last,y) distribution, not just its margins.
        triple = (t*V+x[i,t])*V+target
        _, inv = torch.unique(triple,return_inverse=True)
        errors.append(float((torch.bincount(inv,weights=w)-torch.bincount(inv[own],minlength=int(inv.max())+1)).abs().max()))
        actual_match = (target==y[r]).to(F)
        planted = float(actual_match[own].sum() - w@actual_match)
        check(abs(planted-mism[b])<1e-8 and planted>0, 'positive control')
        plans.append((r,target,own,ref,w))
    check(max(errors)<1e-9,'plan mass conservation')
    note(f'PASS row, column and joint (step,last,target) conservation; worst error {max(errors):.3g}.')
    note(f'PASS planted true-target indicator Δ = donor mismatch {100*sum(mism)/n:.4f} pp, each block >0.')
    replay = [0,len(poems)//2,len(poems)-1]
    for idx in replay:
        check(m.generate('~',T,temperature=0.85,seed=FIRST+idx)==poems[idx], 'generate anchor')
    note('PASS stock.generate replay 3/3 seeds',*(FIRST+i for i in replay))
    return ids, plans


# Own reader, validated against production forward and a no-pointer subclass.
def norm(h):
    return h / (1e-6+h.square().mean(-1,keepdim=True)).sqrt()


def raw(m, ids, att):
    w = m.W
    size = ids.size(1)
    future = torch.ones((size,size),dtype=torch.bool).triu(1)
    def sim(h, stem, pos):
        q = h @ w[stem+'.q'].T
        k = h @ w[stem+'.k'].T
        half = k.size(-1)//2
        # Shift the predecessor coordinates only. The value and id are NOT shifted.
        key = torch.empty_like(k)
        key[:,0,:half] = 0
        key[:,1:,:half] = k[:,:-1,:half]
        key[:,:,half:] = k[:,:,half:]
        s = q.bmm(key.mT)/math.sqrt(k.size(-1))
        s += w['position.'+str(pos)][:size,:size]
        return s.masked_fill_(future,-torch.inf)
    state = m.embed[ids]
    for layer in range(m.c['layers']):
        p = 'layers.'+str(layer)+'.'
        if att:
            z = norm(state)
            writes = []
            for head in range(m.c['heads']):
                stem = p+'heads.'+str(head)
                a = sim(z,stem,head).softmax(-1)
                writes.append(a.bmm(z @ w[stem+'.v'].T) @ w[stem+'.o'].T)
            state = state + sum(writes)
        state = state + (norm(state) @ w[p+'first'].T).relu() @ w[p+'second'].T
    last = norm(state)
    logits = last @ m.unembed.T + w['bias'][:size]
    ptr = sim(last,'pointer',m.c['heads'])
    # The observed range fits float64 exponentiation. Neither a learned
    # mixture fraction nor the intact arm's denominator is carried across.
    pc = torch.zeros_like(logits).scatter_add_(2,ids[:,None,:].expand(-1,size,-1),ptr.exp())
    zv = logits.logsumexp(-1,keepdim=True)
    zj = torch.logaddexp(zv,ptr.logsumexp(-1,keepdim=True))
    boost = torch.log1p(pc * (-logits).exp())
    return logits+boost-zj, logits-zv, logits, boost


class NoPointer(Daughter):
    def _scores(self,x,name,index):
        if name=='pointer':
            return x.new_full((x.shape[0],x.shape[1],x.shape[1]),-torch.inf)
        return super()._scores(x,name,index)


def validate(models,ids,att):
    # Alternative interventions here: zero O tensors rather than bypass;
    # replace all pointer logits by -inf in the untouched production forward.
    errs, short = [],[]
    for m in models:
        w = {k:(torch.zeros_like(v) if not att and '.heads.' in k and k.endswith('.o') else v) for k,v in m.W.items()}
        lp = raw(m,ids,att)[:2]
        for a, cls in zip(lp,(Daughter,NoPointer)):
            compare = cls(w, {'config':m.c,'vocab':m.vocab}, dtype=F).forward(ids)
            errs.append(float((a-compare).abs().max()))
            check((a.exp().sum(-1)-1).abs().max() < 1e-10,'unit mass')
        for stop in (1,19,53):
            for long, pre in zip(lp,raw(m,ids[:,:stop],att)[:2]):
                short.append(float((long[:,stop-1]-pre[:,-1]).abs().max()))
    check(max(errs+short)<1e-9, 'reader gate')
    note(f'PASS A={int(att)} 4 models x P on/off, all {V} candidates on {len(ids)} poems; max abs ΔlogP vs production {max(errs):.3g}, prefix-only {max(short):.3g}')


def candidates(models,x,plan,att):
    # Each selected edge, rather than an average target, gets all four losses.
    r, target = plan[:2]
    packed = torch.empty((len(r),4,4),dtype=F)
    batch = 16
    ends = torch.searchsorted(r,torch.arange(0,BS+1,batch)*T).tolist()
    for ib,lo in enumerate(range(0,BS,batch)):
        take = slice(ends[ib],ends[ib+1])
        a = r[take]-lo*T
        y = target[take]
        for j,m in enumerate(models):
            for k,arr in enumerate(raw(m,x[lo:lo+batch],att)):
                packed[take,k,j] = arr.reshape(-1,V)[a,y]
    check(torch.isfinite(packed).all(), 'finite raw scores')
    return packed


def summaries(scores,plan,code):
    r,y,own,ref,w = plan
    pointer = code[1]=='1'
    lp = scores[:,0 if pointer else 1]
    hurt = lp[:,:1]-lp[:,1:]
    vals,idx = torch.sort(hurt,dim=1,descending=True)
    winner = idx[:,0].clone()
    winner[vals[:,0]-vals[:,1]<=1e-9]=4
    winner[vals[:,0]<=0]=3
    hot = (winner[:,None]==torch.arange(5)).to(F)
    gap = (scores[:,2,2]-scores[:,2,1]).unsqueeze(1)
    boosts = scores[:,3,[2,1]] if pointer else torch.zeros((len(r),2),dtype=F)
    z = torch.cat((hot,hurt,-lp,gap,boosts),dim=1)
    check(z.size(1)==len(METRIC), 'column names')
    # R-B is formed at *fixed target*: score on originating context minus
    # score on a different matched context. The off-diagonal weights are
    # doubly stochastic, so this is also R-B at fixed receiving prefixes.
    diff = z[ref]-z
    first = r%T==0
    check(torch.count_nonzero(diff[first])==0,'exact first-step null')
    if code=='00':
        check(torch.count_nonzero(diff)==0,'exact both-muted all-edge null')
    real, borrowed, delta = z[own].sum(0),w@z,w@diff
    agg_err = float((real-borrowed-delta).abs().max())
    check(agg_err<1e-9, 'direct vs paired block sums')
    row = {'n':int(own.sum()),'all':BS*T}
    for arm, sums in zip('RBX',(real,borrowed,delta)):
        row.update({arm+k:v for k,v in zip(METRIC,sums.tolist())})
        check(abs(float(sums[:5].sum())-(0 if arm=='X' else row['n']))<1e-9, 'winner conservation')
    # H: no prefix-only joint log partition term can survive target exchange.
    lhs = row['XhurtD']-row['XhurtC']
    rhs = row['XvocabGap']+row['XboostC']-row['XboostD']
    identity_err = abs(lhs-rhs)
    check(identity_err<1e-9,'log decomposition')
    if not pointer:
        check(abs(row['XhurtC'])<1e-9, 'no-copy ΔhC')
    if code=='00':
        check(not delta.count_nonzero(), 'both-muted block contrast')
    return row,agg_err,identity_err


def save_table(rows):
    with open('blocks.tsv','w',encoding='utf8',newline='') as f:
        wr = csv.DictWriter(f,fieldnames=['AP','block',*rows['11'][0].keys()],delimiter='\t',lineterminator='\n')
        wr.writeheader()
        for code in ORDER:
            for i,row in enumerate(rows[code],1):
                wr.writerow({'AP':code,'block':i,**row})
    note('blocks.tsv sha256',sha('blocks.tsv'),'block sums (not means); X = paired R-B. D C S N Tie = winner masses.')


def measure(models,ids,plans,old):
    note('Scoring unmasked ln P at temperature 1; intact vs D descriptors, C bias, S input.word+output.word; all in RAM.')
    note('Winner largest positive hurt; N if none; positive gap <=1e-9 is Tie. AP = self-attention writes, pointer slots, respectively.')
    note('A=0 bypasses 4 outputs in 2 layers; P=0 is vocabulary-normalized; no reused gates. AP=01 retains noncontextual vocabulary.')
    rows = {code:[] for code in ORDER}
    errors, identities, checks = [],[],[]
    for att in [True,False]:
        validate(models,ids[0,:5,:-1],att)
        on, off = ('11','10') if att else ('01','00')
        for b,plan in enumerate(plans):
            scores = candidates(models,ids[b,:,:-1],plan,att)
            for code in (on,off):
                row,err,ident = summaries(scores,plan,code)
                if code=='11':
                    for k,v in old[b].items():
                        if k in ('n','all') or k[0] in 'RB':
                            checks.append(abs(row[k]-v))
                    check(max(checks)<1e-6,'archive block '+str(b+1))
                rows[code].append(row)
                errors.append(err)
                identities.append(ident)
            del scores
            if (b+1)%8==0:
                print(clock(),'A',int(att),'blocks',b+1,'/',NB,flush=True)
        if att:
            full = rows['11']
            delta = 100*math.fsum(r['XD']-r['XC'] for r in full)/sum(r['n'] for r in full)
            check(f'{delta:.2f}'=='28.27','headline from weights')
            note(f'ANCHOR PASS {len(checks)}/{NB*(2+2*8)} sums in {NB} blocks; max discrepancy {max(checks):.4g}. ΔM={delta:.6f} pp ({delta:.2f}).')
    for code in ORDER:
        check([r['n'] for r in rows[code]]==[r['n'] for r in old], 'frozen eligibility')
    note('PASS exact first-step null all arms. AP=00: all paired score, hurt and label differences exactly 0; 32/32 blocks zero.')
    note(f'PASS worst absolute error in a block SUM: paired vs separate {max(errors):.3g}; H identity {max(identities):.3g}; no-copy ΔhC {max(abs(r["XhurtC"]) for code in ("00","10") for r in rows[code]):.3g}.')
    save_table(rows)
    return rows


def bootstrap(rows):
    rng = torch.Generator().manual_seed(SEED)
    # Use draft's exact whole-block resampling stream; first row = actual data.
    draws = torch.cat([torch.randint(NB,(min(128,REPS-j),NB),generator=rng) for j in range(0,REPS,128)])
    freq = torch.zeros((REPS+1,NB),dtype=F)
    freq[0]=1
    freq[1:].scatter_add_(1,draws,torch.ones_like(draws,dtype=F))
    z = {}
    for code in ORDER:
        cols = list(rows[code][0])
        data = torch.tensor([[r[k] for k in cols] for r in rows[code]],dtype=F)
        sums = dict(zip(cols,(freq@data).T))
        z[code] = cur = {}
        for a in 'RBX':
            u = {k:sums[a+k]/sums['n'] * (100 if k in LABEL else 1) for k in METRIC}
            u['M'] = u['D']-u['C']
            u['H'] = u['hurtD']-u['hurtC']
            u['boostGap'] = u['boostC']-u['boostD']
            cur[a] = u
        for k in cur['X']:
            check((cur['X'][k]-cur['R'][k]+cur['B'][k]).abs().max()<1e-9,'resample paired identity')
    return z


def interval(v):
    check(torch.isfinite(v).all(), 'finite estimate')
    l,h = torch.quantile(v[1:],torch.tensor([.025,.975],dtype=F)).tolist()
    return v[0].item(),l,h


def display(label,v,places=4,precision=False):
    x,l,h = interval(v)
    # Suppress the sign on numerical (summation-level) negative zero at display only.
    def fmt(y,p):
        return format(0. if abs(y)<1e-12 else y, f'.{p}f')
    def compact(p):
        return f'{fmt(x,p)} [{fmt(l,p)}, {fmt(h,p)}]'
    msg = f'{label:26s} {compact(6)}   {compact(places)}'
    if precision:
        se = v[1:].std().item()
        msg += f'   SE={se:.5f} MDE={2.80*se:.5f}'
    note(msg)


def reversal(arm,k):
    r,b = interval(arm['R'][k]),interval(arm['B'][k])
    if r[1]>0 and b[2]<0:
        return 'YES'
    if r[2]<0 or b[1]>0:
        return 'NO'
    return 'UNRESOLVED'


def report(z):
    note(f'\nPaired bootstrap: {NB} blocks x {BS} poems, {REPS} resamples (4,000), torch seed {SEED}, whole blocks with replacement. Ratio of sums. Pointwise 95% percentile intervals.')
    note('Estimate [lo, hi] at 6 and shorter precision. SE=bootstrap standard deviation; MDE=2.80 SE approximate 80% power, two-sided normal location shift.')
    note('R=actual, B=matched donors, X=R−B; M=D−C winner lead pp; H=hurtD−hurtC nats. Positive favors D. NLL is intact for that AP.')
    note('\nPRIMARY')
    verdict = {}
    for key in ('M','H'):
        p = 2 if key=='M' else 4
        note(key, 'pp' if key=='M' else 'nats per eligible step')
        for code in ORDER:
            note(code, NAMES[code], 'reversal:', reversal(z[code],key))
            for a in 'RBX':
                display('  '+code+' '+a+' '+key,z[code][a][key],p,True)
        x11,x10,x01,x00 = (z[c]['X'][key] for c in ORDER)
        for name,v in (('A alone (10−00)',x10-x00),('P alone (01−00)',x01-x00),('add A to P (11−01)',x11-x01),('add P to A (11−10)',x11-x10),('interaction',x11-x10-x01+x00)):
            display('  Δ'+key+' '+name,v,p,True)
        # Actual and borrowed margins can both move together between arms.
        for target in 'RB':
            for left,right in [('11','10'),('11','01')]:
                display(f'  {target} {key} {left}−{right}',z[left][target][key]-z[right][target][key],p)
        for code in ('10','01'):
            note('Prediction positive Δ'+key,code,interval(z[code]['X'][key])[1]>0)
        flags = {code:reversal(z[code],key) for code in ORDER}
        if flags['11']!='YES':
            what = 'no established full reversal'
        elif 'YES' in (flags['10'],flags['01']):
            what = 'sufficient in isolation: '+', '.join(NAMES[c] for c in ('10','01') if flags[c]=='YES')
        elif flags['10']==flags['01']=='NO':
            what = 'both needed under these cuts'
        else:
            what = 'isolated sufficiency unresolved'
        verdict[key] = what
        note('Decision',key,what)
    note('Prediction pointer alone but not vocabulary alone reverses M:',reversal(z['01'],'M')=='YES' and reversal(z['10'],'M')=='NO')
    note('Prediction subadditive M:',interval(z['11']['X']['M']-z['10']['X']['M']-z['01']['X']['M']+z['00']['X']['M'])[2]<0)
    note('\nALL WINNERS (shares %, changes pp), NLL AND HURTS (nats). NLL_j names the model with j deleted.')
    for code in ORDER:
        for a in 'RBX':
            for k in METRIC[:12]:
                display(f'  {code} {a} {k}',z[code][a][k],2 if k in LABEL else 4)
    note('\nMECHANISM: ΔH = ΔvocabGap + ΔboostC − ΔboostD, Δ = R−B.')
    note('vocabGap = C-deleted minus D-deleted vocabulary logits. Boost in model j = log(1 + summed matching exp(pointer scores)/exp(vocab logit)).')
    note('Prefix normalizers cancel; if P=0, ΔhurtC=0 too (same target counts; C only removes a fixed bias at a given step).')
    for code in ORDER:
        for k in ('vocabGap','boostC','boostD','boostGap','H'):
            display(f'  {code} X {k}',z[code]['X'][k])
    for left,right in [('11','10'),('01','00')]:
        note('Enable P, same A:',left,'minus',right)
        for k in ('D','C','S','N','Tie','hurtD','hurtC','hurtS','M','H'):
            display(f'  {left}−{right} X {k}',z[left]['X'][k]-z[right]['X'][k],2 if k in LABEL or k=='M' else 4)
    return f"REPLICATED; winner M: {verdict['M']}; continuous H: {verdict['H']}"


@torch.inference_mode()
def run():
    note('D157 | Daughter EIM-1 | runner-astra | fixed continuation test | 20261227-burn-D157')
    fingerprints('start')
    old = check_archive()
    m = load(threads=1)
    note('torch',torch.__version__,m.embed.device,m.embed.dtype,'threads',torch.get_num_threads(),'nice',os.nice(0))
    check(torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==F and os.nice(0)>=15, 'resource contract')
    check(m.id['~']==0 and m.id['＊']==1 and m.c['vocab']==V and m.c['heads']==2 and m.c['layers']==2, 'model shape')
    ids, plans = freeze(m,old)
    models = build_models(m)
    rows = measure(models,ids,plans,old)
    result = report(bootstrap(rows))
    poem = m.generate('~',T,temperature=.85,seed=20261227)
    Path('poem.txt').write_text(poem,encoding='utf8')
    note('Ritual stock poem seed 20261227 excluded; poem.txt sha256',sha('poem.txt'))
    other = load(threads=1)
    check(all(torch.equal(other.W[k],v) for k,v in m.W.items()),'live stock vs new load')
    note('Stock unchanged in memory:',len(m.W),'tensors match separate load.')
    return result


if __name__=='__main__':
    EXPECTED[Path(__file__).resolve()] = sha(__file__)
    with open('output.txt','w',encoding='utf8',buffering=1) as out:
        result = 'FAILED'
        try:
            result = run()
        except Exception:
            traceback.print_exc(file=out)
            raise
        finally:
            fingerprints('end')
            note('deviations: see deviations.md' if Path('deviations.md').exists() else 'deviations: none')
            note(f'seconds wall {time.monotonic()-START:.2f} cpu {time.process_time():.2f}')
            note('VERDICT:',result)
            print('VERDICT:',result,flush=True)
