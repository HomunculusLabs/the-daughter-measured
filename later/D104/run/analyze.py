"""D104: matched historical followers. Run with the dispatched dpy from here."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import hashlib, json, math, time, os, random, itertools, csv
from collections import Counter, defaultdict
from datetime import datetime
import torch
from torch.nn.functional import linear
sys.path.insert(0, str(Path('../../tools').resolve()))
from common import load, WDIR
from daughter import rms_norm as norm

SEED, GOAL, CAP, T, GENB, BATCH = 2710400000, 1024, 6144, 79, 64, 8
ROOT = Path.cwd()
WEIGHT = Path(WDIR) / 'model.safetensors'
EXPECTED = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
SQ = math.sqrt(128)
HEADS = ['L0H0','L0H1','L1H0','L1H1']
ARMS = ['natural','traded']
MODES = ['off','stock','static']
ERR = defaultdict(float)
start = time.monotonic()

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now(): return datetime.now().astimezone().isoformat(timespec='seconds')
def log(*a):
    print(*a, flush=True)
    with Path('output.txt').open('a', encoding='utf-8') as f: print(*a,file=f)

def check(key, delta):
    v = float(delta.abs().max())
    assert math.isfinite(v) and v <= 1e-9, (key,v)
    ERR[key] = max(ERR[key], v)

def generate(m, seeds):
    """Process one new token at a time; shift keys on insertion, not values."""
    W = m.W
    b = len(seeds)
    gens = [torch.Generator().manual_seed(s) for s in seeds]
    ids = torch.zeros((b,T), dtype=torch.long)
    keys, vals = {}, {}
    for name in ['pointer'] + [f'layers.{l}.heads.{h}' for l in range(2) for h in range(2)]:
        keys[name] = m.embed.new_zeros((b,T,128))
        if name != 'pointer': vals[name] = torch.empty_like(keys[name])

    def step(z, name, pos, t):
        k = linear(z,W[name+'.k'])
        keys[name][:,t,64:] = k[:,64:]
        keys[name][:,t+1,:64] = k[:,:64]
        q = linear(z,W[name+'.q'])
        score = (keys[name][:,:t+1] @ q.unsqueeze(2)).squeeze(2)/SQ + W[f'position.{pos}'][t,:t+1]
        if name == 'pointer': return score
        vals[name][:,t] = linear(z,W[name+'.v'])
        mix = (score.softmax(-1).unsqueeze(1) @ vals[name][:,:t+1]).squeeze(1)
        return linear(mix,W[name+'.o'])

    for t in range(T-1):
        x = m.embed[ids[:,t]]
        for l in range(2):
            lab = f'layers.{l}'
            h = norm(x)
            x = x + (step(h,lab+'.heads.0',0,t) + step(h,lab+'.heads.1',1,t))
            x = x + linear(linear(norm(x),W[lab+'.first']).relu(),W[lab+'.second'])
        z = norm(x)
        joint = torch.cat((linear(z,m.unembed,W['bias'][t]), step(z,'pointer',2,t)),1).softmax(-1)
        lp = joint[:,:384].scatter_add(1,ids[:,:t+1],joint[:,384:]).log()
        lp[:,1] = -torch.inf
        probs = (lp/0.85).softmax(-1)
        ids[:,t+1] = torch.cat([torch.multinomial(p,1,generator=g) for p,g in zip(probs,gens)])
    return ids.tolist()

def select(row, han, seed):
    rng = random.Random(1040100 + seed)
    occ = Counter(row)
    pool = [i for i in range(1,68) if row[i] in han and occ[row[i]]==1 and row[i+1] in han]
    pairs = list(itertools.combinations(pool,2))
    matched = [(i,j) for i,j in pairs if j-i>=6 and row[i+1]==row[j+1]]
    if not matched: return 'no_target', None
    options = []
    for i,j in matched:
        y = row[i+1]
        # Enumerate, do not reject after a greedy pack. A tie is broken only for the chosen pair.
        valid = [(abs(k-i)+abs(l-j),k,l) for k,l in pairs
                 if len({y,row[k+1],row[l+1]})==3 and l-k>=2
                 and min(abs(k-i),abs(k-j),abs(l-i),abs(l-j))>=2]
        if valid:
            low = min(v[0] for v in valid)
            options.append((i,j,[(k,l) for d,k,l in valid if d==low]))
    if not options: return 'no_decoys', None
    i,j,decoys = rng.choice(options)
    k,l = rng.choice(decoys)
    return 'eligible', (i,j,k,l)

def sample(m):
    han = {i for i,c in enumerate(m.vocab) if '\u4e00'<=c<='\u9fff'}
    counts, keep = Counter(), []
    with Path('screen.jsonl').open('w') as f:
        for s in range(SEED,SEED+CAP,GENB):
            batch = generate(m,range(s,s+GENB))
            for seed,row in enumerate(batch,s):
                if seed < SEED+8:
                    assert m.decode(row)==m.generate('~',T-1,temperature=0.85,seed=seed), seed
                assert len(row)==T and row[0]==0 and 1 not in row
                reason, tup = select(row,han,seed)
                counts[reason]+=1
                print(json.dumps([seed,row,reason,tup],separators=(',',':')),file=f)
                if tup is not None: keep.append((seed,row,tup))
                if len(keep)==GOAL: break
            if len(keep)==GOAL: break
            if (s+GENB-SEED)%512==0: print('screened',sum(counts.values()),'elapsed',round(time.monotonic()-start,1),flush=True)
    n = len(keep)//4*4
    log('Screen: first 8 exact stock generate matches; attempted',sum(counts.values()),'seeds',SEED,'through',seed,
        'no_target',counts['no_target'],'no_decoys_among_target_pages',counts['no_decoys'],
        'eligible',counts['eligible'],'dropped_incomplete_block',len(keep)-n,'retained',n)
    assert n>0
    # +1 = first cue has the older target; both factors balanced within each block.
    rng = random.Random(1040200)
    out = []
    for index,(sd,row,positions) in enumerate(keep[:n]):
        if index%4==0:
            block = list(itertools.product([1,-1],repeat=2)); rng.shuffle(block)
        ab,cd = block[index%4]
        p = list(positions[:2][::ab] + positions[2:][::cd])
        order = list(range(4)); rng.shuffle(order)
        y = row[p[0]+1]
        assert row[p[1]+1]==y and abs(p[0]-p[1])>=6 and len({a+b for a in p for b in [0,1]})==8
        assert all(row.count(row[i])==1 and i<=67 for i in p) and len({row[i+1] for i in p})==3
        out.append((sd,row,p,order))
    ys = Counter(row[pos[0]+1] for _,row,pos,_ in out)
    ori = Counter((p[0]<p[1],p[2]<p[3]) for _,_,p,_ in out)
    assert len(ori)==4 and all(v==n//4 for v in ori.values())
    log('Orientation (A older, C older)',dict(ori),'A older',n//2,'A newer',n//2,
        'unique y',len(ys),'most common',[(m.vocab[y],k) for y,k in ys.most_common(8)])
    ages = torch.tensor([[T-1-x for x in p] for _,_,p,_ in out],dtype=torch.float64)
    log('Successor ages in slots; real range',int(ages[:,:2].min()),int(ages[:,:2].max()),
        'mean by A B C D',*['%.5f'%x for x in ages.mean(0)],'mean ordered decoy mismatch %.5f'%(ages[:,:2].sort().values-ages[:,2:].sort().values).abs().mean())
    return out

def make_pages(trials):
    # Axes: page, natural/traded roles, original/crossed history, shuffled pass, token.
    b = len(trials)
    base = torch.tensor([a[1] for a in trials]); p = torch.tensor([a[2] for a in trials])
    order = torch.tensor([a[3] for a in trials])
    cues = base.gather(1,p)
    roles = torch.stack([cues,cues[:,[2,3,0,1]]],dim=1)
    occupants = torch.stack([roles,roles[:,:,[1,0,2,3]]],dim=2)
    hist = base[:,None,None,:].expand(b,2,2,T).clone()
    hist.scatter_(3,p[:,None,None,:].expand_as(occupants),occupants)
    assert torch.equal(base,hist[:,0,0])
    assert ((hist[:,:,0]!=hist[:,:,1]).sum(-1)==2).all()
    assert ((hist[:,0,0]!=hist[:,1,0]).sum(-1)==4).all()
    target = p[:,:2]+1
    end = roles.gather(-1,order[:,None,:].expand_as(roles))
    pages = torch.cat([hist.unsqueeze(3).expand(b,2,2,4,T),end[:,:,None,:,None].expand(b,2,2,4,1)],-1)
    packed = pages.reshape(-1,T+1)
    cols = target[:,None,None,None,:].expand(b,2,2,4,2).reshape(-1,2)
    assert torch.equal(packed.gather(1,cols)[:,0],packed.gather(1,cols)[:,1])
    assert ((packed==packed[:,-1:]).sum(-1)==2).all()
    return packed, cols, target, order.argsort(-1)

def trace(m, trials, oracle_off=False):
    """Use stock attention distributions; reconstruct each projected write and final state.
    Every query gets a separate row in forward (no continuation reused as a second cue).
    """
    W = m.W
    b = len(trials)
    ids, cols, target, undo = make_pages(trials)
    row = torch.arange(len(ids))[:,None]
    def pack(z): return z.reshape(b,2,2,4,*z.shape[1:])
    def restore(z):
        x = pack(z)
        return x[torch.arange(b)[:,None,None,None],torch.arange(2)[None,:,None,None],torch.arange(2)[None,None,:,None],undo[:,None,None,:]]
    def historical(z):
        x = pack(z)
        check('history_vs_future_cue',x-x[:,:,:,0:1]); return x[:,:,:,0].clone()
    cache = {}
    m.forward(ids,cache=cache)
    copy = cache.pop('copy')[:,-1].gather(1,cols).log()
    stockref = restore(copy[:,0]-copy[:,1])
    x = m.embed[ids]
    emb = historical(x[row,cols])
    writes, valprev, attprev = [],[],[]
    for l in range(2):
        h = norm(x)
        z = []
        for i in range(2):
            name = f'layers.{l}.heads.{i}'
            a = cache.pop(name)
            v = linear(h,W[name+'.v'])
            msg = linear(a @ v,W[name+'.o'])
            writes.append(historical(msg[row,cols]))
            valprev.append(historical(linear(v[row,cols-1],W[name+'.o'])))
            attprev.append(historical(a[row,cols,cols-1]).unsqueeze(-1))
            z.append(msg)
        x = x + (z[0]+z[1])
        mlp = linear(norm(x),W[f'layers.{l}.first']).relu()
        check('mlp_vs_cache',mlp-cache.pop(f'layers.{l}.mlp'))
        x = x + linear(mlp,W[f'layers.{l}.second'])
    state = norm(x)
    q = restore(linear(state[:,-1],W['pointer.q']))
    prev = historical(linear(state[row,cols-1],W['pointer.k'][:64]))
    own = historical(linear(state[row,cols],W['pointer.k'][64:]))
    pos = W['position.2'][T,target]
    dp = (pos[:,0]-pos[:,1])[:,None,None,None]
    def part(qhalf,khalf):
        return (qhalf*(khalf[:,:,:,0]-khalf[:,:,:,1]).unsqueeze(3)).sum(-1)/SQ
    def using(k): return part(q[...,64:],k) + dp
    off = using(own)
    stock = off + part(q[...,:64],prev)
    static = using(linear(norm(emb),W['pointer.k'][64:]))
    check('static_vs_position', static-dp)
    check('stock_terms_vs_stock_log_copy_ratio',stock-stockref)
    if oracle_off:
        # Independent arithmetic gate: make an in-memory model view with just these 64 rows zero.
        from copy import copy as shallow
        cut = shallow(m); cut.W = dict(m.W)
        cut.W['pointer.k'] = W['pointer.k'].clone()
        cut.W['pointer.k'][:64] = 0.
        test = {}; cut.forward(ids,cache=test)
        cc = test['copy'][:,-1].gather(1,cols).log()
        check('off_vs_zeroed_pointer_log_copy_ratio',off-restore(cc[:,0]-cc[:,1]))
    def margin(d): return (d[...,::2]-d[...,1::2])/2
    def oriented(d):
        mm = margin(d); return (mm[:,:,0]-mm[:,:,1])/2
    check('static_m',margin(static))
    tfull = oriented(off)
    swapped = using(own.flip(2))
    kscore = (tfull-oriented(swapped))/2
    rscore = (tfull+oriented(swapped))/2
    check('K_plus_R',kscore+rscore-tfull)
    early = (target==target.min(1).values[:,None])[:,None,None,:,None]
    one = using(torch.where(early,own.flip(2),own))
    two = using(torch.where(~early,own.flip(2),own))
    split = torch.stack([(tfull-oriented(s))/2 for s in (one,two)],dim=-1)
    check('earlier_plus_later',split.sum(-1)-kscore)

    def read(w):
        # Heads are boundary interventions. Recompute both MLPs and norms *at P,Q only*.
        x = emb
        for l in range(2):
            x = x + (w[2*l]+w[2*l+1])
            act = linear(norm(x),W[f'layers.{l}.first']).relu()
            x = x + linear(act,W[f'layers.{l}.second'])
        return linear(norm(x),W['pointer.k'][64:])
    donor = [a.flip(2) for a in writes]
    transfer = []
    for mask in range(16):
        key = read([donor[j] if mask>>j & 1 else writes[j] for j in range(4)])
        if mask==0: check('identity_keys',key-own)
        if mask==15: check('opposite_keys',key-own.flip(2))
        transfer.append((tfull-oriented(using(key)))/2)
    check('full_transfer',transfer[-1]-kscore)
    check('identity_transfer',transfer[0])
    phi = [torch.zeros_like(kscore) for _ in HEADS]
    for perm in itertools.permutations(range(4)):
        mask = 0
        for j in perm:
            nxt = mask | (1<<j)
            phi[j] += (transfer[nxt]-transfer[mask])/24
            mask = nxt
    check('Shapley_additivity',sum(phi)-kscore)
    value = []
    for j in range(4):
        w = list(writes)
        w[j] = w[j] + attprev[j]*(valprev[j].flip(2)-valprev[j])
        value.append((tfull-oriented(using(read(w))))/2)
    return dict(off=off,stock=stock,static=static,swapped=swapped,K=kscore,R=rscore,split=split,
                transfer=torch.stack(transfer,-1),phi=torch.stack(phi,-1),value=torch.stack(value,-1))

def run_trials(m,trials):
    results = defaultdict(list)
    for i in range(0,len(trials),BATCH):
        out = trace(m,trials[i:i+BATCH], i==0)
        for k,v in out.items(): results[k].append(v)
        if i==0 or (i+BATCH)%128==0:
            print('scored pages',min(i+BATCH,len(trials)), 'elapsed',round(time.monotonic()-start,1),flush=True)
    return {k:torch.cat(v) for k,v in results.items()}

def save(trials,raw):
    # One record per independent page. Raw score differences in fixed P,Q orientation.
    with Path('trials.tsv').open('w',newline='') as f:
        writer = csv.writer(f,delimiter='\t',lineterminator='\n')
        head = ['seed','iA','iB','iC','iD','A','B','C','D','y','ycount','passOrder']
        vecs = []
        for a,arm in enumerate(ARMS):
            for mode in MODES+['swapped']:
                for h in range(2):
                    for j in range(4):
                        head.append(f'{arm}.{mode}.h{h}.d{"ABCD"[j]}'); vecs.append(raw[mode][:,a,h,j])
            for j,role in enumerate(['real','sham']):
                for k in ['K','R','split','transfer','phi','value']:
                    z = raw[k][:,a,j].reshape(len(trials),-1)
                    for ix,v in enumerate(z.T):
                        head.append(f'{arm}.{role}.{k}.{ix}'); vecs.append(v)
        writer.writerow(head)
        for (seed,row,p,order),z in zip(trials,torch.stack(vecs,dim=1).tolist()):
            y = row[p[0]+1]
            writer.writerow([seed,*p,*[row[i] for i in p],y,row.count(y),''.join('ABCD'[j] for j in order),*z])
    log('trials.tsv: cue positions and IDs (original); all d=P-Q. Within each arm column labels ABCD mean real then sham; in traded these are original CDAB. h0 original h1 crossed. swapped=opposite keys only. split=earlier,later; mask bits and phi/value indices L0H0 L0H1 L1H0 L1H1.')

def summarize(trials,raw):
    n = len(trials)
    rng = torch.Generator().manual_seed(1040300)
    B = 4096
    draws = torch.randint(n,(B,n),generator=rng)
    w = torch.stack([torch.bincount(d,minlength=n) for d in draws]).double()/n
    del draws
    prec = (1.96+0.842)/math.sqrt(n)
    log(f'Inference: 95% paired percentile bootstrap 4096 whole pages, PRNG 1040300. Planning: 80% marginal power at {prec:.6f} paired SD (normal approx).')
    log('Units nats, columns real, sham and paired real-sham; M1 reoriented; brackets 95%. switch=both queries choose matching y, both_hist=both queries in BOTH histories. Rates fractions.')
    vals = {}
    def point(x,den=None):
        x = x.double()
        if den is None:
            m,boot=x.mean(),w@x
        else:
            den = den.double()
            m=x.mean()/den.mean()
            boot=(w@x)/(w@den)
        assert torch.isfinite(boot).all()
        lo,hi=torch.quantile(boot,torch.tensor([.025,.975],dtype=torch.float64)); return float(m),float(lo),float(hi)
    def fmt(z): return '%.5f [%.5f, %.5f]'%tuple(z)
    def pair(label,z,cond=None,power=False):
        z = z.double(); assert z.shape==(n,2)
        cols = [z[:,0],z[:,1],z[:,0]-z[:,1]]
        st = [point(v) if cond is None else point(v*cond,cond) for v in cols]
        vals[label] = st
        log(label, *[fmt(t) for t in st])
        if power: log(label,'paired-gap SD %.5f, approximate 80%% detectable gap %.5f'%(cols[2].std(),cols[2].std()*prec))
    ny = torch.tensor([row.count(row[p[0]+1]) for s,row,p,order in trials])
    older = torch.tensor([p[0]<p[1] for s,row,p,order in trials])
    log('exactly two y',int((ny==2).sum()),'more than two',int((ny>2).sum()))
    def scores(a,mode,full):
        lab = ARMS[a]+'.'+mode+'.'
        d = raw[mode][:,a] * torch.tensor([1.,-1.])[None,:,None]
        mar = (d[:,:,::2]-d[:,:,1::2])/2
        matches = torch.stack([d[:,:,::2]>0,d[:,:,1::2]<0],-1)
        switches = matches.all(-1)
        if full:
            pair(lab+'M0',mar[:,0]); pair(lab+'M1',mar[:,1])
        pair(lab+'T',mar.mean(1))
        pair(lab+'m_positive',(mar>0).double().mean(1))
        pair(lab+'single',matches.double().mean((1,3)))
        pair(lab+'switch',switches.double().mean(1),power=(mode=='off' and a==0))
        if full:
            pair(lab+'switch0',switches[:,0]); pair(lab+'switch1',switches[:,1])
            pair(lab+'both_hist',switches.all(1))
            log(lab+'counts','switch real/sham',*switches.sum((0,1)).tolist(),'out_of',2*n,'both_hist real/sham',*switches.all(1).sum(0).tolist(),'out_of',n,'gap_ties',int((d==0).sum()))
    for a,arm in enumerate(ARMS):
        log('---',arm,'---')
        scores(a,'stock',True); scores(a,'off',True); scores(a,'static',False)
        lab = arm+'.off.'
        k = raw['K'][:,a]
        pair(lab+'K',k,power=True); pair(lab+'R',raw['R'][:,a])
        dm = raw['swapped'][:,a]
        ms = (dm[:,:,::2]-dm[:,:,1::2])/2
        pair(lab+'m01',ms[:,0]); pair(lab+'minus_m10',-ms[:,1]); pair(lab+'T_opposite_keys',(ms[:,0]-ms[:,1])/2)
        for j,tag in enumerate(['earlier','later']): pair(lab+'K_'+tag,raw['split'][:,a,:,j])
        for tag,sub in [('two_y',ny==2),('more_y',ny>2),('A_older',older),('A_newer',~older)]:
            if sub.sum()>=20: pair(lab+'K_'+tag,k,sub)
            else: log(lab+'K_'+tag,'too small for interval n',sub.sum())
        log('Transfer nats: single whole-head donor patch; phi = marginal over 24 switch orders / 16 subsets; value = predecessor message only, recipient attention fixed.')
        for j,name in enumerate(HEADS):
            phi = raw['phi'][:,a,:,j]
            pair(lab+name+'.single',raw['transfer'][:,a,:,1<<j])
            pair(lab+name+'.phi',phi)
            pair(lab+name+'.value',raw['value'][:,a,:,j])
            if vals[lab+'K'][0][1]>0:
                log(lab+name+'.phi/K ratio of means',fmt(point(phi[:,0],k[:,0])))
        pair(lab+'L0H0_minus_half',raw['phi'][:,a,:,0]-k/2)
    stock = vals['natural.stock.T'][0][1] > 1 and vals['natural.stock.switch'][2][1] > .20
    def positive(which): return all(vals[which][j][1]>0 for j in (0,2))
    core = positive('natural.off.K')
    aligned = all(positive('natural.off.'+z) for z in ['M0','M1'])
    choice = vals['natural.off.switch'][2][1]>0
    other = positive('traded.off.K')
    k = vals['natural.off.K'][0]
    if not stock: verdict='BLOCKED'
    elif n<768: verdict='UNDERPOWERED'
    elif core: verdict='SUPPORTED' if aligned and choice and other else 'PARTIALLY SUPPORTED'
    else: verdict='REFUTED' if k[2]<0 else 'NO CLEAR EVIDENCE'
    major = core and vals['natural.off.L0H0_minus_half'][0][1]>0
    log('Stock bars: T lower >1 and switch gap lower >0.20. Core=K and K minus sham lower >0. Majority bar: L0H0 phi minus half of K lower >0 plus core.')
    log('Stock',stock,'core',core,'aligned',aligned,'switch',choice,'traded',other,'L0H0 majority',major)
    log('K vs 0.05 nat:', 'above' if k[1]>.05 else 'below' if k[2]<.05 else 'unresolved')
    log('D104 registered verdict:',verdict)

@torch.inference_mode()
def main():
    assert ROOT.name=='20261227-burn-D104'
    Path('output.txt').write_text('')
    pins = {p:sha(p) for p in [WEIGHT,WEIGHT.with_name('config.json'),Path('PREREG.md'),Path('analyze.py')]}
    log(now(),'D104 EIM-1 (2 layers, 384 tokens); new assay, not a natural top-slot rate.')
    prior = Path('../20261225-burn-D09-repl-v/brief.md')
    assert '0.35862' in prior.read_text()
    log('Prior only: D09-repl corrected brief',str(prior),'conditional natural top hit without shifted pointer 0.35862; NOT measured by D104.')
    for p,dig in pins.items(): log('before',p.name,'sha256',dig)
    assert pins[WEIGHT]==EXPECTED
    try: m = load(threads=1)
    except Exception as e:
        log('blocked:',repr(e)); raise
    log('torch',torch.__version__,'threads',torch.get_num_threads(),'nice',os.nice(0),m.embed.device,m.embed.dtype)
    log('2026-12-27 pre-data deviation: optional NumPy unavailable; torch CPU bootstrap with seed 1040300 instead. No installs.')
    assert m.embed.device.type=='cpu' and m.embed.dtype==torch.float64 and torch.get_num_threads()==1 and os.nice(0)>=15
    assert m.c['width']==128 and m.c['vocab']==384 and m.id['~']==0
    log('Stock prefixes from ~, 78 draws at 0.85, length 79. Forced repeats at t=79. 4 cues x 2 histories x 2 arms. Each predecessor once, Han; slot age >=11, separation >=6. Off drops only pointer 0:64, keeps 64:128 divided by sqrt(128) and position.2.')
    trials = sample(m)
    raw = run_trials(m,trials)
    log('Independent pages',len(trials),'forced final queries',len(trials)*16,'off oracle subset',min(len(trials),BATCH)*16)
    log('Checks maximum absolute discrepancy (tolerance 1e-9)')
    for k,x in ERR.items(): log(k, format(x,'.9g'))
    save(trials,raw)
    summarize(trials,raw)
    Path('poem.txt').write_text(m.generate('~',80,temperature=0.85,seed=20261227))
    log('Separate ritual, seed 20261227')
    for f in ['screen.jsonl','trials.tsv','poem.txt']: log('artifact',f,'sha256',sha(f))
    for p,dig in pins.items():
        after = sha(p); log('after',p.name,'sha256',after); assert dig==after
    log('PASS: stock oracle, unshifted subset oracle, zero, target-only patch endpoints, sums, hashes unchanged.',now(),'elapsed %.2fs'%(time.monotonic()-start))

if __name__=='__main__': main()
