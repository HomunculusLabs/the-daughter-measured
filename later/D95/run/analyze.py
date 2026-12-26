"""D95: layer by layer lens. Run dpy analyze.py in this directory; see PREREG.md.
Only the four diagnostic affine maps are fitted. There is no optimizer, mutation,
serialization or gradient on any of the Daughter's parameters.
"""
import sys
sys.dont_write_bytecode = True
import gzip
import hashlib
import json
import time
from pathlib import Path

RUN = Path(__file__).resolve().parent
assert Path.cwd() == RUN
sys.path.insert(0, str(RUN.parents[1]))
from tools.common import load, WDIR, poem
from daughter import Daughter, rms_norm
import torch

WEIGHTS = Path(WDIR) / 'model.safetensors'
CORPUS = RUN.parent / '20261224-wave6-D47/poems-fresh-on.jsonl.gz'
EXPECTED = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
D47_SHA = 'f2a98b47a67e70d4d0c144b542129c03ebcf1a2219a93033d587642eab060295'
REG_SHA = '1645410e85636a11422d0c41f3b8d5605e4e630df82747ec16781baf3ca72f2b'
NFIT, NVAL, NTEST, T, V, D = 1536, 256, 2048, 80, 384, 128
BASE, TEMP = 4700001, 0.85
LR = [0.004, 0.003, 0.002, 0.001, 0.0007, 0.0003]
BATCH, FIT_SEED, BOOT_SEED, REPS = 32, 95001, 95002, 1000
GROUP = {'stanza': '~', 'stop': '。', 'marks': '，？！\n ', 'person': '我你妳君',
         'image': '月花春青日白風天輕夜枝雨落冬梨秋葉水雪光紅流朵吹雲空星霜舟冷山飛寒夏塵依荷桃香淚蝶漢潮樹煙草木橋江滴晚',
         'particle': '的了嗎呀呢啊吧啦嘛兮', 'verb': '愛疼唱喚叫喊呼聽見記忘想念問說答來去歸'}
TRACKS = ('V', 'M')
STAGES = ('E', '0')
T0 = time.monotonic()


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def out(*args):
    print(*args, file=log, flush=True)


def status(*args):
    out(*args)
    print(f'[{time.monotonic()-T0:.1f}s]', *args, flush=True)


def gate(condition, name):
    out('PASS' if condition else 'FAIL', name)
    if not condition:
        raise AssertionError(name)


def show(t):
    return t.replace('\n', '⏎').replace(' ', '␠')


def splits(m):
    with gzip.open(CORPUS, 'rt', encoding='utf8') as f:
        poems = [json.loads(s) for s in f]
    n = len(poems)
    gate(n >= NFIT+NVAL+NTEST, f'D47 stock ON n={n} seedbase={BASE} ~ + {T} sampled temp={TEMP}')
    offsets = [0, NFIT, n-NTEST]
    sizes = [NFIT, NVAL, NTEST]
    groups, sets = [], []
    for label, i, k in zip(('fit', 'validation', 'test'), offsets, sizes):
        q = poems[i:i+k]
        gate(all(len(t) == T+1 and t[0] == '~' and all(c in m.id and c != '＊' for c in t) for t in q),
             f'{label} poems={k} steps={k*T} seeds={BASE+i}..{BASE+i+k-1} length/vocab/no ＊')
        gate(q[0] == poem(m, BASE+i), f'{label} regenerated first seed {BASE+i} via stock generate() exactly')
        sets.append(set(q))
        groups.append(torch.tensor([m.encode(t) for t in q], dtype=torch.long))
    gate(sum(sizes) == len(set(j for i, k in zip(offsets, sizes) for j in range(i,i+k))), 'disjoint seed ranges')
    out('whole poem collisions: train/val', len(sets[0]&sets[1]), 'train/test', len(sets[0]&sets[2]),
        'val/test', len(sets[1]&sets[2]), 'internal duplicates', [s-len(t) for s,t in zip(sizes,sets)])
    return groups


def classmap(m):
    chars = ''.join(GROUP.values())
    gate(len(set(chars))==len(chars) and set(chars) < set(m.vocab) and len(GROUP['image'])==51,
         'class lists unique in-vocab; D47 51 image and 4 person spellings')
    codes = torch.full((V,), len(GROUP), dtype=torch.long)
    for k,(name,cs) in enumerate(GROUP.items()):
        codes[m.encode(cs)] = k
        out(f'class {name} n={len(cs)} {show(cs)}')
    codes[1] = -1
    out(f'class other n={int((codes==len(GROUP)).sum())}; id 1 ＊ excluded, ⏎=LF ␠=space')
    return codes


def states(m, ids):
    """Unnormalized residual stream, before any block and after each full block."""
    W = m.W
    h = [m.embed[ids]]
    for layer in range(2):
        name = f'layers.{layer}'
        z = rms_norm(h[-1])
        updates = []
        for i in range(2):
            key = name+f'.heads.{i}'
            attention = m._scores(z, key, i).softmax(-1)
            updates.append((attention @ (z @ W[key+'.v'].T)) @ W[key+'.o'].T)
        r = h[-1] + (updates[0]+updates[1])
        act = (rms_norm(r) @ W[name+'.first'].T).relu()
        h.append(r + act @ W[name+'.second'].T)
    return h


class Reader:
    """Frozen head view. _scores is the stock causal routine incl. shifted keys."""
    def __init__(self, m, dtype):
        self.c = m.c
        self.W = {k:m.W[k].to(dtype) for k in ('bias','pointer.q','pointer.k','position.2')}
        self.U = m.unembed.T.to(dtype)
        self.keep = (torch.arange(V) != 1).to(dtype)

    def __call__(self, h, ids, track, affine=None, mask=True):
        t = ids.shape[1]
        if affine is not None:
            h = h + (h @ affine[:-1] + affine[-1])
        x = rms_norm(h)
        logits = x @ self.U + self.W['bias'][:t]
        if track=='V':
            p = logits.softmax(-1)
        else:
            assert track=='M'
            ps = Daughter._scores(self, x, 'pointer', 2)
            both = torch.cat((logits,ps), dim=-1).softmax(-1)
            p = both[:,:,:V].scatter_add(2, ids[:,None,:].expand(-1,t,-1), both[:,:,V:])
        if mask:
            p = p * self.keep
            p = p / p.sum(-1,keepdim=True)
        return p


def check_reader(m, read, rows):
    ids = rows[:6,:T]
    hl = states(m, ids)[2]
    # Independent pointer-off reference: local view, not a mutation of the model.
    class Muted:
        W, c, embed, unembed = m.W, m.c, m.embed, m.unembed
        def _scores(self, x, name, i):
            s = m._scores(x,name,i)
            return torch.full_like(s,-torch.inf) if name=='pointer' else s
    for tr, ref in [('M',m.forward(ids)), ('V',Daughter.forward(Muted(),ids))]:
        obs = read(hl,ids,tr,mask=False)
        err = float((obs-ref.exp()).abs().max())
        gate(err<=1e-10, f'{tr}1 stock unmasked max abs probability error {err:.3e}')
        lp = ref.clone()
        lp[...,1] = -torch.inf
        p = read(hl,ids,tr)
        err = float((p-lp.softmax(-1)).abs().max())
        gate(err<=1e-10 and torch.equal(p.argmax(-1),lp.argmax(-1)),
             f'{tr}1 sampler-mask max abs error {err:.3e}, identical argmax')


def cache(m, read, rows):
    data = {k:torch.empty((len(rows),T,w),dtype=torch.float32) for k,w in [('E',D),('0',D),('V',V),('M',V)]}
    data['ids'] = rows[:,:T].contiguous()
    for i in range(0,len(rows),BATCH):
        sl = slice(i,i+BATCH)
        ids = data['ids'][sl]
        h = states(m,ids)
        for d,k in enumerate(STAGES):
            data[k][sl].copy_(h[d])
        for tr in TRACKS:
            data[tr][sl].copy_(read(h[2],ids,tr))
    return data


def lp(p):
    # Protect the structural zero at id 1; no sampler can select it.
    return p.clamp_min(torch.finfo(p.dtype).tiny).log()


def kl(p,q):
    return (p*(lp(p) - lp(q))).sum(-1)


def fit(reader, train, val, tr, st):
    """Adam on just one diagnostic, not the teacher. Gradient of CE = gradient of KL."""
    A = torch.zeros(D+1,D,dtype=torch.float32)
    avg, sq = torch.zeros_like(A), torch.zeros_like(A)
    gen = torch.Generator().manual_seed(FIT_SEED)
    def score():
        s = 0.0
        for i in range(0,NVAL,BATCH):
            sl = slice(i,i+BATCH)
            q = reader(val[st][sl],val['ids'][sl],tr,A)
            s += float(kl(val[tr][sl],q).double().sum())
        return s/(NVAL*T)
    vals = [score()]
    epoch_best, best, step = 0, A.clone(), 0
    for epoch,eta in enumerate(LR,1):
        for sel in torch.randperm(NFIT,generator=gen).split(BATCH):
            step += 1
            with torch.enable_grad():
                var = A.detach().requires_grad_()
                q = reader(train[st][sel],train['ids'][sel],tr,var)
                loss = -(train[tr][sel] * lp(q)).sum(-1).mean()
                grad, = torch.autograd.grad(loss,[var])
            avg.mul_(0.9).add_(grad,alpha=0.1)
            sq.mul_(0.999).addcmul_(grad,grad,value=0.001)
            A.addcdiv_(avg/(1-0.9**step), (sq/(1-0.999**step)).sqrt()+1e-8,value=-eta)
        vals.append(score())
        assert torch.isfinite(A).all() and 0 <= vals[-1] < 1000
        if vals[-1] < vals[epoch_best]:
            epoch_best, best = epoch, A.clone()
    status(f'{tr} stage={st} validation KL epochs 0..{len(LR)}: '+ ' '.join(f'{x:.6f}' for x in vals)+f' selected {epoch_best}')
    return best.double()


def lookup(current, teacher, fallback=None):
    joint = torch.bincount((V*current+teacher).flatten(),minlength=V*V).reshape(V,V)
    result = joint.argmax(1)
    if fallback is None:
        fallback = joint.sum(0).argmax()
    result[joint.sum(1)==0] = fallback
    return result


def readpaths(read, ids, h, maps):
    for tr in TRACKS:
        yield tr+'1', read(h[2],ids,tr)
        for d,st in enumerate(STAGES):
            yield tr+'r'+st, read(h[d],ids,tr)
            yield tr+'t'+st, read(h[d],ids,tr,maps[tr,st])


def check_causal(m, read, maps, rows):
    ids = rows[:5,:T]
    full = dict(readpaths(read,ids,states(m,ids),maps))
    errs = {}
    for t in (1, 2, 9, 37, 79):
        x = ids[:,:t]
        for name,p in readpaths(read,x,states(m,x),maps):
            err = float((full[name][:,:t]-p).abs().max())
            errs[name] = max(errs.get(name,0),err)
    gate(max(errs.values())<=1e-10, 'short vs full prefixes max abs errors '+ ' '.join(f'{k}:{v:.2e}' for k,v in errs.items()))


def evaluate(m, read, rows, maps):
    """All test probabilities are double. Retain only per-position statistics."""
    rec = {'cur':rows[:,:T], 'sample':rows[:,1:]}
    rec['bias'] = (m.W['bias'][0].masked_fill(torch.arange(V)==1,-torch.inf).argmax()).expand(NTEST,T)
    worst, parity, count = 0., 0., 0
    for i in range(0,len(rows),BATCH):
        sl = slice(i,i+BATCH)
        ids, y = rec['cur'][sl], rec['sample'][sl]
        h = states(m,ids)
        probs = dict(readpaths(read,ids,h,maps))
        stock = m.forward(ids)
        stock[...,1] = -torch.inf
        parity = max(parity,float((stock.softmax(-1)-probs['M1']).abs().max()))
        def put(k,x):
            if k not in rec:
                rec[k] = torch.empty((NTEST,T),dtype=x.dtype)
            rec[k][sl].copy_(x)
        for name,q in probs.items():
            tr = name[0]
            worst = max(worst, float((q.sum(-1)-1.).abs().max()))
            assert torch.isfinite(q).all() and (q>=0).all() and (q[...,1]==0).all()
            put(name,q.argmax(-1))
            put(name+'kl',kl(probs[tr+'1'],q))
            if tr=='V':
                put(name+'klM',kl(probs['M1'],q))
            z = lp(q) / TEMP
            z[...,1] = -torch.inf
            put(name+'nll',-z.log_softmax(-1).gather(-1,y.unsqueeze(-1)).squeeze(-1))
            if name in ('V1','M1'):
                top = q.topk(2,dim=-1).values
                put(tr+'strong',top[...,0]>=2*top[...,1])
                put(tr+'pmax',top[...,0])
                put(tr+'tie',top[...,0]==top[...,1])
            count += q.shape[0]*q.shape[1]
    gate(worst<=1e-10 and count==NTEST*T*10,f'{count} normalized distributions; max mass error {worst:.2e}')
    gate(parity<=1e-10, f'ALL test M1 vs stock, masked max abs error {parity:.2e}')
    for tr in TRACKS:
        gate(float(rec[tr+'1kl'].abs().max())==0, f'{tr} endpoint KL=0; top ties={int(rec[tr+"tie"].sum())}')
        rec[tr+'oracle'] = lookup(rec['cur'],rec[tr+'1'])[rec['cur']]
    return rec


def shuffle(pred, target, current):
    # Expected accuracy under uniformly permuting predictions within stratum.
    # All observations donate; the target label and the recipient mask stay put.
    strata = 8*current + torch.arange(T).view(1,-1)//10
    counts = torch.bincount((strata*V+pred).flatten(), minlength=V*V*8).reshape(-1,V)
    sizes = counts.sum(1)
    return counts[strata,target].double() / sizes[strata]


def decision(rec,tr,style):
    e, a, z = [rec[k] for k in (tr+style+'E',tr+style+'0',tr+'1')]
    eh, ah = (e==z),(a==z)
    first, middle, last = eh&ah, (~eh)&ah, ~ah
    gate(bool((first.int()+middle.int()+last.int()==1).all()),f'{tr}{style} stability partition')
    pred = tr+style
    return {'E':first, 'L0':middle, 'L1':last, 'Ehit':eh, 'L0hit':ah, 'return':eh&~ah,
            'KLE':rec[pred+'Ekl'], 'KL0':rec[pred+'0kl'], 'shuffle':shuffle(a,z,rec['cur'])}


def rates(xs,mask):
    return [float(x[mask].double().mean()) for x in xs]


def pct(x):
    return f'{x*100:.2f}%'


def report_timing(dec,mask,label):
    n = int(mask.sum())
    if n==0:
        out(label,'n=0'); return
    a,b,c,eh,ah,rev,k0,k1,sh = rates(dec.values(),mask)
    med = 'E' if a>=.5 else ('L0' if ah>=.5 else 'L1')
    out(f'{label} n={n} majority={med} stable={pct(a)} {pct(b)} {pct(c)} Ehit={pct(eh)} L0hit={pct(ah)} return={pct(rev)} KLE={k0:.5f} KL0={k1:.5f} shuffle0={pct(sh)}')


def groups(codes,ids):
    c = codes[ids]
    assert (c>=0).all()
    for j,k in enumerate([*GROUP,'other']):
        yield k, c==j


def bridge(rec,mask,style,label):
    n = int(mask.sum())
    if not n:
        out(label,'n=0'); return
    z = rec['M1']
    e,a,v = [rec[k]==z for k in ('V'+style+'E','V'+style+'0','V1')]
    stages = [e&a&v, ~e&a&v, ~a&v, ~v]
    assert (sum(t.int() for t in stages)==1).all()
    first = ' '.join(pct(r) for r in rates(stages,mask))
    direct = ' '.join(pct(r) for r in rates([e,a,v],mask))
    dist = ' '.join(f'{r:.5f}' for r in rates([rec[k+'klM'] for k in ('V'+style+'E','V'+style+'0','V1')],mask))
    out(f'{label} n={n} stable-E/0/1/copy {first} hits-to-M1 {direct} KL-to-M1 {dist}')


def breakdown(rec,codes,dec,all_,late,ov):
    out('\nTIMING: stable=first at E, newly at L0, only at L1; return is E right but L0 wrong. KL nats vs own endpoint. r=raw t=tuned. shuffle0 exact expectation.')
    for tr in TRACKS:
        z = rec[tr+'1']
        strong = rec[tr+'strong']
        for sub,keep in [('all',all_),('inputs>=8',late),('strong',strong),('override',ov),('same',~ov)]:
            out(f'CONTROLS {tr} {sub} n={int(keep.sum())} bias/train-mode/test-last-id-ceiling',
                *(pct(r) for r in rates([rec[k]==z for k in ('bias',tr+'lookup',tr+'oracle')],keep)))
            for style in 'rt':
                report_timing(dec[tr+style],keep,f'{tr}{style} {sub}')
        for name,mask in groups(codes,z):
            for style in 'rt':
                report_timing(dec[tr+style],mask,f'{tr}{style} by-{tr}1 {name}')
            report_timing(dec[tr+'t'],mask&strong,f'{tr}t by-{tr}1-strong {name}')
            report_timing(dec[tr+'t'],mask&late,f'{tr}t by-{tr}1-inputs>=8 {name}')
        for name,mask in groups(codes,rec['cur']):
            for style in 'rt':
                report_timing(dec[tr+style],mask,f'{tr}{style} by-input {name}')
    out('\nBRIDGE holds M1 class fixed. Compare local V path through V1 then add copy vs full-readout M at every depth above.')
    for name,mask in [('all',all_),('strong',rec['Mstrong']),('inputs>=8',late),('override',ov),*groups(codes,rec['M1'])]:
        for style in 'rt':
            bridge(rec,mask,style,f'V{style}->M1 {name}')
    out('\nSAMPLED: group by actual next draw, not by winner. Hit, mean NLL nats at 0.85; M1 is NOT automatically correct here.')
    seq = [tr+s for tr in TRACKS for s in ('rE','r0','tE','t0','1')]
    for name,keep in [('all',all_),*groups(codes,rec['sample'])]:
        y = rec['sample']
        out(f'sample {name} n={int(keep.sum())}',*(f'{k}={pct(hit)}/{nll:.4f}' for k in seq for hit,nll in [rates([rec[k]==y,rec[k+"nll"]],keep)]))
    out('\nCROSS-STAGE TEST: E-only hits are not all stable. Overrides below are set by V1!=M1, not by a high copy-share cutoff.')
    for name,mask in [('all',all_),('inputs>=8',late),('strong',rec['Mstrong']),*groups(codes,rec['M1'])]:
        both = mask&ov
        if not both.any():
            out('overrides',name,'n=0'); continue
        keys = ('MrE','Mr0','MtE','Mt0')
        out(f'overrides {name} n={int(both.sum())}/{int(mask.sum())} {pct(float(ov[mask].double().mean()))}',
            *(f'{k}={pct(x)}' for k,x in zip(keys,rates([rec[k]==rec['M1'] for k in keys],both))),
            'Mt0-shuffle='+pct(rates([dec['Mt']['shuffle']],both)[0]))


def by_id(rec,m,codes,dec,ov):
    out('\nSPELLINGS: M1 winners by character; id char class n_M1 n_V1 n_sample override% Mr-stable(E/0/1) Mt-stable(E/0/1) Vt-stable(E/0/1 on V1). NA=no winner. Descriptive only.')
    def means(z,arrays):
        cnt = torch.bincount(z.flatten(),minlength=V)
        totals = [torch.bincount(z.flatten(),weights=x.double().flatten(),minlength=V) for x in arrays]
        return cnt, torch.stack(totals,1)/cnt.clamp(min=1)[:,None]
    nm, mm = means(rec['M1'],[ov]+[dec[a][b] for a in ('Mr','Mt') for b in ('E','L0','L1')])
    nv, mv = means(rec['V1'],[dec['Vt'][b] for b in ('E','L0','L1')])
    ns = torch.bincount(rec['sample'].flatten(),minlength=V)
    for j in nm.argsort(descending=True,stable=True).tolist():
        if not nm[j] and not nv[j]: continue
        name = [*GROUP,'other'][int(codes[j])]
        out(j,show(m.vocab[j]),name,int(nm[j]),int(nv[j]),int(ns[j]),
            ' '.join(map(pct,mm[j].tolist())) if nm[j] else 'NA',
            ' '.join(map(pct,mv[j].tolist())) if nv[j] else 'NA')


class Bootstrap:
    """Use the same draws for both terms, systems and all inequalities."""
    def __init__(self):
        g = torch.Generator().manual_seed(BOOT_SEED)
        a = torch.randint(NTEST,(REPS,NTEST),generator=g)
        self.w = torch.zeros(REPS+1,NTEST,dtype=torch.float64)
        self.w[0] = 1
        self.w[1:].scatter_add_(1,a,torch.ones_like(a,dtype=torch.float64))
        assert (self.w.sum(1)==NTEST).all()

    def avg(self,x,mask):
        per_poem = (x.double()*mask).sum(1)
        denom = mask.double().sum(1)
        return (self.w @ per_poem)/(self.w @ denom)


def ci(x):
    lo,hi = torch.quantile(x[1:],torch.tensor([.025,.975],dtype=torch.float64))
    return float(x[0]),float(lo),float(hi)


def interval(x,kind):
    u,l,h = ci(x)
    if kind=='pp': return f'{100*u:+.2f} pp [{100*l:+.2f}, {100*h:+.2f}]'
    if kind=='pct': return f'{pct(u)} [{pct(l)}, {pct(h)}]'
    return f'{u:.5f} [{l:.5f}, {h:.5f}]'


def verdict(rec,codes,dec,all_,late,ov):
    out(f'\nPREREGISTERED TESTS: {REPS} paired whole-poem bootstrap resamples seed={BOOT_SEED}, central 95%, maps and shuffle frequencies held fixed.')
    out('thresholds: H1 75% and +8 pp; H2 15%, 50% and +10 pp; H3 +10 pp; H4 +5 pp and 20%; n>=500 in >=100 poems per decision subset')
    boot = Bootstrap()
    avg = boot.avg
    def check(name,x,bar,kind,*masks):
        supports = [(int(s.sum()),int(s.any(1).sum())) for s in masks]
        power = all(a>=500 and b>=100 for a,b in supports)
        passes = power and ci(x)[1]>=bar
        out(f'{name} {interval(x,kind)} lower>= {100*bar:.2f} {kind} steps/poems={supports} power={power} PASS={passes}')
        return passes
    def extra(name,x,kind='pct'):
        out('estimate',name,interval(x,kind))
    vt,mt,mr = dec['Vt'],dec['Mt'],dec['Mr']
    lookup_ok = rec['Vlookup']==rec['V1']
    h1a = check('H1a Vt0 hit',avg(vt['L0hit'],all_),.75,'pct',all_)
    extra('V lookup',avg(lookup_ok,all_))
    h1b = check('H1b Vt0 minus lookup',avg(vt['L0hit'].double()-lookup_ok.double(),all_),.08,'pp',all_)
    h2a = check('H2a pointer override',avg(ov,all_),.15,'pct',all_)
    h2b = check('H2b Mt0 hit on override',avg(mt['L0hit'],ov),.50,'pct',ov)
    extra('Mt0 shuffle on override',avg(mt['shuffle'],ov))
    h2c = check('H2c Mt0 minus shuffle on override',avg(mt['L0hit'].double()-mt['shuffle'],ov),.10,'pp',ov)
    grps = dict(groups(codes,rec['M1']))
    a,b = grps['person'],grps['stop']
    h3 = check('H3 Mt E-stable person minus stop',avg(mt['E'],a)-avg(mt['E'],b),.10,'pp',a,b)
    extra('Mr0 hit',avg(mr['L0hit'],all_)); extra('Mt0 hit',avg(mt['L0hit'],all_))
    h4a = check('H4a Mt0 minus Mr0',avg(mt['L0hit'].double()-mr['L0hit'].double(),all_),.05,'pp',all_)
    kr,kt = avg(mr['KL0'],all_),avg(mt['KL0'],all_)
    extra('Mr0 KL',kr,'nats'); extra('Mt0 KL',kt,'nats')
    h4b = check('H4b M0 relative KL reduction',1-kt/kr,.20,'pct',all_)
    tests = [h1a and h1b,h2a and h2b and h2c,h3,h4a and h4b]
    scored = sum(tests)
    label = 'SUPPORTED' if scored==4 else ('REFUTED' if scored==0 else 'PARTIALLY SUPPORTED')
    status(f'VERDICT {label} {scored}/4 H1 H2 H3 H4={tests}')
    out('\nSensitivity estimates; do not decide bars.')
    for k in TRACKS:
        d = dec[k+'t']
        gs = dict(groups(codes,rec[k+'1']))
        for g,mask in [('all',all_),*gs.items()]:
            extra(f'{k}t E-stable {g}',avg(d['E'],mask))
            extra(f'{k}t by-L0 {g}',avg(d['L0hit'],mask))
        for key,q in [('strong',rec[k+'strong']),('inputs>=8',late)]:
            a,b = gs['person']&q,gs['stop']&q
            extra(f'{k}t E person-stop {key}',avg(d['E'],a)-avg(d['E'],b),'pp')
            if k=='V':
                extra('Vt0 minus lookup '+key,avg(d['L0hit'].double()-lookup_ok.double(),q),'pp')
            else:
                extra('override '+key,avg(ov,q))
                extra('Mt0 minus shuffle on override '+key,avg(d['L0hit'].double()-d['shuffle'],q&ov),'pp')
                extra('Mt0 minus Mr0 '+key,avg(d['L0hit'].double()-mr['L0hit'].double(),q),'pp')
                extra('M0 relative KL reduction '+key,1-avg(mt['KL0'],q)/avg(mr['KL0'],q))
    return label


def main():
    status('D95 layer by layer lens | 20261225-burn-D95 | D47 stock reused | 2026-12-25')
    for file,expected in ((WEIGHTS,EXPECTED),(CORPUS,D47_SHA),(RUN/'PREREG.md',REG_SHA)):
        digest = sha(file)
        gate(digest==expected, f'SHA256 start {file.name} {digest}')
    for p in (Path(__file__),RUN.parents[1]/'tools/common.py',WEIGHTS.parents[2]/'daughter.py',WEIGHTS.with_name('config.json')):
        out('source SHA256',p.name,sha(p))
    m = load(threads=1)
    torch.set_grad_enabled(False)
    gate(torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==torch.float64,
         f'CPU threads=1 float64 load; torch {torch.__version__} python {sys.version.split()[0]}')
    gate((len(m.vocab),m.c['layers'],m.c['heads'],m.c['width'])==(V,2,2,D) and m.id['＊']==1 and m.id['~']==0,
         '384 chars, 2 layers, 2 heads, 128 width, mask id 1')
    gate(bool((m.W['bias']==m.W['bias'][0]).all()),'bias identical across positions')
    versions = {k:w._version for k,w in m.W.items()}
    code = classmap(m)
    train,val,test = splits(m)
    read = Reader(m,torch.float64)
    check_reader(m,read,train)
    status('frozen train/validation states; KL at unit temperature; sample NLL at 0.85')
    trdata = cache(m,read,train)
    vdata = cache(m,read,val)
    LUT = {k:lookup(trdata['ids'],trdata[k].argmax(-1)) for k in TRACKS}
    fitread = Reader(m,torch.float32)
    out('affine diagnostic float32 fits, float64 scoring; permutation seed', FIT_SEED, 'batch', BATCH, 'Adam LR', LR)
    maps = {(k,s):fit(fitread,trdata,vdata,k,s) for k in TRACKS for s in STAGES}
    del trdata,vdata,fitread
    check_causal(m,read,maps,val)
    status('held-out readouts')
    rec = evaluate(m,read,test,maps)
    for k in TRACKS:
        rec[k+'lookup'] = LUT[k][rec['cur']]
    dec = {k+s:decision(rec,k,s) for k in TRACKS for s in 'rt'}
    ov = rec['M1']!=rec['V1']
    all_ = torch.ones_like(ov)
    late = (torch.arange(T)>=7)[None,:].expand_as(ov)
    status(f'test {NTEST} poems {NTEST*T} decisions; {int(ov.sum())} overrides of {int(ov.numel())}')
    result = verdict(rec,code,dec,all_,late,ov)
    breakdown(rec,code,dec,all_,late,ov)
    by_id(rec,m,code,dec,ov)
    ritual = poem(m,20261225)
    (RUN/'poem.txt').write_text(ritual+'\n',encoding='utf8')
    out('\nRitual stock seed=20261225 bare ~ n=80 temperature=0.85, poem.txt SHA256',sha(RUN/'poem.txt'))
    out(ritual)
    gate(all(not w.requires_grad and w.grad is None and w._version==versions[k] for k,w in m.W.items()),
         'model tensor versions unchanged; no model gradients or model optimizer')
    gate(sha(CORPUS)==D47_SHA and sha('PREREG.md')==REG_SHA,'D47 and original prereg unchanged')
    digest = sha(WEIGHTS)
    gate(digest==EXPECTED,'SHA256 end model.safetensors '+digest)
    status('D95 COMPLETE | '+result+' | all integrity gates passed')


if __name__ == '__main__':
    with open(RUN/'output.txt','w',encoding='utf8') as log:
        main()
