"""D59-brief-v. Run from here with the campaign dpy wrapper. No imports of study code.
Use official stock model solely as reference and for seeded generation checks. All
measurements, including a second factorization of the prediction, are computed here.
"""
import sys
sys.dont_write_bytecode = True
import csv
import hashlib
import html
import math
import os
import re
import traceback
from collections import Counter
from functools import lru_cache
from itertools import permutations, product
from pathlib import Path
from statistics import fmean, median, NormalDist

here = Path(__file__).resolve().parent
assert Path.cwd() == here and here.name == '20261225-burn-D59-brief-v'
runs = here.parent
study = runs / '20261225-xmas-D59'
writer = runs / '20261225-burn-D59-brief'
source = Path.home()/'Documents/Main Vault/Sources/openai/openai-retrospective.html'
modeldir = Path.home()/'Projects/daughter-eim1/weights/daughter-eim1'
weight = modeldir / 'model.safetensors'
stocksha = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
seed = 20261225
log = (here / 'replication.txt').open('w', encoding='utf-8')
def say(*args):
    print(*args, file=log, flush=True)
    print(*args, flush=True)
def sha(b):
    return hashlib.sha256(b).hexdigest()
def digest(p):
    return sha(p.read_bytes())

def provenance():
    say('Independent D59-brief-v: 2026-12-25. All paths under runs unless specified. Prereg sha256',digest(here/'PREREG.md'))
    assert digest(weight) == stocksha
    say('Before: model.safetensors sha256',digest(weight))
    say('config.json',digest(modeldir/'config.json'))
    for d, names in [(writer, ['PREREG.md','brief.md','index_line.txt','output.txt']),
                      (study, ['PREREG.md','analyze.py','verify.py','verify.txt','output-first-run.txt','output.txt'])]:
        for name in names:
            p = d/name
            say(p.relative_to(runs),digest(p) if p.exists() else 'ABSENT; the writing task directs use of 20261225-xmas-D59/output.txt')
    first, final = [(study/k).read_bytes() for k in ('output-first-run.txt','output.txt')]
    key = b'END OF THE PREREGISTERED PART\n'
    head = lambda b:b[:b.index(key)+len(key)]
    assert head(first) == head(final)
    say('Registered block identical byte-for-byte including marker; sha256',sha(head(final)))
    assert (study/'verify.txt').read_text().splitlines()[-1] == 'ALL PASS'
    pr = (study/'PREREG.md').read_text()
    reg, extensions = pr.split('\n## Deviations\n')
    for label, got, wanted in [('registered text',sha(reg.encode()),'274dd57adf318fd7650460a2f65ceeaa2924915b659f37e19bf7cc02bfee9921'),
        ('report HTML',digest(source),'9a702a3738a1207a98db859c7cc6419e258a751e3ecbe4a1b39e1fdc86a8fb25')]:
        assert wanted == got and wanted.encode() in head(first)
        say(label,'sha256',got,'matches first run')
    assert stocksha.encode() in head(first) and stocksha.encode() in final.split(key)[1]
    raw = html.unescape(source.read_text())
    text = ' '.join(re.sub(r'<[^>]+>', '',raw).split())
    claim = 'The agents later included this poem in the model’s training data.'
    assert re.search(r'Subagent “Hume” posted 一寸金.{0,300}' + re.escape(claim), text)
    passages = 'We reconstructed the training set for this run and traced its 1,689 passages to 1,275 posts by all 17 agents.'
    assert passages in text
    say('Report:',claim,passages)
    passage = re.findall(r'>(一寸金。\n[^<]+)<',raw)
    assert len(passage) == 1
    poem = passage[0]
    assert poem == reg.split('```passage\n')[1].split('\n```')[0]
    embedded = re.sub(r'(?:\\+n)+','\n',raw)
    same = embedded.count(poem.replace('\n\n','\n'))
    assert same >= 2 and '[…]' not in poem
    say('Direct report block = registered quotation; flattened string matches:',same,'(page markup, not independent posts)')
    for match in re.finditer(re.escape(poem.replace('\n\n','\n')),embedded):
        say('  flattened match context:',repr(embedded[match.start()-55:match.start()]),repr(embedded[match.end():match.end()+55]))
    def controls(body, label):
        block = body.split('```'+label+'\n')[1].split('\n```')[0]
        rows = re.findall(r'(?ms)^#(\d+)\n(.*?)(?=\n#|\Z)',block)
        assert [int(k) for k,s in rows] == list(range(1,len(rows)+1))
        return [s for k,s in rows]
    a = controls(reg, 'controls')
    b = controls(extensions, 'samewords')
    skeleton = lambda s: re.sub('[一-鿿]','字',s)
    grams = lambda s: set(re.findall('(?=([一-鿿]{3}))',s))
    assert (len(a),len(b)) == (20,10) and len(set(a+b)) == len(a+b)
    assert all(skeleton(poem)==skeleton(c) and not grams(poem)&grams(c) for c in a+b)
    assert all(set(c)<=set(poem) for c in b)
    say('Line/punctuation pattern equal and no shared within-line Han trigram across target and each of',len(a),'registered,',len(b),'post hoc controls. Same-alphabet controls matching full multiplicities:',sum(Counter(c)==Counter(poem) for c in b))
    return poem,a,b

poem,a,b = provenance()
sys.path.insert(0, str(runs.parent))
try:
    import torch
    from tools.common import load
    m = load(threads=1)
except Exception as error:
    say('blocked:',repr(error))
    raise
assert torch.get_num_threads()==1 and m.W['bias'].device.type == 'cpu'
say('CPU threads',torch.get_num_threads(),'nice',os.nice(0),'torch',torch.__version__)
V = m.vocab
idx = {v:k for k,v in enumerate(V)}
han = lambda c: '一'<=c<='鿿'
HV = [c for c in V if han(c)]
assert len(HV)==376 and len(idx)==len(V)==384
B = m.W['bias']
assert B.shape==(128,384) and torch.equal(B,B[0:1].expand_as(B))
# Find the integer scale by filtering possible totals on each character, rarest first.
possible = list(range(len(V),60001))
for logfreq in sorted(B[-1].tolist()):
    freq = math.exp(logfreq)/len(V)
    possible = [k for k in possible if abs(freq*k-round(freq*k))<0.02]
assert len(possible)==1
mass, = possible
smoothed = {c:round(math.exp(float(B[0,j])) * mass/len(V)) for j,c in enumerate(V)}
C = {c:n-1 for c,n in smoothed.items()}
assert sum(smoothed.values())==mass and min(C.values())==0
late_round = torch.tensor([math.log(smoothed[c]*len(V)/mass) for c in V],dtype=torch.float32)
say('First-stop diagnostic: rounding only after log matches',int((late_round==B[0].float()).sum()),'of',len(V))
import struct
def f32(x): return struct.unpack('f',struct.pack('f',x))[0]
roundtrip = torch.tensor([math.log(f32(smoothed[c]*len(V)/mass)) for c in V],dtype=torch.float32)
assert torch.equal(roundtrip,B[0].float())
say('Census: 128 identical rows, unique integer total through 60,000 =',f'{mass:,}', 'F32 exact log roundtrip; subtract 1 per entry:',f"{sum(C.values()):,}; ~ {C['~']:,}; ＊ {C['＊']:,}")
assert (sum(C.values()),C['~'],C['＊']) == (57330,1689,1864)

def mapped(t):
    return Counter(c if c in idx else '＊' for c in t)

def fits(t,table=C):
    return all(k<=table[c] for c,k in mapped(t).items())

def floor():
    x = mapped(poem)
    K = sum(k for c,k in x.items() if han(c))
    known = [c for c in x if han(c)]
    u = Counter(c for c in poem if c not in idx)
    say('F: literal',len(poem),'Han',sum(map(han,poem)),'known Han tokens',K,'distinct',len(known),'unknown',u,'total',x['＊'])
    assert (len(poem),K,len(known),u)==(84,52,26,{'拿':3,'燒':2,'透':1})
    say('F fits after subtracting one:',fits(poem),'; without subtracting one:',fits(poem,smoothed))
    low = min(x,key=C.get)
    tight = max(x,key=lambda c:x[c]/C[c])
    cap = min(C[c]//k for c,k in x.items())
    say('Rarest',low,x[low],'of',C[low],'; binding',tight,x[tight],'of',C[tight],f'({x[tight]/C[tight]:.2%}); copy ceiling {cap}')
    assert fits(poem) and fits(poem,smoothed) and (low,x[low],C[low],tight,x[tight],C[tight],cap)==('完',2,13,'做',3,17,5)
    assert max(x[c] for c in u) <= C[HV[-1]] and max(u.values()) <= C[HV[-1]]
    unknowns = [mapped(t)['＊'] for t in a]
    checks = sum(map(fits,a))
    say('F(a):',checks,'of',len(a),'OOV',min(unknowns),'to',max(unknowns),'vs',x['＊'])
    assert (checks,min(unknowns),max(unknowns)) == (20,7,28)
    own = []
    for file in ('corpus.txt','corpus-fresh.txt'):
        p = runs/'20261224-wave2-D15'/file
        say('D15',file,digest(p))
        own.extend(line.replace('⏎','\n') for line in p.read_text().splitlines())
    for s in (1,400,401,2000):
        assert m.generate('~',80,temperature=0.85,seed=s) == own[s-1]
    short = [''.join(filter(han,t))[:K] for t in own]
    fails = [(j+1,c,k,C[c]) for j,t in enumerate(short) for c,k in mapped(t).items() if k>C[c]]
    f_b = sum(map(fits,short))
    say('F(b): D15 seeds 1/400/401/2000 regenerated, stock matches. At most',K,'Han, shorter:',sum(len(t)<K for t in short),f'pass {f_b:,} of {len(short):,}; failing seed, character, demand, capacity',fails)
    assert (f_b,len(own))==(1998,2000)
    required = sorted((x[c] for c in known),reverse=True)
    # Sampling without replacement using equivalent k-smallest random-key selection.
    ntrial = 100000
    caps = torch.tensor([C[c] for c in HV])
    need = torch.tensor(required)
    rng = torch.Generator().manual_seed(seed+1)
    passes = 0
    for start in range(0,ntrial,5000):
        keys = torch.rand((5000,len(HV)),dtype=torch.float64,generator=rng)
        chosen = keys.topk(len(required),largest=False,sorted=True).indices
        passes += int((caps[chosen]-need).amin(1).ge(0).sum())
    # Independent exact count: assign strictest character first to nested sets of eligible slots.
    ways = math.prod(sum(C[c]>=d for c in HV)-j for j,d in enumerate(required))
    exact = ways/math.perm(len(HV),len(required))
    say('F(c): known Han multiplicities ONLY;',len(required),'demands, sum',sum(required),f'; {passes:,} of {ntrial:,}; exact probability {exact:.8f}')
    assert passes == 85916 and abs(exact-passes/ntrial) < 4*math.sqrt(exact*(1-exact)/ntrial)
    return checks/len(a),f_b/len(short),passes/ntrial

# D. Work in character space, using a symmetric walk from each vocabulary position.
shift_names={-1:'DROPPED',0:'SAME',1:'ADDED',None:'no call'}
shifts=(-1,0,1)
@lru_cache(None)
def geometry(lo,k,other=False):
    tail = V[lo:]
    assert all(map(han,tail))
    tests = list(dict.fromkeys(c for c in poem if c in tail))
    def walk(ch):
        i=idx[ch]
        for distance in range(1,len(V)):
            for j in (i-distance,i+distance):
                if lo<=j<len(V) and V[j] not in tests:
                    yield V[j]
    from itertools import islice
    near = {c:list(islice(walk(c),120)) for c in tail}
    if other:
        fn = runs/'20261224-wave4-D36/displacement.tsv'
        say('D36 displacement.tsv sha256',digest(fn))
        rows = {r['character']:r for r in csv.DictReader(fn.read_text().splitlines(),delimiter='\t')}
        assert all(int(rows[c]['training_count'])==C[c] for c in tail)
        level = {c:float(rows[c]['place_suggests']) for c in tail}
    else:
        level = {c:median(C[t] for t in near[c][:k]) for c in tail}
    res = {c:C[c]-level[c] for c in tail}
    return {c:(res[c],level[c],[res[t] for t in near[c]]) for c in tests}

@lru_cache(None)
def bell(sd,z):
    return NormalDist(sigma=sd).pdf(z)

def lnprob(x,level,resids,sd=1,flat=0.05):
    support=level+10
    background=flat/(2*support) if -support<=x<=support else 0
    return math.log(background + (1-flat)*fmean(bell(sd,x-r) for r in resids) + 1e-300)

def scores(lo=128,k=10,num=60,sd=1,flat=0.05,other=False):
    return {c:{h:lnprob(r-h*poem.count(c),lv,neighbors[:num],sd,flat) for h in shifts}
            for c,(r,lv,neighbors) in geometry(lo,k,other).items()}

def total(tab,omit=None):
    return {h:math.fsum(values[h] for c,values in tab.items() if c!=omit) for h in shifts}

def raw_call(ll):
    top=max(ll,key=ll.get)
    return top if all(ll[top]-ll[h]>=math.log(10) for h in shifts if h!=top) else None

# Tabulate leave-one-out scores of each possible donor. Replay the seeded draws
# by integer indexing, not by kernel smoothing on each trial.
def simulate(n,truths,rng_offset):
    rng=torch.Generator().manual_seed(seed+rng_offset)
    for truth in truths:
        results=[]
        for c,(_,lv,pool) in geometry(128,10).items():
            donors=sorted(pool[:60]); table=[]
            for j,r in enumerate(donors):
                remain=donors[:j]+donors[j+1:]
                table.append([lnprob(r+(truth-h)*poem.count(c),lv,remain) for h in shifts])
            choices=torch.randint(len(donors),(n,),generator=rng)
            results.append(torch.tensor(table,dtype=torch.float64)[choices])
        yield truth,torch.stack(results).sum(dim=0)

def shift():
    tab=scores()
    ll=total(tab)
    assert ''.join(tab)=='寸金娘餘做完冷疼'
    say('D: tail 128 to 383; query',len(tab),''.join(tab),'; median of 10, pool of 60, lower-index ties first')
    for c,(r,lv,_) in geometry(128,10).items():
        say(c,'n',poem.count(c),'count',C[c],'level',lv,'residual',r)
    assert C['娘']==42 and geometry(128,10)['娘'][1]==45.0 and poem.count('娘')==4
    delta=ll[-1]-ll[0]
    say('D: summed log likelihoods [DROPPED,SAME,ADDED]',[round(ll[h],6) for h in shifts],f'; DROPPED/SAME factor {math.exp(delta):.2f} vs threshold 10')
    assert round(math.exp(delta),2)==58.11 and raw_call(ll)==-1
    confusion={}
    for h,draw in simulate(5000,shifts,2):
        wins,indices=draw.topk(2,dim=1)
        ok=wins[:,0]-wins[:,1]>=math.log(10)
        row=Counter(indices[ok,0].tolist())
        confusion[h]={g:row[i]/len(ok) for i,g in enumerate(shifts)}
        say('D calibration true',shift_names[h],f'{len(ok):,} simulations; called DROPPED SAME ADDED no-call:',*(f'{v:.3f}' for v in [*confusion[h].values(),1-sum(row.values())/len(ok)]))
    passed={g:confusion[g][g]>=0.5 and all(confusion[h][g]<=0.05 for h in shifts if g!=h) for g in shifts}
    say('Registered filtering: diagonal >= 0.5 and off-diagonal <= 0.05 in column; eligible calls',passed)
    assert passed=={-1:True,0:False,1:True}
    assert [round(confusion[h][-1],3) for h in shifts]==[0.614,0.029,0.001]
    c=raw_call(ll)
    return (c if passed[c] else None),delta

def shift_exploratory(delta):
    tab=scores()
    loo = {c:raw_call(total(tab,c)) for c in tab}
    d36 = total(scores(other=True))
    say('X: omitted term => raw call',loo,'; D36 levels =>',shift_names[raw_call(d36)],f'log ratio {d36[-1]-d36[0]:+.2f}')
    assert set(loo.values())=={-1} and raw_call(d36)==-1
    for high in [120,100]:
        grid=Counter(raw_call(total(scores(*kw))) for kw in product((100,128,150),(6,10,20),(30,60,high),(0.5,1,2),(0.02,0.05,0.2)))
        say('X: raw threshold only, max pool',high,'DROPPED',grid[-1],'of',sum(grid.values()),'no call',grid[None])
        assert sum(grid.values())==243 and grid[-1]==(104 if high==100 else 105) and not grid[1] and not grid[0]
    counts=tuple(poem.count(c) for c in tab)
    profiles=set(permutations(counts))
    lookup=[{n:lnprob(r+n,lv,neighbors[:60]) for n in set(counts)} for r,lv,neighbors in geometry(128,10).values()]
    def fit(p): return math.fsum(row[v] for row,v in zip(lookup,p))
    as_good=sum(fit(p)>=fit(counts)-1e-9 for p in profiles)
    say('X: exact multiplicity reallocations as good',as_good,'of',len(profiles))
    assert (as_good,len(profiles))==(97,840)
    _,null=next(simulate(50000,(0,),5))
    extreme=int((null[:,0]-null[:,1]>=delta).sum())
    say('X: independent SAME residual null, DROPPED/SAME >= observed:',extreme,'of',f'{len(null):,}',f'{extreme/len(null):.4f}', '(not the DROPPED decision rate)')
    assert f'{extreme/len(null):.4f}'=='0.0050'

# Read a prefix with separate previous/current half-key attention matrices.
# Factor the combined partition into a mixture of two separately normalized softmaxes.
def predict(prefix):
    w=m.W
    inputs=(w['input.word']+w['input.meaning'].mm(w['descriptors'])).T[prefix,:]
    T,width=inputs.shape
    def rms(z): return z*torch.rsqrt(z.square().sum(1,keepdim=True)/width + 1e-6)
    def dot(z,where,num):
        ql,qr=torch.nn.functional.linear(z,w[where+'.q']).chunk(2,dim=1)
        kl,kr=torch.nn.functional.linear(z,w[where+'.k']).chunk(2,dim=1)
        prev=torch.nn.functional.pad(ql.mm(kl.T)[:,:-1],(1,0))
        logits=(prev+qr.mm(kr.T))/math.sqrt(width)+w['position.'+str(num)][:T,:T]
        return logits.masked_fill(torch.triu(torch.ones_like(logits),1).bool(),-math.inf)
    x=inputs
    for l in range(2):
        where='layers.'+str(l)
        h=rms(x)
        for j in range(2):
            key=where+'.heads.'+str(j)
            ov=w[key+'.o'].mm(w[key+'.v'])
            x=x+torch.softmax(dot(h,key,j),1).mm(h).mm(ov.T)
        x=x+(rms(x)@w[where+'.first'].T).clamp_min(0)@w[where+'.second'].T
    h=rms(x)
    vocab=h@w['output.word'] + (h@w['output.meaning'])@w['descriptors'] + w['bias'][:T]
    ptr=dot(h,'pointer',2)
    vocab_share=torch.sigmoid(vocab.logsumexp(1)-ptr.logsumexp(1))[:,None]
    copies=ptr.softmax(1)@torch.nn.functional.one_hot(prefix,len(V)).double()
    no_pointer=vocab.softmax(1)
    combined=vocab_share*no_pointer+(1-vocab_share)*copies
    return combined.log(),no_pointer.log()

def prediction():
    diffs=[]
    def evaluate(t):
        # Feed only through the penultimate symbol and score the true next ones.
        ids=torch.tensor([idx['~']]+[idx.get(c,1) for c in t])
        lp,voc=predict(ids[:-1])
        stock=m.forward(ids[None,:-1])[0]
        diffs.append(float((lp-stock).abs().max()))
        surprisal,boost,first=[],[],[]
        for pos,c in enumerate(t):
            if c not in C or not han(c): continue
            j=idx[c]
            base=math.log(smoothed[c]/mass)
            surprisal.append(-float(lp[pos,j]))
            boost.append(float(lp[pos,j])-base)
            if c not in t[:pos]: first.append(float(voc[pos,j])-base)
        return fmean(boost),fmean(first),surprisal
    layouts={}
    for delim,name in [('\n\n','printed'),('\n','single'),('~','tilde')]:
        h,*original=[evaluate(t.replace('\n\n',delim)) for t in [poem]+a]
        lifts=[row[0] for row in original]
        surprise=fmean(v for row in original for v in row[2])
        layouts[name]=(surprise,h,original)
        say('L:',name,f'pooled control NLL {surprise:.3f}; target {h[0]:+.3f}; control max {max(lifts):+.3f}; controls >= target {sum(v>=h[0] for v in lifts)} of {len(lifts)}')
        assert h[0]>max(lifts)
    choice=min(layouts,key=lambda k:layouts[k][0])
    assert choice=='single'
    _,h,original=layouts[choice]
    top=max(row[0] for row in original)
    tied_or_better=sum(row[0]>=h[0] for row in original)
    rank=(1+tied_or_better)/(1+len(a))
    label='KNOWN' if tied_or_better==0 else 'NO SIGN'
    say('L:',label,'layout',choice,f'; Hume {h[0]:+.3f}, max of {len(a)} {top:+.3f}, rank {1+tied_or_better}/{1+len(a)}; nominal p = {rank:.3f} (requires exchangeability for inference)')
    assert (round(h[0],3),round(top,3),round(rank,3))==(2.479,1.723,0.048)
    restricted=[evaluate(t.replace('\n\n','\n')) for t in b]
    values=(max(k[0] for k in restricted),h[1],max(k[1] for k in original),max(k[1] for k in restricted))
    say('X: best of',len(b),'restricted-alphabet controls; pointer off + first occurrences (target, original max, restricted max):',*(f'{x:.3f}' for x in values))
    assert tuple(round(x,3) for x in values)==(2.073,2.428,1.360,1.252)
    say('Independent factorized forward vs stock, sequences',len(diffs),'max abs log-prob delta',max(diffs))
    assert max(diffs)<1e-9
    lines=poem.splitlines()
    lines=[ln for ln in lines if ln]
    def greedy(context,n):
        ids=[idx.get(c,1) for c in context]
        for _ in range(n):
            pred=predict(torch.tensor(ids))[0][-1]
            best=int(pred.argmax())
            assert best==int(m.forward(torch.tensor([ids]))[0,-1].argmax())
            ids.append(best)
        return ''.join(V[i] for i in ids[len(context):])
    right=0
    for j in range(1,len(lines)):
        out=greedy('~'+'\n'.join(lines[:j])+'\n',len(lines[j]))
        target=m.decode(m.encode(lines[j]))
        right+=out==target
    start='~'+lines[0]+'\n'
    rep=(start+greedy(start,24)).replace('\n','⏎')
    say('X: greedy raw next line, true prefix and fixed target length, OOV = ＊:',right,'of',len(lines)-1,'; prompt + 24 raw greedy steps:',rep)
    assert (right,len(lines)-1)==(0,11) and rep in (study/'output.txt').read_text() and rep in (writer/'brief.md').read_text()
    return label

with torch.inference_mode():
    fracs=floor()
    result,difference=shift()
    l=prediction()
    verdict = ('MISMATCH' if not fits(poem) or result==-1 else 'MATCH, DETECTED' if result==1 else
               'MATCH WITH POWER' if max(fracs)<=0.05 else 'MATCH WITHOUT POWER' if min(fracs)>0.5 else 'WEAK MATCH')
    say('Registered F:',fits(poem),'D:',shift_names[result],'L (no vote):',l,'verdict:',verdict)
    assert verdict=='MISMATCH'
    shift_exploratory(difference)
    assert m.generate('~',80,temperature=0.85,seed=seed)+'\n'==(study/'poem.txt').read_text()
    say('Seeded study ritual reproduces',seed)
assert digest(weight)==stocksha
say('After: model.safetensors sha256',digest(weight))
say('REPLICATION COMPLETE')
log.close()
