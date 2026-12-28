"""Independent, full stock-based trace replay, D193-v. No source-run code imported."""
import sys
sys.dont_write_bytecode=True
import csv, hashlib, json, math, time
from pathlib import Path
from collections import Counter, defaultdict
sys.path.insert(0,str(Path.cwd().parents[1]))
from tools.common import load, WDIR, ROOT
import torch as t

t.set_num_threads(1)
t.set_default_dtype(t.float64)
t.set_grad_enabled(False)
base=Path('../20261227-burn-D193')
log=Path('replay.txt').open('w')
def say(*a):
    print(*a,flush=True); print(*a,file=log,flush=True)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
weight=Path(WDIR)/'model.safetensors'
t0=time.monotonic()
source={p.name:sha(p) for p in base.iterdir() if p.is_file()}
reported=(base/'output.txt').read_text()
initial=sha(weight)
say('D193-v model replay; verifier PREREG',sha(Path('PREREG.md')))
say('original weights before',initial,'stock code',sha(Path(ROOT)/'daughter.py'))
assert initial=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
assert reported.count(initial)==2 and sha(Path(ROOT)/'daughter.py') in reported
for name,h in sorted(source.items()):
    say('source',name,h)
    if name in ('analyze.py','trace.tsv','poem.txt','PREREG.md'):assert h in reported
assert reported.count(source['PREREG.md'])==2
m=load(threads=1)
assert t.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==t.float64
say('stock loaded CPU',t.__version__,'threads',t.get_num_threads(),m.embed.dtype)
bridge='清霜照舊橋寒燈隨舟遠'
assert all(ch in m.id for ch in bridge)
def han(c): return 0x4e00 <= ord(c) <= 0x9fff
def gen(s):return t.Generator().manual_seed(s)
def sample(z):
    z=z/0.85
    z[...,1]=-t.inf
    return z.softmax(-1)
def power(p):
    assert p.min()>=0
    v=p.pow(1/0.85)
    v[...,1]=0
    return v/v.sum(-1,keepdim=True)
def take(distr,rng):return int(t.multinomial(distr,1,generator=rng))

def classify(s):
    # Only classify the new suffix. The earlier ones are checked in order.
    c=s[-1]; q=len(s)-1
    if c in bridge:return 'bridge'
    if q>=12 and han(c) and s.count(c)==2:
        j=s.index(c)
        if 6<=q-j<=20 and han(s[j+1]): return 'eligible'
    if q==40: return 'timeout'
    return 'continue'
with (base/'trace.tsv').open(newline='') as f:
    rd=csv.DictReader(f,delimiter='\t'); rows=list(rd); fields=rd.fieldnames
assert len(rows)==6144
byq=defaultdict(list); cell=Counter(); accepted={}
for r in rows:
    assert r.keys()==dict.fromkeys(fields).keys() and None not in r.values()
    for k in ('seed','p','q','gap','third','cell_n','primary'):r[k]=int(r[k])
    s=r['text']=json.loads(r.pop('prefix_json'))
    assert s[0]=='~' and 1 not in m.encode(s) and 13<=len(s)<=41
    assert all(classify(s[:i])=='continue' for i in range(1,len(s)))
    assert classify(s)=='eligible' and s[-1]==r['X'] and s.index(s[-1])==r['p']
    assert (r['q'],r['A'],r['gap'],r['third'])==(len(s)-1,s[r['p']+1],len(s)-1-r['p'],len(s)+len(bridge)+1)
    assert han(r['B']) and r['B'] not in r['A']+r['X']+bridge and not set(s)&set(bridge)
    assert next(ch for ch in m.vocab if han(ch) and ch not in s+r['B']+bridge)==r['sham']
    cell[r['X'],r['gap']]+=1; byq[r['q']].append(r); accepted[r['seed']]=s
for r in rows:
    assert r['cell_n']==cell[r['X'],r['gap']] and r['primary']==int(r['cell_n']>=12)
start=193270001; last=rows[-1]['seed']; assert start<=last<start+12288
assert len(accepted)==len(rows) and list(accepted)==sorted(accepted) and min(accepted)>=start
assert len(set(accepted.values()))==len(rows)
miss=[s for s in range(start,last+1) if s not in accepted]
say('prefix layouts verified',len(accepted),'unique; missing seeds to rescreen',len(miss),'range',start,last)
err=defaultdict(float); ncomp=Counter(); count=Counter()
def check(label,a,b):
    diff=float((a-b).abs().max())
    assert math.isfinite(diff) and diff<1e-9,(label,diff)
    err[label]=max(err[label],diff)

def compare(batch,data):
    for key,val in data.items():
        old=t.tensor([float(r[key]) for r in batch])
        assert val.shape==old.shape
        check(key,val,old); ncomp[key]+=len(batch)
# Record the hidden state going into the stock score call without altering any outputs.
orig=m._scores
hidden=[]
def capture(h,name,k):
    if name=='pointer':hidden.append(h)
    return orig(h,name,k)

def stock(ids):
    cache={}; m._scores=capture
    try: lp=m.forward(ids,cache)
    finally: m._scores=orig
    h=hidden.pop(); assert not hidden
    ptr=cache['copy'][:,-1]; g=ptr.sum(-1)
    # Stock g is primary. Check the alternate half-product reduction used in D193
    # directly on stock hidden rows (no layer replay or source-run imports).
    v=h[:,-1]@m.unembed.T+m.W['bias'][ids.size(1)-1]
    prod=(h@m.W['pointer.k'].T)*(h[:,-1]@m.W['pointer.q'].T).unsqueeze(1)
    left,right=prod.chunk(2,dim=-1)
    score=right.sum(-1)+t.nn.functional.pad(left[:,:-1].sum(-1),(1,0))
    score=score/math.sqrt(h.size(-1))+m.W['position.2'][ids.size(1)-1,:ids.size(1)]
    rebuilt=(score.logsumexp(-1)-v.logsumexp(-1)).sigmoid()
    check('gate_vs_stock',rebuilt,g)
    count['gates']+=len(ids)
    return lp,ptr

def unmix(lp,slots,ids):
    raw=lp[:,-1].exp()
    vocab=raw.scatter_add(1,ids,-slots)
    check('joint_mass',vocab.sum(1)+slots.sum(1),1)
    assert vocab.min()>0
    return raw,vocab

# B proposal: bare X, remove observed pointer payouts, mask, then power transform.
xs=sorted({r['X'] for r in rows})
ids=t.tensor([m.encode('~'+x) for x in xs])
_,bare=unmix(*stock(ids),ids)
ban=t.tensor([not han(c) or c in bridge for c in m.vocab]); bare[:,ban]=0
options=dict(zip(xs,bare))
for r in rows:
    w=options[r['X']].clone(); w[m.encode(r['A']+r['X'])]=0
    i=take(power(w),gen(1930000000+r['seed']))
    assert m.vocab[i]==r['B']
say('B and absent-cue proposals verified',len(rows),'unique X',len(xs),'cells',len(cell))

def early(batch):
    ids=t.tensor([m.encode(r['text']) for r in batch])
    nr,L=ids.shape; ar=t.arange(nr); slot=t.tensor([r['p']+1 for r in batch]); A=ids[ar,slot]
    lp,c=stock(ids)
    # All seeds conditional on accepted prefix: draw again using the causal earlier
    # rows in one teacher-forced pass. Do NOT draw from the stopped row.
    prior=sample(lp[:,:-1])
    for n,r in enumerate(batch):
        rng=gen(r['seed']); replay=[take(v,rng) for v in prior[n]]
        assert replay==ids[n,1:].tolist(),r['seed']
        count['draws_eligible']+=len(replay)
    raw,v=unmix(lp,c,ids); on=sample(lp[:,-1]); g=c.sum(1)
    check('power_vs_sampler',power(raw),on)
    equal=v.scatter_add(1,ids,(g[:,None]/L).expand_as(ids))
    cols={'on':on[ar,A],'voc':power(v)[ar,A],'uniform':power(equal)[ar,A],
          'slot':c[ar,slot],'g2':g,'copyA':(raw-v)[ar,A],'raw_match':raw[ar,A]}
    for key,seedoff in [('shuf',2930000000),('shuf2',3930000000)]:
        # Rotate the slot masses instead of the label list; order of the average is immaterial.
        perm=t.stack([t.randperm(L,generator=gen(r['seed']+seedoff)) for r in batch])
        target=ids.gather(1,perm).unsqueeze(1).expand(nr,L,L)
        shifted=t.stack([c.roll(k,dims=1) for k in range(L)],1)
        mix=v[:,None,:].expand(nr,L,-1).scatter_add(2,target,shifted)
        check('cyclic_mean_raw',mix.mean(1),equal)
        pr=power(mix)
        cols[key]=pr.mean(1)[ar,A]
        if key=='shuf':cols['shuf_tv']=(on[:,None]-pr).abs().sum(2).mean(1)/2
    # Swaps: change only the two receiving characters' total masses by their difference.
    delta=c[ar,slot][:,None]-c
    mix=raw[:,None].expand(nr,L,-1).clone()
    mix[ar[:,None],t.arange(L),A[:,None]]-=delta
    mix[ar[:,None],t.arange(L),ids]+=delta
    check('swap_conservation',mix.sum(-1),1)
    pr=power(mix); cols['swap']=pr.mean(1)[ar,A]; cols['swap_tv']=(on[:,None]-pr).abs().sum(2).mean(1)/2
    count['variants_per_kernel']+=L*nr
    compare(batch,cols)

def probes(batch):
    def page(r,pair,tail,end):
        seq=list(r['text']+'?'+tail+r[end]);seq[r['p']+1]=r[pair[0]];seq[r['q']+1]=r[pair[1]]
        assert seq.count(r['X'])==(3 if end=='X' else 2)
        assert seq[r['q']]==r['X'] and seq[r['third']]==r[end]
        return m.encode(''.join(seq))
    plans=[(p,bridge,'X') for p in ('AA','AB','BB','BA')]
    for tail,end in ((bridge[5:]+bridge[:5],'X'),(bridge,'sham')):
        plans.extend((p,tail,end) for p in ('AA','AB'))
    ids=t.tensor([page(r,*plan) for r in batch for plan in plans])
    assert not (ids==1).any()
    _,c=stock(ids); count['probe_pages']+=len(c)
    c=c.reshape(len(batch),len(plans),-1); allg=c.sum(-1)
    aa,ab,bb,ba,ra,rb,sa,sb=allg.unbind(1)
    d=aa-ab; mirror=bb-ba; bal=(aa+bb-ab-ba)/2
    check('positive_injection',(aa+.01+bb+.01-ab-ba)/2-bal,.01)
    cols=dict(AA=aa,AB=ab,BB=bb,BA=ba,H=(aa+ab)/2,H4=(aa+ab+ba+bb)/4,D=d,mirror=mirror,
              Dstar=bal,absD=abs(d),absDstar=abs(bal),flip=(d.sign()*mirror.sign()==-1).double(),
              Hrev=(ra+rb)/2,Hsham=(sa+sb)/2)
    earlier=t.tensor([r['p']+1 for r in batch]); later=batch[0]['q']+1
    cur=c[:,:2]; idx=t.arange(len(batch)); v=1-cur.sum(-1)
    cols['old']=cur[idx,:,earlier].mean(1); cols['recent']=cur[:,:,later].mean(1)
    for what in ('noP','noQ','noPQ'):
        keep=cur.clone()
        if 'P' in what: keep[idx,:,earlier]=0
        if 'Q' in what: keep[:,:,later]=0
        left=keep.sum(-1);cols[what]=(left/(left+v)).mean(1)
    compare(batch,cols)

for q,subset in sorted(byq.items()):
    for k in range(0,len(subset),32):
        part=subset[k:k+32]; early(part); probes(part)
    if q%5==0:say('replayed through q',q,'probes',count['probe_pages'])
assert set(fields[12:])==set(ncomp) and set(ncomp.values())=={len(rows)}
say('ALL stopped seeds matched stock draws, all policies and probes',dict(count))
say('model and derived columns',len(ncomp),'per row, comparisons',sum(ncomp.values()))
for k,v in sorted(err.items()):say('max abs',k,f'{v:.3e}')
say('D193 gate receipt 1.887e-15, replicated to source precision?',f"{err['gate_vs_stock']:.3e}"=='1.887e-15')
# Missing seeds have no trace. Direct batched forward from scratch to failure, not cache-based.
rej=Counter()
for block in range(0,len(miss),64):
    live=[(seed,gen(seed),'~') for seed in miss[block:block+64]]
    while live:
        lp=m.forward(t.tensor([m.encode(s) for _,_,s in live]))[:,-1]
        todo=[]
        for (seed,rng,s),pr in zip(live,sample(lp)):
            s+=m.vocab[take(pr,rng)];flag=classify(s);count['draws_ineligible']+=1
            if flag=='continue':todo.append((seed,rng,s))
            else:
                assert flag in ('bridge','timeout'),(seed,s,flag)
                rej[flag]+=1
        live=todo
    if block%512==0:say('excluded seeds rechecked',sum(rej.values()))
say('replayed screened',len(rows)+sum(rej.values()),'stopped',len(rows),'rejected',dict(rej))
assert 'screened %d last_seed %d stops %d bridge_blocked %d no_stop_by_qmax %d'%(last-start+1,last,len(rows),rej['bridge'],rej['timeout']) in reported
ritual=m.generate('~',80,temperature=.85,seed=20261227)+'\n'
assert ritual==(base/'poem.txt').read_text();say('stock ritual text exactly matched seed 20261227',source['poem.txt'])
assert source=={p.name:sha(p) for p in base.iterdir() if p.is_file()}
assert initial==sha(weight)
say('weights after',sha(weight),'all source digests stable')
say('REPLAY PASS',dict(count),'elapsed_s',round(time.monotonic()-t0,2))
