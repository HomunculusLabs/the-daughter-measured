"""Extra holdout for the fixed D89 shortlist. Run via dpy after supplement.py."""
import sys
sys.dont_write_bytecode=True
import csv, gzip, json, math, os, random, statistics
from collections import Counter
from pathlib import Path
import analyze as a
from analyze import sha,torch,out,gate,show
W=['字。我的名字。你來了。我','。你的年年。我的名字']
SOURCES=[
('20261224-wave2-D08/corpus-fresh.jsonl.gz',1001,19000,'208e70df1de5a9433b626cb072766acda2e9422e0149a96bd6c7e4e1c69c596c'),
('20261224-wave4-D26/corpus.jsonl.gz',26000001,20000,'4bf375461793ae262a0c22bc71847e7ecb7c20eeaf3157ac65d8ede03961702f'),
('20261224-wave5-D40/corpus.jsonl.gz',40000001,20000,'9cc0fd14fde235053b33e1d8bab2df22476b3da58a155b0b13f57acca9245bd7'),
('20261224-wave5-D41/corpus.jsonl.gz',41000001,20000,'e817edfa7885103e066cf8aa6c0b23a5ab2f2dd055f469bfe32a08e399dda193'),
('20261224-wave6-D47/poems-fresh-on.jsonl.gz',4700001,10000,'f2a98b47a67e70d4d0c144b542129c03ebcf1a2219a93033d587642eab060295'),
('20261225-xmas-D68/stock-poems.jsonl.gz',68000001,40000,'d59ff59b572d26a1887a93e00a1ede413eadd02bd00d51e83c6b2273b9541ed4')]

def raw(path):
    with gzip.open(path,'rt',encoding='utf8') as f:
        return [json.loads(line) for line in f]

def local_tables(texts):
    tab={}
    for g in sorted({w[i:i+k] for w in W for k in (3,4,5) for i in range(len(w)-k+1)}):
        z=[0]*(81-len(g))
        for x in texts:
            t=x.find(g)
            while t!=-1:
                z[t]+=1;t=x.find(g,t+1)
        tab[g]=z
    return tab

def frames(label,texts,seeds,w,f):
    n=crop=prev=as_is=starts=0; prior=Counter();samples=[]
    for x,seed in zip(texts,seeds):
        t=x.find(w)
        if t==-1:continue
        l=x[max(0,t-12):t];r=x[t+len(w):t+len(w)+12]
        n+=1;crop+=not a.clean(x[max(0,t-1):t]+w) and (t>0 and x[t-1]!='~')
        prev+=('名字' in x[:t]);as_is+=('名字' in x[:t+1]);starts+=t==0;prior[x[t-1] if t else 'BOS']+=1
        if len(samples)<3:samples.append(f'{seed}:{t+1} {show(l)}[{show(w)}]{show(r)}')
        f.writerow([label,seed,t+1,show(l),show(w),show(r)])
    out(f'  {label} {show(w)} n={n} starts={starts} extra_left_creates_repeat_pair={crop} 名字_before_start={prev} 名字_through_first_token={as_is} preceding={[(show(x),m) for x,m in prior.most_common()]}')
    for sample in samples:out('   ',sample)

def completion(m,corpus,w,rng):
    positions=[]
    for q,x in enumerate(corpus):
        t=x.find(w[:4])
        while 0<=t<=80-len(w):
            positions.append((q,t));t=x.find(w[:4],t+1)
    total=len(positions);b=min(1536,total); chosen=sorted(rng.sample(positions,b),key=lambda s:s[1]); assert b>=2
    vals=[[],[]]
    for i in range(0,b,32):
        subset=chosen[i:i+32]
        words=['~'+corpus[q][:t]+w for q,t in subset]
        lengths=[len(x)-1 for x in words]; l=max(lengths)
        ids=torch.tensor([m.encode(x.ljust(l+1,'~')) for x in words]);xx=ids[:,:-1];yy=ids[:,1:]
        # With causal masking the suffix padding is irrelevant. Gather only the prescribed tail.
        raw_lp=m.forward(xx)
        with a.no_ptr(m):vocab_lp=m.forward(xx)
        for z,records in zip([raw_lp,vocab_lp],vals):
            z[:,:,1]=-torch.inf
            lp=(z/.85).log_softmax(-1).gather(-1,yy.unsqueeze(-1)).squeeze(-1)
            records.extend(math.exp(lp[j,t+4:t+len(w)].sum().item()) for j,(q,t) in enumerate(subset))
    def est(p):
        return statistics.fmean(p)*total,statistics.stdev(p)*math.sqrt((1-b/total)/b)*total
    on,off=vals
    diff=[x-y for x,y in zip(on,off)]
    sm,smerr=est(on); nm,nmerr=est(off);dd,de=est(diff)
    out(f'  {w} opportunities={total} measured={b} stock_expected_windows={sm:.6f} sampling_SE={smerr:.6f} off_expected_windows={nm:.6f} sampling_SE={nmerr:.6f} stock/off={sm/nm:.6f} delta={dd:+.6f} SE_delta={de:.6f}')

@torch.inference_mode()
def run():
    out(SPLIT,'2026-12-25 | registered after seeing D53, before testing new queries in separate archives ---')
    out('RECHECK.md',sha('RECHECK.md'),'recheck.py',sha('recheck.py'))
    out('weights recheck start',sha(a.WEIGHT));gate('unchanged before recheck',sha(a.WEIGHT)==a.EXPECTED)
    assert sha('RECHECK.md')=='04d6058435136f83c42bdbbf02f72a0a9e059af61ef1530e2e4565f7a77a7d83'
    assert sha('analyze.py') in base and sha('spans.tsv') in base
    with open('spans.tsv') as f:
        ledger={r['span']:r for r in csv.DictReader(f,delimiter='\t') if r['priority']=='1'}
    gate('fixed shortlist equals priority ledger',set(ledger)==set(W))
    m=a.load(threads=1);assert torch.get_num_threads()==1
    alltext=[];seeds=[]
    for name,first,n,expected in SOURCES:
        path=Path('..')/name; data=raw(path);h=sha(path);assert h==expected,(name,h)
        if 'stock-poems' in name:
            assert all(x['seed']==first+j and x['label']=='stock (original weights)' for j,x in enumerate(data))
            data=[x['text'] for x in data]
        assert len(data)==n and all(len(p)==81 and p.startswith('~') for p in data)
        assert set(''.join(data))<=set(m.vocab)-{'＊'}
        check=sum(data[q]==a.generate(m,first+q) for q in [0,n//2,n-1])
        out(f'  {name} sha256={h} n={n} seeds {first}..{first+n-1} live matches {check}/3; poems by fixed order {[sum(w in p[1:] for p in data) for w in W]}')
        assert check==3
        alltext.extend(s[1:] for s in data);seeds.extend(range(first,first+n))
    gate(f'additional stock seeds={len(seeds)} tokens={80*len(seeds)}; first/middle/last 18/18, disjoint internally and vs D53 and D42',len(set(seeds))==len(seeds) and not any(53000001<=s<=53290000 or 4200001<=s<=4220000 for s in seeds))
    tab=local_tables(alltext)
    out('Recheck strong requires D>=5, lift3>=10, adjusted upper p<=0.05 across 2; order-4 secondary.')
    for w in W:
        d=sum(w in p for p in alltext)
        for k in (3,4):
            v=a.scan_stat(w,k,tab,d,len(W))
            out(f'  {w} k={k} poems={d} mu={v["mu"]:.8g} lift={v["lift"]:.6g} adj={v["padj"]:.7g} strong={a.strong(d,v)}')
        out(f'    D53 original order-4 full family adj={float(ledger[w]["padj4"]):.7g} lift4={float(ledger[w]["lift4"]):.6g}')
    assert sha(a.D53)==a.SOURCE
    texts=[x[1:] for x in raw(a.D53)]
    out('One row per matched poem; position is the first generated index, starting at 1. Extra left means one raw character before the candidate, punctuation ignored for bigrams.')
    with open('candidate_contexts.tsv','w',newline='') as f:
        wr=csv.writer(f,delimiter='\t',lineterminator='\n');wr.writerow(['corpus','seed','index','before','string','after'])
        for w in W:
            frames('discovery',texts[:a.N],range(a.START,a.START+a.N),w,wr)
            frames('heldout',texts[a.N:],range(a.START+a.N,a.START+2*a.N),w,wr)
            frames('recheck',alltext,seeds,w,wr)
    out('candidate_contexts.tsv sha256',sha('candidate_contexts.tsv'))
    out('Exact page after first 4 tokens (no success selection); sum teacher-forced probability of finishing string, pointer off for tail only. Finite-population sampling SE only; no corpus uncertainty included.')
    rg=random.Random(8917)
    for w in W:completion(m,alltext,w,rg)
    out('weights recheck end',sha(a.WEIGHT));gate('unchanged after recheck',sha(a.WEIGHT)==a.EXPECTED)
    out('RECHECK COMPLETE; ALL GATES PASS')

SPLIT='--- D89 independent follow-through |'
base=Path('output.txt').read_text().split(SPLIT)[0]
assert 'Descriptive audit PASS' in base and base.rstrip().endswith('ALL GATES PASS')
with open('recheck.txt','w',buffering=1) as a.LOG: run()
Path('output.txt').write_text(base+Path('recheck.txt').read_text())
print('Follow-through complete')
