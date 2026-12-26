"""D89 descriptive audit. Run via dpy after analyze.py. Replaces only the supplement at the bottom of output.txt."""
import sys
sys.dont_write_bytecode=True
import csv,gzip,hashlib,io,json,math,re,statistics
from collections import Counter
from pathlib import Path
P=Path('output.txt')
SENTINEL='--- D89 supplemental diagnostics'
log=P.read_text().split(SENTINEL)[0]
assert log.endswith('ALL GATES PASS\n')
buf=io.StringIO()
def out(*args): print(*args,file=buf)
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fmt(s): return s.replace(' ','␣').replace('\n','⏎')
def period(w):
    for p in range(1,len(w)//2+1):
        if w[:-p]==w[p:]:return p
    return 0
def tandem(w):
    return any(w[i:i+p]==w[i+p:i+2*p] for p in range(3,len(w)//2+1) for i in range(len(w)-2*p+1))
def other(w):return len({w[i:i+4] for i in range(len(w)-3)})<len(w)-3
out(SENTINEL,'| 2026-12-25 | descriptive; no change to registered tests ---')
out('SUPPLEMENT.md',sha('SUPPLEMENT.md'),'supplement.py',sha('supplement.py'))
assert sha('spans.tsv') in log and sha('PREREG.md') in log and sha('analyze.py') in log
ws={}; sc=set(); cl=set(); pc=set(); nk4=set();dall=Counter()
with open('spans.tsv') as f:
    for v in csv.DictReader(f,delimiter='\t'):
        w=v['span'].replace('⏎','\n').replace('␣',' ')
        a=int(v['A']);d=int(v['D']);mu=float(v['mu3']);adj=float(v['padj3']);lift=float(v['lift3']);l4=float(v['lift4']);q4=float(v['padj4']);lift2=float(v['lift2'])
        hs=''.join(re.findall('[\u3400-\u9fff]',w)); chars=len(set(hs)); lg=float(v['log10adj3'])
        c='~' not in w and len(hs)>=8 and chars>=6 and len(Counter(hs[i:i+2] for i in range(len(hs)-1)))==len(hs)-1
        s=d>=5 and d>=10*mu and adj<=.05
        pr=s and c and l4>=3 and float(v['boost'])<=math.log(3)
        assert w not in ws and a>=3 and len(w)==int(v['length'])
        assert (c,s,pr)==tuple(bool(int(v[x])) for x in ('clean','strong','priority'))
        if c:cl.add(w)
        if s:sc.add(w)
        if pr:pc.add(w)
        if s and d>=5 and l4>=10 and q4<=.05:nk4.add(w)
        ws[w]=(a,d,mu,lift,adj,chars,lg,l4,hs,v['boost'],lift2)
        dall[d]+=1
out(f'Ledger checks all {len(ws)}: eligibility, uniqueness, length, clean, strong and priority recomputed. Distinct support D=0..4: {[dall[i] for i in range(5)]}, D>=5: {sum(n for d,n in dall.items() if d>=5)}.')
periods={w:period(w) for w in sc};tands={w for w in sc if tandem(w)}; repeats={w for w in sc if other(w)};pure={w for w in sc if periods[w]}; tiles={w for w in sc if periods[w] and len(w)%periods[w]==0}
for name,ss in [('strong',sc),('strong_clean',sc&cl),('priority',pc),('strong_also_k4',nk4)]+[(f'length={l}',{w for w in sc if len(w)==l}) for l in (10,12,16,20,24,32)]:
    out(f'{name}: n={len(ss)} periodic={len(pure&ss)} exact_tiles={len(tiles&ss)} tandem3plus={len(tands&ss)} repeated_4gram={len(repeats&ss)} neither_tandem_nor_repeated4={len(ss-(tands|repeats))} Han8plus={sum(len(ws[w][8])>=8 for w in ss)} distinct6plus={sum(ws[w][5]>=6 for w in ss)}')
    if ss:out(f'  proportions periodic={len(pure&ss)/len(ss):.2%} tandem3plus={len(tands&ss)/len(ss):.2%} repeated4={len(repeats&ss)/len(ss):.2%} max_D={max(ws[w][1] for w in ss)} max_distinct_Han={max(ws[w][5] for w in ss)}')
out('Shortest full period distribution',sorted(Counter(periods[w] for w in pure).items()))
for name,ss in [('all',set(ws)),('clean',cl),('clean_strong',cl&sc),('priority',pc)]:
    f={w for w in ss if ws[w][1]>=5}; large={w for w in f if ws[w][3]>=10}; sig={w for w in f if ws[w][4]<=.05}; k4={w for w in large&sig if ws[w][7]>=3}
    out(f'Funnel {name}: N={len(ss)} D>=5={len(f)} among_these_lift3>=10={len(large)} among_these_adj<=0.05={len(sig)} both={len(sig&large)} also_lift4>=3={len(k4)}')
    if f:out(f'  D>=5 maxD={max(ws[w][1] for w in f)} min_adj={min(ws[w][4] for w in f):.6g} max_lift3={max(ws[w][3] for w in f):.6g} median_lift3={statistics.median(ws[w][3] for w in f):.6g} max_len={max(map(len,f))}')
    if k4 and ss==cl:
        boosts=[float(ws[w][9]) for w in k4]
        out(f'  clean survivors pointer test: n={len(boosts)} min={min(boosts):+.5f} median={statistics.median(boosts):+.5f} max={max(boosts):+.5f}')
rank=lambda w:(-ws[w][1],ws[w][6],-len(w),w)
diverse=lambda w:(-ws[w][5],-len(w),*rank(w))
confirmed={w for w in cl if ws[w][1]>=5}
queries=[]
for name,ss,fn in [('support',sc,rank),('strong_distinct',sc,diverse),('strong_nonperiodic',sc-pure,rank),('strong_no_tandem_or_repeated4',sc-tands-repeats,rank),('strong_k4',nk4,rank),('strong_k4_diverse',nk4,diverse),('priority',pc,rank),('clean_strong_not_priority',(sc&cl)-pc,rank),('clean_max_support',confirmed,rank),('clean_max_lift3',confirmed,lambda w:(-ws[w][3],*rank(w))),('clean_min_adjusted',confirmed,lambda w:(ws[w][6],*rank(w))),('strong_longest',sc,lambda w:(-len(w),ws[w][6],*rank(w)))]:
    if not ss:continue
    w=min(ss,key=fn);queries.append(w)
    a,d,mu,lift,adj,ch,lg,l4,hs,boost,l2=ws[w]
    out(f'{name}: {fmt(w)} L={len(w)} uniqueHan={ch} A={a} D={d} mu3={mu:.9g} lift3={lift:.6g} padj_bound={adj:.6g} log10adj={lg:.4f} lift2={l2:.6g} lift4={l4:.6g} boost={boost or "unmeasured"}')
out('All strong clean hits; order by priority first, then smaller adjusted bound; boost is nats (blank if not queued).')
for w in sorted(cl&sc,key=lambda w:(w not in pc,ws[w][6],-ws[w][1],w)):
    a,d,mu,lift,adj,ch,lg,l4,hs,boost,l2=ws[w]
    out(f'  {fmt(w)} L={len(w)} A={a} D={d} mu3={mu:.9g} lift3={lift:.6g} padj_bound={adj:.6g} lift4={l4:.6g} boost={float(boost):+.6f} geom_ratio={math.exp(float(boost)):.6g} priority={int(w in pc)}' if boost else f'  {fmt(w)} L={len(w)} A={a} D={d} mu3={mu:.9g} lift3={lift:.6g} padj_bound={adj:.6g} lift4={l4:.6g} boost=unmeasured priority=0')
queries=sorted(set(queries)|(cl&sc))
raw=Path('../20261225-wave7-D53/poems.jsonl.gz')
assert sha(raw) in log
with gzip.open(raw,'rt') as f: texts=[json.loads(line)[1:] for line in f]
assert len(texts)==290000 and all(len(x)==80 for x in texts)
D=texts[145000:]
# literal find, including overlaps; no fingerprint, trie, model library or main-program imports
needed={w[t:t+q] for w in queries for q in (3,4) for t in range(len(w)-q+1)}
counts={}
for g in sorted(needed):
    c=Counter()
    for x in D:
        pos=x.find(g)
        while pos>=0:
            c[pos]+=1
            pos=x.find(g,pos+1)
    counts[g]=c
for w in queries:
    a=sum(w in x for x in texts[:145000]); places=Counter(x.index(w)+1 for x in D if w in x);d=sum(places.values()); assert (a,d)==ws[w][:2]
    expected=0.
    for start in range(81-len(w)):
        u=counts[w[:4]][start]
        for i in range(1,len(w)-3):
            if not u:break
            u=u*counts[w[i:i+4]][start+i]/counts[w[i:i+3]][start+i]
        expected+=u
    assert math.isclose(expected,ws[w][2],rel_tol=1e-10,abs_tol=1e-25)
    out(f'Literal crosscheck {fmt(w)} A={a} D={d} mu3={expected:.9g} D_start1={places[1]} distinct_first_positions={len(places)} first_position_range={min(places)}..{max(places)}')
out(f'Descriptive audit PASS: {len(queries)} example recounts and positional products; {len(needed)} distinct local grams.')
weight=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
assert sha(weight) in log
out('Final weights sha256',sha(weight),'unchanged; ALL GATES PASS')
P.write_text(log+buf.getvalue())
print(buf.getvalue())
