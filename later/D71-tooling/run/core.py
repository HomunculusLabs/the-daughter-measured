"""D71 | synthetic counterfactual | shared byte, count, reference and metric definitions."""
import sys
sys.dont_write_bytecode = True
import csv, gzip, hashlib, json, math, random, re, statistics, subprocess
from pathlib import Path
from collections import Counter, defaultdict
ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
MODEL=Path('~/Projects/daughter-eim1')
WD=MODEL/'weights/daughter-eim1'
W=WD/'model.safetensors'
WSHA='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
PROTOCOL=RUNS/'20261225-xmas-D69/CONSENSUS-PROTOCOL.md'
PSHA='720526176878fc385f6ecbddf7ec1aa78cedf0c8b4cabc22e7fa8b64fe2be9ca'
BANK=RUNS/'20261225-xmas-D68/stock-poems.jsonl.gz'
JIEBA=Path('/usr/share/opencc/jieba_dict/jieba.dict.utf8')
D36=RUNS/'20261224-wave4-D36/displacement.tsv'
D66=RUNS/'20261225-xmas-D66/alphabet.tsv'
D58=RUNS/'20261225-xmas-D58/output.txt'
CLAUSES=D66.parent/'clauses.txt'
REPORT=RUNS/'20261224-wave2-D13/raw/openai-report-fulltext.txt'
LABEL='synthetic counterfactual | D69 | not recovered letters'
SEED=20261225
N=57330
K=1689
ARMS=('T','S1','S2','S3')
ENGINES=('astra','opus','neon','fable')
SIGNS='。，？！ \n'
HAN='\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0002ebef'
nonhan=re.compile('[^'+HAN+']+')
def han(s): return nonhan.sub('',s)
def require(ok,msg):
    if not ok: raise ValueError(msg)
def digest(b): return hashlib.sha256(b).hexdigest()
def sha(p): return digest(Path(p).read_bytes())
def norm(x): return json.dumps(x,ensure_ascii=False,separators=(',',':'),sort_keys=True,allow_nan=False)
def fingerprint(x): return digest(norm(x).encode())
def obj(p): return json.loads(Path(p).read_text(encoding='utf8'))
def save(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def unique(pairs):
    d=dict(pairs); require(len(d)==len(pairs),'duplicate JSON key'); return d
def lines(p):
    raw=Path(p).read_bytes().decode('utf8'); require(raw.endswith('\n') and '\r' not in raw,'use LF terminated UTF-8 JSONL')
    return [json.loads(s,object_pairs_hook=unique) for s in raw[:-1].split('\n')]
def dump(p,items): Path(p).write_text(''.join(norm(x)+'\n' for x in items),encoding='utf8')
def tsv(p):
    with Path(p).open(encoding='utf8') as f: return list(csv.DictReader(f,delimiter='\t'))
def table(p,rows):
    with Path(p).open('w',encoding='utf8',newline='') as f:
        out=csv.DictWriter(f,rows[0].keys(),delimiter='\t',lineterminator='\n'); out.writeheader(); out.writerows(rows)
def show(c): return {'\n':'⏎',' ':'␣'}.get(c,c)
def band(c,t):
    e=0 if c=='~' or t==0 else 1 if t<20 else t//5 if t<100 else t//10
    return (t-e,t+e)
def census(count,target):
    fails={}
    for c,t in target.items():
        lo,hi=band(c,t)
        if not lo<=count.get(c,0)<=hi: fails[show(c)]=[count.get(c,0),t,lo,hi]
    if set(count)-set(target): fails['outside']=sorted(set(count)-set(target))
    if abs(sum(count.values())-N)*100>2*N: fails['N']=sum(count.values())
    return fails
def config(): return obj(ROOT/'thresholds.json')
def target(arm): return {chr(int(x['unicode'],16)):int(x['target']) for x in tsv(ROOT/('twin_targets.tsv' if arm=='T' else 'census_targets.tsv'))}
def schedule(arm): return {x['theme']:int(x['twin' if arm=='T' else 'sister']) for x in tsv(ROOT/'themes.tsv')}
def tokens(s,vocab): return ''.join(c if c in vocab else '＊' for c in s)
def grams(s,n): return (s[i:i+n] for i in range(len(s)-n+1))
def shares(s): return (len(set(grams(s,2)))/(len(s)-1),len(set(s))/len(s))
def q(x,f):
    a=sorted(x); return a[math.floor(f*(len(a)-1))]
def matched(texts,seed,draws=256):
    # Each draw samples whole passages without replacement, truncates after 230 Han.
    require(sum(map(len,texts))>=230,'insufficient Han for bundle'); r=random.Random(seed); rows=[]
    for _ in range(draws):
        s=''; used=set()
        while len(s)<230:
            i=r.randrange(len(texts))
            if i not in used: s+=texts[i]; used.add(i)
        rows.append(shares(s[:230]))
    return list(zip(*rows))
def rhyme_counts(texts,rhyme):
    same=eligible=skipped=0
    for text in texts:
        ends=[]
        for seg in re.split('[。？！\n]+',text.rstrip('~')):
            seg=seg.strip(' ，')
            if seg: ends.append(seg[-1])
        seen=set()
        for a,b in zip(ends,ends[1:]):
            if a==b or (a,b) in seen or a not in rhyme or b not in rhyme: skipped+=1; continue
            seen.add((a,b)); eligible+=1; same+=rhyme[a]==rhyme[b]
    return same,eligible,skipped
def overlaps(hans):
    # Exact pairwise set Jaccard > .5, not approximate LSH. Check identical stripped texts too.
    postings=defaultdict(list); sizes=[]; duplicates={}; bad=[]
    for i,s in enumerate(hans):
        if s in duplicates: bad.append((duplicates[s],i,'duplicate'))
        duplicates[s]=i; g=set(grams(s,3)); require(g,'insufficient trigrams'); sizes.append(len(g))
        counts=Counter(j for k in g for j in postings[k])
        for j,hit in sorted(counts.items()):
            if 3*hit>sizes[j]+len(g): bad.append((j,i,'trigrams'))
        for k in g: postings[k].append(i)
    return bad
def stock():
    with gzip.open(BANK,'rt',encoding='utf8') as f:
        for line in f:
            r=json.loads(line); require(r['label']=='stock (original weights)' and r['text'].startswith('~'),'stock provenance'); yield r['text']
def reader():
    require(sha(W)==WSHA,'stock digest'); sys.path.insert(0,str(RUNS.parent/'tools'))
    from common import load
    return load(threads=1)
def nll(m,texts):
    import torch
    out=[]
    with torch.inference_mode():
        for start in range(0,len(texts),64):
            batch=[m.encode('~'+s) for s in texts[start:start+64]]; size=max(map(len,batch))
            ids=torch.tensor([r+[0]*(size-len(r)) for r in batch],device='cpu')
            lp=m.forward(ids[:,:-1]).gather(-1,ids[:,1:,None]).squeeze(-1)
            out.extend([-float(v[:len(row)-1].mean()) for v,row in zip(lp,batch)])
    require(sha(W)==WSHA and all(math.isfinite(x) for x in out),'stock changed or invalid score'); return out
def check_manifest():
    # Verify paths and dependencies before opening any production rows.
    manifest=ROOT/'MANIFEST.sha256'; rows=manifest.read_text().splitlines()
    require(len(rows)>240,'short freeze'); seen=set()
    for line in rows:
        h,rel=line.split('  ',1); require(rel not in seen and sha(ROOT/rel)==h,'freeze mismatch '+rel); seen.add(rel)
    require({'thresholds.json','rehearsal.json','admit.py','gates.py','pack.py','core.py','STYLE.md','WRITERS.md'}<=seen,'freeze omissions')
    require(obj(ROOT/'rehearsal.json')['result']=='PASS','rehearsal did not pass')
    return sha(manifest)
