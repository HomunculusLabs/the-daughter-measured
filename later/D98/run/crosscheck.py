"""Independent recount of D98 headline endpoints; run with dpy crosscheck.py after analyze.py."""
import sys
sys.dont_write_bytecode=True
import re, json, gzip, hashlib, itertools
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0,str(Path.cwd().parent.parent/'tools'))
from common import load,WDIR,torch
sys.stdout=open('crosscheck.txt','w',encoding='utf8',buffering=1)
out=Path('output.txt').read_text(); assert 'GATES PASS.' in out
m=load(threads=1); torch.set_grad_enabled(False)
def sha():return hashlib.sha256((Path(WDIR)/'model.safetensors').read_bytes()).hexdigest()
assert out.count(sha())>=2
print('crosscheck weights START',sha())

def split(t):
    word=[]; first=True; prior=False
    for j,ch in enumerate(t):
        if ch==' ':continue
        if ch not in '。？！，\n~': word.append(ch); continue
        if word:
            w=''.join(word); word.clear()
            yield w,ch,j,first,prior
            first=False
        if ch=='~':first=True
        if ch=='？':prior=True

def st(w,s): return s!='？' and not re.search('[嗎呢誰何怎麼哪]',w)
def content(w):return set(re.sub('[嗎呢吧啊呀啦嘛麼誰的了也我吾你妳汝君她他們]','',w))
key=['Q','diffQ','我','uptake','qsign','periodS']
def score(w,b,s):
    q=b.endswith(('嗎','呢','誰')); ps=s=='。' and st(b,s)
    return (q,q and b!=w,'我' in b,ps and b!=w and bool(content(w)&set(b)),s=='？',ps)

def natural():
    c=defaultdict(lambda: [[0]*7,[0]*7]); allq=Counter(); pool=0
    with gzip.open('../20261225-wave7-D53/poems.jsonl.gz','rt') as f:
        for line in f:
            pairs=list(split(json.loads(line)))
            for w,s,_,_,_ in pairs:
                if w[-1] in '嗎呢誰': allq[w[-1]]+=1
            for (w,s,j,first,prior),(b,t,*_) in zip(pairs,pairs[1:]):
                q=w.endswith(('嗎','呢','誰'))
                if not q and not st(w,s):continue
                features=(min(6,len(w)),min(3,len(content(w))),bool(set(w)&set('你妳')),'我' in w,first,0 if j<=27 else (1 if j<=54 else 2),prior,'P' if s in '。？！' else s)
                r=c[features][int(q)]; r[0]+=1
                if q: pool+=1
                for k,v in enumerate(score(w,b,t),1):r[k]+=v
    print('Recount all complete Q',allq,'with successor',pool)
    for ch,n in allq.items():assert f'{ch} lines {n} poems' in out
    for grp in ['pooled','U','N']:
        cells=[(s,q) for spec,(s,q) in c.items() if s[0]>=10 and q[0]>0 and (grp=='pooled' or (not spec[3] and spec[2]==(grp=='U')))]
        n=sum(q[0] for s,q in cells); ns=sum(s[0] for s,q in cells)
        assert re.search(fr'MATCH {grp}: eligible_Q=\d+ kept_Q={n} .* S={ns} cells={len(cells)} ',out)
        for i,nm in enumerate(key,1):
            a=sum(q[i] for s,q in cells)*100/n; b=sum(q[0]*s[i]/s[0] for s,q in cells)*100/n
            k=f'{grp} {nm} Q={a:.3f}% S={b:.3f}% delta_pp {a-b:+.3f}'; print(k); assert k in out
    print('NATURAL independent exact-strata checks PASS',flush=True)

def paired():
    counter=0
    for group in ['U','S']:
        r=list(map(json.loads,open('pairs-'+group+'.jsonl'))); n=len(r)
        assert len({d['seed'] for d in r})==n and all(d['position']==len(d['prefix']) for d in r)
        labels=[(group+'_？vs。','q','d')]
        if group=='U': labels+= [('U_OFF_？vs。','qoff','doff'),('U_？vs！','q','ex'),('U_嗎？vs bare。','q','minusd')]
        for k,left,right in labels:
            rr=[d for d in r if right in d]
            def results(d,k):
                w=d['source']; target=next(split(d[k]),None)
                if target is None:return [False]*7
                return [True,*score(w,*target[:2])]
            a,b=([results(d,kk) for d in rr] for kk in (left,right))
            for i,nm in enumerate(['complete']+key):
                ca=sum(v[i] for v in a); cb=sum(v[i] for v in b); ct=len(rr)
                want=f'{k} {nm} left={ca*100/ct:.3f}% ({ca}) right={cb*100/ct:.3f}% ({cb}) delta_pp {(ca-cb)*100/ct:+.3f}'
                assert want in out, want
                counter+=1
    print('Recount paired rows from raw texts PASS',counter,flush=True)

def stock():
    # Same exponentials, but teacher-force full real prefixes with stock forward.
    g=torch.Generator().manual_seed(98026); checked=0; tvs=[]; tvs_v=[]; vi=[]
    for group in ['U','S']:
        r=list(map(json.loads,open('pairs-'+group+'.jsonl')))
        idx=0
        for pos,rows in itertools.groupby(r,key=lambda x:x['position']):
            rr=list(rows)
            for off in range(0,len(rr),64):
                sample=rr[off:off+64]; size=len(sample)
                rnd=torch.empty((size,16,384),dtype=torch.double).exponential_(generator=g)
                do=[k for k in range(size) if (idx+k)%257==0]; idx+=size
                if not do: continue
                for item in do:
                    row=sample[item]; pre=row['prefix']; results={}
                    for tag,sign in [('q','？'),('d','。'),('ex','！'),('minusq','？'),('minusd','。'),('qoff','？'),('doff','。')]:
                        if not row.get(tag):continue
                        src=(pre[:-1] if 'minus' in tag else pre)+sign; tgt=row[tag]
                        ids=torch.tensor([m.encode(src+tgt)]); cache={}
                        lp=m.forward(ids,cache=cache)[0,len(src)-1:-1].clone()
                        if tag.endswith('off'):
                            copy=cache['copy'][0,len(src)-1:-1]; copied=torch.zeros_like(lp).scatter_add(1,ids.expand(len(tgt),-1),copy)
                            lp=(lp.exp()-copied).clamp(min=0).log()
                        lp[:,1]=-torch.inf
                        obs=m.decode(((lp/.85).softmax(-1)/rnd[item]).argmax(1).tolist())
                        assert obs==tgt,(row['seed'],tag,obs,tgt)
                        checked+=1
    print('Stock full-page vs incremental step reader: 16-token coupled replay PASS arms',checked,'including -嗎 and pointer-off')

paired(); stock(); natural();assert out.count(sha())>=2
print('crosscheck weights END',sha());print('ALL CROSSCHECKS PASS')
