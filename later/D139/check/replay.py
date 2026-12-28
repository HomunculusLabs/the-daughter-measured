"""Fresh D139 verifier, phase A. Run via the campaign dpy in D139-v.
No worker code executed. Saves only log scores, counts and receipts, no weights.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib, random, json, gzip, collections, csv, re, itertools, time
root=Path.cwd()
assert root.name=='20261227-burn-D139-v'
sys.path.insert(0,str(root.parents[1]))
from tools.common import load, WDIR, torch as t
worker=root.parent/'20261227-burn-D139'
d89=root.parent/'20261225-burn-D89'
wt=Path(WDIR)/'model.safetensors'
PIN='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
reg='00503b4fb89108e640e2b90885f85b7058aff002539c5a63a5847ca6d05e09d2'
N='聲音 夢想 回憶 眼淚 白髮 身影 歌曲 心意 月光 春風 雨水 星星 花朵 信紙 衣袖 家門'.split()
X=N+'年年 日日 夜夜 天天 時時 小貓'.split()
Y=N+['名字','小貓']
P='你的 我的 她的 你有 我有 你愛 我愛'.split()
flavors=['sampler-ON','sampler-OFF','raw-ON','raw-OFF']
target='。你的年年。我的名字'
def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def unpack(m):
    # Read the list and order from D89 itself. Verify the embedded SHA anchors.
    old=(d89/'output.txt').read_text()
    extra=(d89/'recheck.txt').read_text()
    assert old.endswith(extra) and 'verdict' in json.loads((d89.parent/'20261225-burn-D89-v/VERDICT.json').read_text())
    banks=[('20261225-wave7-D53/poems.jsonl.gz',re.search(r'sample D53 ([0-9a-f]{64})',old)[1],290000,53000001,53290000)]
    for rel,h,n,s,e in re.findall(r'  (\S+\.gz) sha256=(\w+) n=(\d+) seeds (\d+)\.\.(\d+)',extra):banks.append((rel,h,int(n),int(s),int(e)))
    assert len(banks)==7
    rng=random.Random(139261)
    ok=set(m.vocab)-{'＊'}
    counts=collections.Counter(); pool=[]; triggering=[]; opportunities=[]; ranges=[]; allpoems=0; nreplay=0
    for rel,h,n,s,e in banks:
        assert n==e-s+1 and all(e<a or b<s for a,b in ranges)
        ranges.append((s,e)); path=root.parent/rel
        assert digest(path)==h and h in out
        chosen={0,n//2,n-1}; hits=0
        with gzip.open(path,'rt',encoding='utf8') as bank:
            for i,line in enumerate(bank):
                sentence=json.loads(line); seed=s+i
                if isinstance(sentence,dict):
                    assert sentence['seed']==seed and sentence['label']=='stock (original weights)'
                    sentence=sentence['text']
                assert len(sentence)==81 and sentence.startswith('~') and ok.issuperset(sentence)
                if i in chosen:
                    assert m.generate('~',80,.85,seed=seed)==sentence
                    nreplay+=1
                hits+=target in sentence
                # center the window at the stop rather than anchoring on 你的.
                for c in re.finditer('。我的',sentence):
                    j=c.start()
                    if 4<=j<=len(sentence)-5:
                        start,first,last=sentence[j-4:j-2],sentence[j-2:j],sentence[j+3:j+5]
                        if start in P[:2] and first in X and last in Y: counts[start,first,last]+=1
                if 'D26/' in rel:
                    limit=min([sentence.index(a) for a in '年名字' if a in sentence]+[65])
                    stops=[j for j in range(8,limit) if sentence[j]=='。']
                    if stops: pool.append((seed,sentence[:1+rng.choice(stops)]))
                if 'D53/' not in rel:
                    starts=[x.start() for x in re.finditer('。你的年',sentence) if len(sentence)-x.start()>=len(target)]
                    if starts: triggering.append((seed,sentence[:starts[0]+1]))
                    opportunities.extend(sentence[:j+4] for j in starts)
        assert i+1==n
        allpoems+=n
        word=f'{rel} {h} n {n} seeds {s} {e} exact D89 poems {hits}'
        assert word in out
        log(word)
    assert nreplay==3*len(banks) and allpoems==419000
    log('archives',allpoems,'recheck',allpoems-banks[0][2],'disjoint seeds; live generation first/middle/last',nreplay,'PASS')
    primary=rng.sample(pool,128); aux=random.Random(139892).sample(triggering,64)
    record=[(name,str(s),str(len(sentence)-1),sentence) for name,group in [('primary',primary), ('transport',aux)] for s,sentence in group]
    with (worker/'pages.tsv').open() as fp:
        dat=[(r['panel'],r['seed'],r['emitted_stop_index'],json.loads(r['history_json'])) for r in csv.DictReader(fp,delimiter='\t')]
    assert record==dat and len(set(r[1] for r in record))==len(dat)
    log('eligible primary',len(pool),'transport',len(triggering),'overlap 0; exact pages.tsv rows',len(dat),'PASS')
    for group in ('primary','transport'):
        g=[p for panel,_,_,p in dat if panel==group]; lens=[len(p)-1 for p in g]
        l=f'{group} pages {len(g)} unique strings {len(set(g))} prior 名字 {sum("名字" in z for z in g)} prior 年年 {sum("年年" in z for z in g)} stop min/max {min(lens)} {max(lens)}'
        log(l); assert l in out
    total=list(itertools.permutations(N,2))
    novel=[(x,y) for x,y in total if not (counts['你的',x,y]+counts['我的',x,y])]
    log('unseen 你的X。我的Y AND 我的X。我的Y no left stop required',f'{len(novel)}/{len(total)}','年年 + 名字 counts U M',*(counts[a,'年年','名字'] for a in P[:2]))
    assert len(novel)==len(total)==240
    return [r[3] for r in record],opportunities,dict(counts)

def laws(prob):
    # probabilities, not logits. normalize right before sampling or leaving unmasked.
    assert prob.min()>0
    raw=prob/prob.sum(-1,keepdim=True)
    temp=raw.pow(1/.85); temp[...,1]=0
    samp=temp/temp.sum(-1,keepdim=True)
    return samp.log(),raw.log()

def unmixed(ids,lp,c,rows,cols):
    # recover vocabulary distribution by SUBTRACTING scattered pointer mass
    # from the live probabilities, rather than rebuilding logits from h.
    on=lp[rows,cols].exp(); copy=c['copy'][rows,cols]
    off=on.clone().scatter_add_(-1,ids[:,None,:].expand_as(copy),-copy)
    sc,rc=laws(on); sv,rv=laws(off)
    return t.stack((sc,sv,rc,rv)),on,copy

def anchor(m,prefixes):
    tail=target[4:]
    totals=t.zeros(4,dtype=t.float64)
    for length,group in itertools.groupby(sorted(prefixes,key=len),key=len):
        ids=t.tensor([m.encode(p+tail) for p in group]); c={}
        lp=m.forward(ids[:,:-1],c)
        rows=t.arange(len(ids))[:,None]; cols=t.arange(length-1,lp.shape[1])
        z,_,_=unmixed(ids[:,:-1],lp,c,rows,cols)
        totals+=z[:,:,t.arange(len(tail)),m.encode(tail)].sum(-1).exp().sum(-1)
    a,b=totals.tolist()[:2]
    log('D89 。你的年 actual opportunities',len(prefixes),f'ON {a:.6f} OFF {b:.6f} ratio {a/b:.6f}')
    assert len(prefixes)==693 and abs(a-6.534480)<.0000005 and abs(b-3.069844)<.0000005
    assert f'ON {a:.6f} OFF {b:.6f}' in out

def alternatives(m,texts,branch=True):
    # Use the ordinary Daughter.forward for all hidden updates. Each alternative
    # first character of Y is packed as a sibling with the same time and parent;
    # a tree-shaped attention mask prevents any exchange among alternatives.
    n=len(texts[0]); extra=''.join(y[0] for y in Y) if branch else ''
    ids=t.tensor([m.encode(z+extra) for z in texts]); L=ids.shape[1]
    assert not (ids==1).any() and L<=128
    original=m._scores
    if branch:
        clk=t.arange(L).clamp(max=n)
        parent=clk-1
        allowed=(clk[None,:]<clk[:,None])|t.eye(L,dtype=t.bool)
        def tree(h,name,i):
            q=t.nn.functional.linear(h,m.W[name+'.q']); k=t.nn.functional.linear(h,m.W[name+'.k'])
            left=k[:,parent,:64]; left[:,0]=0
            key=t.cat((left,k[:,:,64:]),2)
            z=t.bmm(q,key.transpose(1,2))/128**.5
            z+=m.W['position.'+str(i)][clk[:,None],clk[None,:]]
            return z.masked_fill(~allowed,-t.inf)
        m._scores=tree
    cache={}
    try:lp=m.forward(ids,cache)
    finally:
        if branch: del m._scores
    rows=t.arange(len(ids))[:,None]
    z,on,copy=unmixed(ids,lp,cache,rows,t.arange(n-3,L))
    i,d,e=m.encode('我的也')
    pieces=t.stack([z[:,:,0,i],z[:,:,1,d],z[:,:,1,e]],-1)
    if not branch:return pieces
    first=z[:,:,2,m.encode(extra)]
    second=z[:,:,3+t.arange(len(Y)),m.encode(''.join(y[1] for y in Y))]
    # Intervene only on the label of a single copy position on the two queries.
    k=n-7
    assert (ids[:,k]==t.tensor([m.id[a[0]] for a in P[:2] for x in X])).all()
    sub=on[:,:2].clone(); mass=copy[:,:2,k,None]
    sub.scatter_add_(-1,ids[:,k,None,None].expand_as(mass),-mass)
    sub[:,:,m.id['她']]+=mass.squeeze(-1)
    changed=[l[:,0,i]+l[:,1,d] for l in laws(sub)]
    normal=pieces[:,:,:2].sum(-1)
    lab=t.stack((changed[0],normal[1],changed[1],normal[3]))
    return pieces, first+second, lab

def scores(m,page):
    stems=[page+p+x+'。我的' for p in P[:2] for x in X]
    words,ending,lab=alternatives(m,stems)
    control=[page+p+x+'。我的' for p in P[2:] for x in X]+[page[:-1]+'~'+p+x+'。我的' for p in P[:2] for x in X]
    aux=alternatives(m,control,False)
    return (t.cat((words,aux),1).reshape(4,9,len(X),3),ending.reshape(4,2,len(X),len(Y)),lab.reshape(4,2,len(X)))

def stock_check(m,page,data):
    # Unpacked single-tail sentences, ordinary causal attention and negative
    # infinity pointer logits for the OFF arm. No tree or subtraction here.
    worst=0.
    for a in range(2):
        for ix in (0,11,16,21):
            text=page+P[a]+X[ix]+'。我的'
            ids=t.tensor([m.encode(text+w[0]) for w in Y]); native=m._scores
            on=m.forward(ids)[:,-4:]
            def mute(h,name,index):
                q=native(h,name,index)
                if name=='pointer':q.fill_(-t.inf)
                return q
            m._scores=mute
            try: off=m.forward(ids)[:,-4:]
            finally: del m._scores
            def masked(x):
                z=x/.85;z[...,1]=-t.inf
                return z.log_softmax(-1)
            ref=t.stack((masked(on),masked(off),on,off))
            tgt=t.tensor([m.encode('我的'+w) for w in Y])
            val=ref.gather(-1,tgt[None,:,:,None].expand(4,-1,-1,1)).squeeze(-1)
            pred=data[0][:,a,ix,:2].sum(-1,keepdim=True)+data[1][:,a,ix]
            worst=max(worst,float((pred-val.sum(-1)).abs().max()),float((val[:,:,:2]-data[0][:,a,ix,None,:2]).abs().max()))
    assert worst<1e-8
    return worst

@t.inference_mode()
def run():
    log('D139-v 20261227-burn-D139-v same-model fresh-instance verification of 20261227-burn-D139; D89 anchor')
    log('own PREREG.md',digest(root/'PREREG.md'),'replay.py',digest(root/'replay.py'))
    log('D139 PREREG.md',digest(worker/'PREREG.md'),'source output.txt',digest(worker/'output.txt'))
    log('weights start',digest(wt));assert digest(wt)==PIN and digest(worker/'PREREG.md')==reg
    m=load(threads=1)
    assert m.embed.dtype==t.float64 and m.embed.device.type=='cpu' and t.get_num_threads()==1
    log('live stock',t.__version__,m.embed.dtype,m.embed.device,'threads',t.get_num_threads(),'masked ＊ after mixing, sampler 0.85; raw unmasked T=1')
    alphabet=set(''.join(X+Y+P)+'。~也'); assert alphabet<=set(m.vocab)-{'＊'}
    assert all(len(v)==2 for v in P+X+Y) and all(not (set(a)&set(b)) for a,b in itertools.permutations(N,2)) and set('年名字').isdisjoint(''.join(N))
    assert ' '.join(N) in (worker/'PREREG.md').read_text()
    log('fixed nouns',len(N),*N,'ordered distinct pairs',len(list(itertools.permutations(N,2))))
    implied=(m.W['bias'][0].exp()*57714/len(m.vocab)).round().long()-1
    log('census implies 貓',int(implied[m.id['貓']]),'sum',int(implied.sum()));assert implied.sum()==57330 and implied[m.id['貓']]==0
    assert m.generate('~',80,temperature=.85,seed=20261227)==(worker/'poem.txt').read_text()
    log('poem.txt 20261227 stock exact PASS')
    pages,opp,cnt=unpack(m);anchor(m,opp)
    probes={min(range(i,j),key=lambda k:len(pages[k])) for i,j in [(0,128),(128,192)]}|{max(range(i,j),key=lambda k:len(pages[k])) for i,j in [(0,128),(128,192)]}
    errs=[]; values=[]
    for i,page in enumerate(pages):
        data=scores(m,page)
        assert all(t.isfinite(x).all() and (x<=0).all() for x in data)
        if i in probes: errs.append(stock_check(m,page,data))
        values.append(data)
        if (i+1)%32==0:print('pages scored',i+1,'elapsed',round(time.monotonic()-start,2),flush=True)
    log('tree vs unmodified forward and separate pointer mute, pages',len(probes),'explicit Y probes',len(probes)*2*4*len(Y),'max log error',max(errs),'PASS')
    log('teacher-forced grid complete: pages',len(pages),'X',len(X),'Y',len(Y),'arms incl sign controls',len(P)+2,'laws',len(flavors))
    result={'counts':cnt,'source':digest(worker/'output.txt'),'values':[t.stack(q,1) for q in zip(*values)]}
    t.save(result,'scores.pt')
    assert digest(wt)==PIN and '_scores' not in vars(m) and digest(worker/'PREREG.md')==reg
    log('log-score cache only scores.pt',digest(Path('scores.pt')),'weights end',digest(wt),'PASS')
    print('independent replay PASS',flush=True)

if __name__=='__main__':
    start=time.monotonic();out=(worker/'output.txt').read_text()
    with open('replay.txt','w',encoding='utf8') as f:
        def log(*values): print(*values,file=f,flush=True)
        run()
