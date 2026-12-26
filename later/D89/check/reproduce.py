"""D89-v. Verify stock seeds, the intervention and the extra cohort. Run after screen.py, via dpy."""
import sys
sys.dont_write_bytecode=True
import math, statistics, random, csv, gzip, json, re, os
from collections import Counter, defaultdict
from pathlib import Path
from screen import (weight,digest,source,ref,orig,probe,show,unshow,texts,loadraw,split,start,
                    hist,clean,evaluate,strong,tick,han,lens)
sys.path.insert(0,str(Path.cwd().parents[1]))
from tools.common import torch,load
from torch.nn.functional import linear

def say(*args):
    print(*args,flush=True)
    with open('reproduce.log','a') as f:print(*args,file=f)

more=[('20261224-wave2-D08/corpus-fresh',1001,19000),('20261224-wave4-D26/corpus',26000001,20000),
      ('20261224-wave5-D40/corpus',40000001,20000),('20261224-wave5-D41/corpus',41000001,20000),
      ('20261224-wave6-D47/poems-fresh-on',4700001,10000),('20261225-xmas-D68/stock-poems',68000001,40000)]

def load_extra():
    allrows=[];seeds=[];live=[]
    for name,lo,size in more:
        f=Path('..',name+'.jsonl.gz'); h=digest(f);assert h in orig
        data=loadraw(f);assert len(data)==size
        if 'D68' in name:
            assert all(u['label']=='stock (original weights)' and u['seed']==j for j,u in enumerate(data,lo))
            data=[u['text'] for u in data]
        assert all(len(x)==81 and x.startswith('~') for x in data)
        say(name,lo,lo+size-1,size,h,'hits', [sum(w in x[1:] for x in data) for w in probe])
        allrows.extend(x[1:] for x in data);seeds.extend(range(lo,lo+size))
        live.extend([lo,lo+size//2,lo+size-1])
    assert len(set(seeds))==len(seeds) and not set(seeds).intersection(range(start,start+2*split)) and not set(seeds).intersection(range(4200001,4220001))
    say('Recheck stock seeds disjoint',len(seeds),'positions',sum(map(len,allrows)))
    return allrows,seeds,live

def recheck(c):
    # For a short list compute marginals by regex (overlapping forward lookahead).
    grams={w[i:i+n] for w in probe for n in (3,4,5) for i in range(len(w)-n+1)}
    gram={}
    for g in grams:
        q=re.compile(r'(?='+re.escape(g)+')')
        freq=Counter(m.start() for x in c for m in q.finditer(x));gram[g]=[freq[j] for j in range(81-len(g))]
    for w in probe:
        d=sum(w in x for x in c)
        for k in (3,4):
            r=evaluate(w,k,gram,d,2)
            s=f'{w} k={k} poems={d} mu={r[0]:.8g} lift={r[1]:.6g} adj={r[3]:.7g} strong={strong(d,r)}';say(s);assert s in orig

def flanks(a,b,c,seeds):
    hits=[];rows=[]
    for w in probe:
        for label,part,ss in [('discovery',a,range(start,start+split)),('heldout',b,range(start+split,start+2*split)),('recheck',c,seeds)]:
            pre=Counter();reps=0;occ=0
            for seed,x in zip(ss,part):
                t=x.find(w)
                if t<0:continue
                occ+=len(list(re.finditer('(?='+re.escape(w)+')',x)))
                hits.append(seed);left=x[t-1] if t else '';pre[left]+=1
                reps+=not clean(left+w) and left!='~'
                rows.append([label,str(seed),str(t+1),show(x[max(0,t-12):t]),w,show(x[t+len(w):][:12])])
            say('flanks',w,label,'poems',pre.total(),'matches',occ,'名',pre['名'],'extra left repeats',reps,'preceding',pre.most_common())
    with (ref/'candidate_contexts.tsv').open() as f:assert rows==list(csv.reader(f,delimiter='\t'))[1:]
    say('All contexts match',len(rows))
    return hits

# Independent layer code: directly sum non-normalized vocab and copy weights per character,
# then re-normalize after exponent 1/T. No method patches and no pointer subtraction.
def scores(m,ids):
    W=m.W;K=ids.size(1);dim=m.c['width'];pos=torch.arange(K)
    mask=pos[None,:]>pos[:,None]
    def unit(x):return x*torch.rsqrt(1e-6+x.square().mean(dim=-1,keepdim=True))
    def att(x,stem,index):
        q=linear(x,W[stem+'.q']);k=linear(x,W[stem+'.k'])
        prev=k.roll(1,dims=1);prev[:,0]=0
        k[:,:,:dim//2]=prev[:,:,:dim//2]
        s=torch.bmm(q,k.mT)/math.sqrt(dim)+W['position.'+str(index)][:K,:K]
        return s.masked_fill(mask,-math.inf)
    z=m.embed[ids]
    for i in range(m.c['layers']):
        stem=f'layers.{i}.';b=unit(z)
        for j in range(m.c['heads']):
            head=stem+'heads.'+str(j)
            values=linear(b,W[head+'.v']);prob=att(b,head,j).softmax(-1)
            z=z+linear(torch.bmm(prob,values),W[head+'.o'])
        z=z+linear(linear(unit(z),W[stem+'first']).clamp_min(0),W[stem+'second'])
    z=unit(z)
    vocab=(linear(z,m.unembed)+W['bias'][:K]).exp()
    copy=att(z,'pointer',m.c['heads']).exp()
    full=vocab.scatter_add(2,ids[:,None,:].expand_as(copy),copy)
    return full,vocab

def normalize(z):return z/z.sum(-1,keepdim=True)

def check_forward(m,x):
    ids=torch.tensor([m.encode('~'+s[:-1]) for s in x]);cache={}
    stock=m.forward(ids,cache).exp();joint,vocab=scores(m,ids)
    e1=(normalize(joint)-stock).abs().amax().item()
    copy=cache['copy']; remain=stock.scatter_add(2,ids[:,None,:].expand_as(copy),-copy)
    e2=(normalize(vocab)-normalize(remain)).abs().amax().item()
    say('Unnormalized-weight path vs stock, and vocabulary-only vs cache, max_abs_err',e1,e2)
    assert max(e1,e2)<1e-9

def stock_replay(m,origrows,extra,seeds,live,contexts):
    known=dict(zip(seeds,extra))
    def row(seed):return origrows[seed-start] if start<=seed<start+len(origrows) else known[seed]
    def match(seed):return m.generate('~',80,temperature=.85,seed=seed)=='~'+row(seed)
    for label,group in [('D53',[start+round(j*(len(origrows)-1)/23) for j in range(24)]),('extra',live),('candidate witnesses',sorted(set(contexts)))]:
        ok=sum(match(s) for s in group); say('Stock generate',label,f'{ok}/{len(group)}',tick());assert ok==len(group)
    ritual=m.generate('~',80,temperature=.85,seed=20261225)
    assert ritual+'\n'==(ref/'poem.txt').read_text() and show(ritual) in orig
    Path('poem.txt').write_text(ritual+'\n')
    say('Restored D89 ritual seed=20261225',show(ritual))

def conditional_probs(m,ending,n):
    # Each string ends in the forced tail; gather only its last n transitions.
    results=[]
    for b in range(0,len(ending),24):
        lines=ending[b:b+24];t=max(map(len,lines))
        data=torch.tensor([m.encode('~'+x.ljust(t,'~')) for x in lines]);rows=torch.arange(len(lines))[:,None]
        j=torch.tensor([len(x) for x in lines])[:,None]+torch.arange(-n,0)
        outcomes=data[rows,j+1];ratios=[]
        for v in scores(m,data[:,:-1]):
            p=v[rows,j].pow(1/.85);p[:,:,1]=0
            token=normalize(p).gather(2,outcomes[:,:,None]).squeeze(-1)
            ratios.append(token.prod(-1).tolist())
        results.extend(zip(*ratios))
    return results

def pointer(m,b,lists):
    got={};declared=set()
    with (ref/'spans.tsv').open() as f:
        for r in csv.DictReader(f,delimiter='\t'):
            if r['priority']=='1':declared.add(unshow(r['span']))
            if r['boost']:got[unshow(r['span'])]=float(r['boost'])
    assert set(lists['possible'])<=got.keys()
    winners=set();errors=[]
    for w in sorted(set(lists['clean'])|got.keys()):
        ys=[x[:x.index(w)+len(w)] for x in b if w in x]
        vals=conditional_probs(m,ys,len(w)-4)
        boost=statistics.fmean(math.log(u/v) for u,v in vals)
        if w in got:errors.append(abs(boost-got[w]))
        if w in lists['clean']:
            yes=w in lists['possible'] and boost<=math.log(3)
            if yes:winners.add(w)
            say(f'first match {show(w)} n={len(vals)} mean_log={boost:+.6f} geometric={math.exp(boost):.6g} priority={yes}')
    say('All recorded boosts tested',len(errors),'max abs log error',max(errors),'cut <=3 after 4, temperature 0.85',tick())
    assert max(errors)<1e-9 and winners==declared==set(probe)
    say('Priority set reproduced',len(winners),sorted(winners))

def continuation(m,c):
    rng=random.Random(8917)
    for w in probe:
        head=w[:4];end=w[4:]
        opp=[x[:m0.start()+4]+end for x in c for m0 in re.finditer('(?='+re.escape(head)+')',x) if m0.start()+len(w)<=len(x)]
        n=len(opp);b=min(1536,n);selection=rng.sample(range(n),b)
        order=sorted(range(n),key=lambda j:len(opp[j]))
        raw=conditional_probs(m,[opp[j] for j in order],len(end));vals=dict(zip(order,raw))
        u,v=zip(*(vals[j] for j in selection));a=n*statistics.fmean(u);d=n*statistics.fmean(v)
        s=f'{w} opportunities={n} measured={b} stock_expected_windows={a:.6f} off_expected_windows={d:.6f} stock/off={a/d:.6f}'
        say(s);assert all(word in orig for word in s.split())
        full,off=map(math.fsum,zip(*raw))
        say(f'Verifier census, not a change to the registered sample: {w} all={n} stock={full:.8f} muted={off:.8f} ratio={full/off:.8f}')

def pairs(m,lists):
    # Independent vocab-only sampling using stock generate() with a separate logits implementation.
    class NoCopy(type(m)):
        def forward(self,ids,cache=None):return scores(self,ids)[1].log()
    vm=object.__new__(NoCopy);vm.__dict__.update(m.__dict__)
    strongset=set(lists['passed']);cl=set(lists['clean']);found=[]
    for arm,net in [('on',m),('off',vm)]:
        ss=set();cc=set()
        for part,first in [('',4200001),('fresh-',4210001)]:
            name=Path('../20261224-wave5-D42',f'poems-{part}{arm}.jsonl.gz')
            assert digest(name) in orig
            rows=texts(name);assert len(rows)==10000
            for i in (0,4999,9999):assert net.generate('~',80,temperature=.85,seed=first+i)=='~'+rows[i]
            for seed,x in enumerate(rows,first):
                for l in lens:
                    for j in range(81-l):
                        w=x[j:j+l]
                        if w in strongset:ss.add(seed)
                        if w in cl:cc.add(seed)
        say('D42',arm,'verified replay 6/6, 20000 poems; any strong',len(ss),'any strong clean',len(cc));found.append(ss)
    say('D42 matching both arms',len(found[0]&found[1]))
    assert (len(found[0]),len(found[1]),len(found[0]&found[1]))==(3814,330,132)

def source_match(rows,lists):
    p=Path('../20261225-xmas-D65/recovered-corpus.jsonl');assert digest(p) in orig
    pieces=[]
    for line in p.read_text().splitlines():
        obj=json.loads(line)
        for _,s in obj['sentences']:
            norm=re.sub(r'[。，？！~ \n]','',s)
            pieces.extend((obj['id'],seg) for seg in re.findall('[\u3400-\u9fff]{4,}',norm))
    say('D65 normalized runs',len(pieces))
    assert not any(han(w) in seg for w in probe for _,seg in pieces)
    combined='|'.join(s for _,s in pieces)
    full=[show(w) for w in lists['passed'] if len(han(w))>=4 and han(w) in combined]
    say('D65 normalized strong matches',full,'shortlist 0')
    # Start at long reported size; no 14-mer shared implies nothing longer shared.
    rr=[han(x) for x in rows]
    for n in (13,14):
        words=defaultdict(set)
        for id_,s in pieces:
            for j in range(len(s)+1-n):words[s[j:j+n]].add(id_)
        results={(x[i:i+n],seed) for seed,x in enumerate(rr,start) for i in range(len(x)+1-n) if x[i:i+n] in words}
        say('D65 length',n,'word-seed pairs',len(results),[(w,seed,words[w]) for w,seed in results])
        if n==13:assert len(results)==1 and list(words[next(iter(results))[0]])==['U176']
        else:assert len(results)==0

def main():
    Path('reproduce.log').write_text('')
    h=digest(weight);assert h in orig
    say('D89-v pointer and recheck audit',digest('reproduce.py'),'weights start',h)
    x=texts();a,b=x[:split],x[split:];c,seeds,live=load_extra()
    recheck(c);hits=flanks(a,b,c,seeds)
    lists=json.loads(Path('independent.json').read_text())
    m=load(threads=1); assert torch.get_num_threads()==1 and m.embed.device.type=='cpu'
    assert set(''.join(x+c))<=set(m.vocab)-{'＊'}
    say('CPU threads=1 vocabulary OK')
    check_forward(m,b[:16]);stock_replay(m,x,c,seeds,live,hits)
    pointer(m,b,lists);continuation(m,c);pairs(m,lists);source_match(x,lists)
    say('weights end',digest(weight));assert h==digest(weight)
    say('MODEL AND DIAGNOSTICS PASS',tick())

if __name__=='__main__':
    with torch.inference_mode():main()
