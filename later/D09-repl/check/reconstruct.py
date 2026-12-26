"""Remeasure all natural and forced rows. Use stock cache, bilinear rescore,
scalar prefix search, and match the full contents of each submitted TSV.
No loading of submitted code. Run after generate.py with dpy.
"""
import sys
sys.dont_write_bytecode=True
from generate import log,sha,stamp,base,weight,integrity,load,torch,Path,json,math,hashlib
from selection import selection,han
import csv, collections, statistics

class Check:
    def __init__(self, model):
        self.model=model
        self.lookup=model._scores
        model._scores=self.observe
        w=model.W
        self.tab=w['position.2'][:80,:80]
        self.qk=[q.T @ k/math.sqrt(model.c['width']) for q,k in zip(w['pointer.q'].chunk(2),w['pointer.k'].chunk(2))]
        self.count=[0,0]; self.err=[0.0,0.0]; self.diff=[0,0]
    def observe(self,x,name,index):
        if name=='pointer': self.state=x
        return self.lookup(x,name,index)
    def eval(self, tokens, natural):
        cache={}; stock=self.model.forward(tokens,cache=cache)
        c=cache['copy']
        # Independent bilinear dot products indexed by ORIGINAL character position.
        x=self.state
        prior,local=[(x @ mat) @ x.mT for mat in self.qk]
        lag=torch.nn.functional.pad(prior[:,:,:-1],(1,0))
        s=local+lag+self.tab
        s.masked_fill_(torch.ones_like(s,dtype=torch.bool).triu(1),-torch.inf)
        v=x @ self.model.unembed.T + self.model.W['bias'][:80]
        joint=torch.cat((s,v),dim=-1).softmax(-1)
        pred=joint[:,:,80:].scatter_add(-1,tokens[:,None,:].expand(-1,80,-1),joint[:,:,:80])
        ix=int(not natural); self.count[ix]+=tokens.numel()
        self.err[ix]=max(self.err[ix],float((joint[:,:,:80]-c).abs().max()),float((stock.exp()-pred).abs().max()))
        self.diff[ix]+=int(s.argmax(-1).ne(c.argmax(-1)).sum())
        assert self.err[ix]<=1e-9 and self.diff[ix]==0 and torch.isfinite(stock).all()
        # Other scores can be obtained independently by removing a component from log-copy.
        def winner(remove): return (c.log()-remove).argmax(-1)
        if natural:
            return stock, c, torch.stack([c.argmax(-1),winner(self.tab),winner(lag),winner(local)],dim=-1)
        return c[:,-1,:].log()

def compare(name,data):
    with (base/name).open() as h: expected=list(csv.DictReader(h,delimiter='\t'))
    assert len(data)==len(expected),(name,len(data),len(expected))
    worst=0; nonzero=0
    for r,e in zip(data,expected):
        assert r.keys()==e.keys(),(name,r.keys()^e.keys())
        for key,val in r.items():
            delta=abs(val-float(e[key])); worst=max(worst,delta); nonzero+=int(delta!=0)
            assert delta<1e-9,(name,r['seed'],key,val,e[key])
    log('Regenerated',name,len(data),'x',len(data[0]),'fields; max absolute error',worst,'values nonidentical below tolerance',nonzero)

def count_page(seed,p,ab,tab,c,wins,donors,is_donor):
    scores=collections.Counter(dict.fromkeys(('rows eligible hit uniform near nearU same nearBare hitBare hitNoShift hitNoCurrent hitPos multi newest bareMulti bareNewest cjk cjkHit cjkUniform far farHit farUniform bEligible bOther bTotal nMatches gapQuery gapMatch').split(),0))
    for k in range(21): scores[f'k_{k}']=0.
    for k in range(6): scores[f'win_{k}']=0; scores[f'mass_{k}']=0.
    scores['seed']=seed
    rep=dict(seed=seed,eligible=0,covered=0,own=0,replay=0.)
    for t in range(20,80):
        tok=p[t]; history=p[:t]; visible=t+1; top,nt,no_lag,no_local=wins[t]
        assert max(wins[t])<=t
        masses=c[t][:visible]; prob=sum(masses)
        scores['rows']+=1; scores['bTotal']+=prob
        scores['near']+=int(top>=t-2); scores['nearU']+=3/visible
        scores['same']+=int(top==nt); scores['nearBare']+=int(nt>=t-2)
        off=masses[::-1]; ranges=[0,1,2,3,6,11,visible]
        for group in range(6):
            start,end=ranges[group:group+2]; scores[f'mass_{group}']+=sum(off[start:end]); scores[f'win_{group}']+=int(start<=t-top<end)
        for k,val in enumerate(off[:21]): scores[f'k_{k}']+=val
        if tok not in history:
            scores['bOther']+=prob
            continue
        targets={i for i,w in enumerate(history,start=1) if w==tok}
        hits=top in targets; n=len(targets); last=max(targets); chance=n/visible
        scores['bEligible']+=prob; scores['eligible']+=1; scores['hit']+=int(hits); scores['uniform']+=chance
        scores['hitBare']+=nt in targets; scores['hitNoShift']+=no_lag in targets; scores['hitNoCurrent']+=no_local in targets
        # position-only peak is always 1 back here; argmax independently checked below
        scores['hitPos']+=(t-1 in targets)
        if n>1:
            scores['multi']+=hits; scores['newest']+=(top==last); scores['bareMulti']+=(nt in targets); scores['bareNewest']+=(nt==last)
        if han(ab[tok]):
            scores['cjk']+=1; scores['cjkHit']+=hits; scores['cjkUniform']+=chance
            if n==1 and t-last>=11: scores['far']+=1; scores['farHit']+=hits; scores['farUniform']+=chance
        scores['nMatches']+=n
        fg=[]; bg=[]
        for j,mass in enumerate(masses): (fg if j in targets else bg).append(math.log(mass)-tab[t][j])
        advantage=statistics.fmean(fg)-statistics.fmean(bg)
        scores['gapQuery']+=advantage; scores['gapMatch']+=n*advantage
        key=(t,tok,n)
        if is_donor: donors[key].append(top)
        else:
            rep['eligible']+=1
            pool=donors.get(key)
            if pool:
                rep['own']+=hits; rep['covered']+=1
                rep['replay']+=sum(j in targets for j in pool)/len(pool)
    return dict(scores),rep

def do_trial(s,j,pp):
    labels='ABCD'; row={'seed':s,'n':1}
    winners=pp.argmax(-1).tolist(); d=(pp[:,j[0]]-pp[:,j[1]]).tolist()
    for l,pos,winner,value in zip(labels,j,winners,d):
        row['j'+l]=pos; row['winner'+l]=winner; row['diff'+l]=value
    row['ties']=d.count(0.)
    row['switch']=int(d[0]>0 and d[1]<0); row['sham']=int(d[2]>0 and d[3]<0)
    row['margin']=(d[0]-d[1])*.5; row['shamMargin']=(d[2]-d[3])*.5
    row['both']=int(winners[:2]==j[:2]); row['shamBoth']=int(winners[2:]==j[:2])
    return row

@torch.inference_mode()
def run():
    log('Remeasurement',stamp()); integrity()
    try: m=load(threads=1)
    except Exception as e:
        log('blocked:',repr(e)); raise
    x=[json.loads(line) for line in Path('ids.jsonl').read_text().splitlines()]
    assert [s for s,p in x]==list(range(1709257101,1709259149))
    hh=hashlib.sha256(''.join(m.decode(p) for s,p in x).encode()).hexdigest()
    assert hh in (base/'output.txt').read_text()
    oracle=Check(m); tab=oracle.tab.tolist()
    assert oracle.tab[20:].argmax(-1).tolist()==list(range(19,79))
    out=[]; donors=collections.defaultdict(list); replay=[]; forced=[]; trials=[]; draws=0
    for j in range(0,len(x),32):
        block=x[j:j+32]
        tokens=torch.tensor([p[:80] for s,p in block])
        stock,c,winner=oracle.eval(tokens,True)
        stock[:,:,1]=-torch.inf
        probs=(stock/.85).softmax(-1)
        for i,((seed,page),masses,wins) in enumerate(zip(block,c.tolist(),winner.tolist())):
            g=torch.Generator().manual_seed(seed)
            assert [torch.multinomial(q,1,generator=g).item() for q in probs[i]]==page[1:]
            draws+=len(page)-1
            r,u=count_page(seed,page,m.vocab,tab,masses,wins,donors,j+i<1024)
            out.append(r)
            if j+i>=1024: replay.append(u)
            selected,_,_,_=selection(page,seed,m.vocab)
            if len(selected)==4: forced.append((seed,selected,page[:79]))
        if len(out)%512==0: log('natural pages',len(out),stamp())
    log('Token-by-token stock draws match:',draws,'across',len(x),'seeds. Donor cells',len(donors),'test pages',len(replay))
    for j in range(0,len(forced),8):
        block=forced[j:j+8]
        tokens=torch.tensor([p+[p[i-1]] for s,indices,p in block for i in indices])
        logcopy=oracle.eval(tokens,False).reshape(-1,4,80)
        trials.extend(do_trial(s,ix,lp) for (s,ix,p),lp in zip(block,logcopy))
    log('Independent bilinear rescore vs stock forward, all rows; copy and next-token combined max error')
    for label,n,e,diff in zip(['natural','forced'],oracle.count,oracle.err,oracle.diff): log(label,n,'max',e,'top slot disagreements',diff)
    assert oracle.count==[len(x)*80,len(trials)*4*80]
    for name,rows in [('poem-sums.tsv',out),('replay.tsv',replay),('cue-trials.tsv',trials)]: compare(name,rows)
    data={'natural':out,'replay':replay,'trials':trials,'profile':tab[79][::-1][:21]}
    Path('redone.json').write_text(json.dumps(data,separators=(',',':')))
    log('Independent measurements saved',sha(Path('redone.json')),'model',sha(weight),stamp())
if __name__=='__main__': run()
