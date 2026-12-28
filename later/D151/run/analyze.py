"""D151. Only from this directory: dispatcher/dpy analyze.py
Run includes the archival audit; produces output.txt, matched.tsv, fresh.jsonl and poem.txt.
"""
import sys
sys.dont_write_bytecode = True
import os, time, csv, json, hashlib, math, traceback, contextlib
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd()
os.environ['TMPDIR'] = str(HERE)
sys.path.insert(0, str(HERE.parents[1]/'tools'))
import torch
from common import load, WDIR
from daughter import rms_norm as rms

D = torch.float64
OLD = HERE.parent/'20261225-burn-D02-repl.cut1'
WEIGHT = Path(WDIR)/'model.safetensors'
PIN = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
PLAN = '96f8593cf28f809f040b51b0dd93b375f3306d836263c60ade65d43e7788194d'
REF = {'poems-B.jsonl':'06e47292028c3701887237198818242137e1654808948e235f3b3279b9287e5c',
       'poems-C.jsonl':'630eed01f8c998e30e0b90b48212fa0bc78d34b238298b08c156998522613018',
       'transfer-B-to-C.tsv':'ad7886d52011463a8b65f334bd94cd2dd336b7998c76ab55f0141da10f10bb3e',
       'transfer-B-to-crossC.tsv':'00543924a814b4cefbeb67ed99554942881508b4725532549403ea12d5757896'}
U = [8,30]
MARKS = '。，？！'
BREAKS = '~\n 。，？！'
K, N, T = 32, 256, 32
SEED = 151271000
START = time.monotonic()

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def elapsed(): return f'{time.monotonic()-START:.2f}s'
def txt(c): return {'\n':'⏎',' ':'␣'}.get(m.vocab[int(c)], m.vocab[int(c)])
def err(x,y): return float((x-y).abs().max())
def gate(ok, label):
    print('PASS' if ok else 'FAIL',label)
    if not ok: raise AssertionError(label)

def sampler(p):
    lp = p.log()
    lp[...,1] = -torch.inf
    return (lp/.85).softmax(-1)

def best(y,col):
    # Exhaustive across positive level sets; at a new level only labels
    # receiving new positives can improve. Count the entire tie together.
    freq = Counter(y.tolist())
    ranks = sorted(zip(col.tolist(), y.tolist()),reverse=True)
    count = Counter(); key = (-1,); i=0
    while i<len(ranks) and ranks[i][0]>0:
        v = ranks[i][0]; touched=set()
        while i<len(ranks) and ranks[i][0]==v:
            c=ranks[i][1]; touched.add(c); count[c]+=1; i+=1
        bot = ranks[i][0] if i<len(ranks) else 0.
        for c in touched:
            if freq[c]<5: continue
            trial=(count[c]/max(freq[c],i), 2*count[c]/(freq[c]+i), v, -c)
            if trial>key:
                key=trial; pick=(c,(v+bot)*.5,count[c],i,freq[c])
    return pick

def breakdown(name,prev,act,mask=None):
    if mask is None: mask=torch.ones_like(prev,dtype=torch.bool)
    hit=act>cuts
    for label,sel in [('all',mask),('Han',mask&~boundary[prev]),('boundary',mask&boundary[prev])]+[(txt(c),mask&(prev==c)) for c in BIDS]:
        n=int(sel.sum())
        if not n: continue
        line=f'{name} prev={label} n={n}'
        for j,u in enumerate(U):
            h=int(hit[...,j][sel].sum()); a=float(act[...,j][sel].mean())
            line+=f' | n{u} hits={h}/{n} misses={n-h} R={h/n:.6f} ({100*h/n:.3f}%) mean={a:.6f}'
        print(line)

def audit():
    global cuts
    print('\nPHASE I D02-repl.cut1 | re-score archived poems with stock, not the redo')
    oldlog=(OLD/'output.txt').read_text()
    for fn,dig in REF.items():
        gate(sha(OLD/fn)==dig and dig in oldlog,fn+' original digest '+dig)
    gate('CHECKSUM GATES PASS' in oldlog and 'weights end sha256 '+PIN in oldlog,'old log checksums')
    def ref(s):
        with (OLD/f'transfer-B-to-{s}.tsv').open() as f:
            rows=list(csv.DictReader(f,delimiter='\t'))
        return [next(r for r in rows if int(r['neuron'])==u and r['layer']=='0') for u in U]
    natural=ref('C'); cross=ref('crossC')
    cuts=torch.tensor([float(r['tau']) for r in natural],dtype=D)
    gate(all(x['tau']==y['tau'] and x['target']==y['target']=='。' for x,y in zip(natural,cross)),'same archived B cuts, target 。')
    good=True
    for tag,n,s in [('B',240,250212500),('C',960,250222500)]:
        rec=[json.loads(line) for line in (OLD/f'poems-{tag}.jsonl').read_text().splitlines()]
        assert [r['seed'] for r in rec]==list(range(s,s+n))
        ids=torch.tensor([m.encode(r['text']) for r in rec]); assert ids.shape==(n,81)
        assert (ids[:,0]==0).all() and not (ids==1).any()
        gate(m.generate('~',80,.85,s)==rec[0]['text'],f'{tag} {n} poems, seeds {s}..{s+n-1}, regenerated first poem')
        x=ids[:,:80]; y=x.flatten(); target=y==dot; acts=[]
        for group in x.split(32):
            cache={}; m.forward(group,cache)
            acts.append(cache['layers.0.mlp'][...,U].reshape(-1,2))
        a=torch.cat(acts)
        for j,u in enumerate(U):
            fired=a[:,j]>cuts[j]
            hits,total,opps=int((fired&target).sum()),int(fired.sum()),int(target.sum())
            print(f'{tag} natural n{u} Bcut={cuts[j]:.17g} ({cuts[j]:.9f}) TP/fires/n={hits}/{total}/{opps} P={hits/total:.6f} R={hits/opps:.6f}')
            good &= hits>=.90*max(total,opps)
            if tag=='B':
                c,v,h,f,k=best(y,a[:,j]); print(f'independent all-label scan n{u} target={txt(c)} cut={v:.17g} abs_err={abs(v-cuts[j].item()):.3e}')
                good &= c==dot and abs(v-cuts[j].item())<1e-9 and (h,f,k)==(hits,total,opps)
            else:
                good &= (hits,total,opps)==tuple(int(natural[j][k]) for k in ('TP','fires','n'))
    # Truncate at t+1 for actual insertions, ignore the original next character.
    forced=[]; prev=[]
    for i,row in enumerate(x[:158]):
        t=i%79+1; z=row[:t+1].clone(); z[t]=dot
        cache={}; m.forward(z[None],cache)
        forced.append(cache['layers.0.mlp'][0,t,U]); prev.append(int(z[t-1]))
    a=torch.stack(forced); prev=torch.tensor(prev)
    breakdown('crossC forced 。',prev,a)
    for j,r in enumerate(cross):
        hit=int((a[:,j]>cuts[j]).sum())
        good &= hit==int(r['TP']) and len(a)==int(r['n']) and f'{hit/len(a):.6f}'==('0.968354','0.835443')[j]
    print('PREMISE', 'REPRODUCED' if good else 'FAILED', 'selected cutoff transfer and forced recall only;',elapsed())
    return good

# Incremental forward. Key cache slots contain the current right half and
# the preceding left half. A hypothetical append overwrites no prefix slot.
class KV:
    def __init__(self,b,t,empty=False):
        self.b=b; self.k={}; self.v={}
        if not empty:
            for name in modules:
                self.k[name]=torch.zeros(b,t+1,128,dtype=D)
                if name!='pointer': self.v[name]=torch.empty(b,t,128,dtype=D)
    def fork(self,rows,t):
        k=KV(len(rows),0,True)
        for name in modules:
            k.k[name]=self.k[name][rows,:t+3]
            if name!='pointer': k.v[name]=self.v[name][rows,:t+2]
        return k
    def fill(self,h,name):
        # Teacher-forced prefix, excluding current sign.
        t=h.size(1); k=h@W[name+'.k'].T
        self.k[name][:,1:t+1,:64]=k[:,:,:64]
        self.k[name][:,:t,64:]=k[:,:,64:]
        if name!='pointer': self.v[name][:,:t]=h@W[name+'.v'].T
    def scores(self,h,name,idx,s):
        q=h@W[name+'.q'].T; k=h@W[name+'.k'].T; buf=self.k[name]
        buf[:,s,64:]=k[:,64:]; buf[:,s+1,:64]=k[:,:64]
        return torch.bmm(buf[:,:s+1],q.unsqueeze(-1)).squeeze(-1)/math.sqrt(128)+W[f'position.{idx}'][s,:s+1]
    def layer(self,x,l,s):
        h=rms(x); add=0
        for i in (0,1):
            name=f'layers.{l}.heads.{i}'
            a=self.scores(h,name,i,s).softmax(-1)
            v=self.v[name]; v[:,s]=h@W[name+'.v'].T
            add=add+torch.bmm(a[:,None],v[:,:s+1]).squeeze(1)@W[name+'.o'].T
        x=x+add; act=(rms(x)@W[f'layers.{l}.first'].T).relu()
        return x,act
    def finish(self,x,ids):
        s=ids.size(1)-1
        x,a=self.layer(x,1,s); h=rms(x+a@W['layers.1.second'].T)
        logits=h@m.unembed.T+W['bias'][s]
        both=torch.cat((logits,self.scores(h,'pointer',2,s)),1).softmax(-1)
        return both[:,:384].scatter_add(1,ids,both[:,384:])
    def step(self,ids):
        x,a=self.layer(m.embed[ids[:,-1]],0,ids.size(1)-1)
        return self.finish(x+a@W['layers.0.second'].T,ids),a[:,U]
    def forced(self,t):
        return self.layer(m.embed[dot].expand(self.b,-1),0,t)[1][:,U]

def layout(prefix):
    # prefix as list of ids, including the last Han
    j=len(prefix)-1
    while prefix[j] not in BIDS: j-=1
    k=j
    while prefix[k]!=0: k-=1
    return (len(prefix),len(prefix)-1-j,prefix[j],len(prefix)-1-k,prefix[-1])

def match(rows,ps,t):
    bags=[defaultdict(list) for _ in range(3)]
    for i,r in enumerate(rows):
        if r[-1] in BIDS or .05<ps[i]<.15: continue
        key=layout(r)
        for d,k in zip(bags,(key,key[:3]+key[-1:],key[:-1])): d[k].append(i)
    pairs=[]
    for which,d in enumerate(bags):
        bank=[]
        for ix in d.values():
            ix.sort(key=lambda i:(ps[i],i))
            lo=[i for i in ix if ps[i]<=.05]
            if not lo: continue
            for i in reversed(ix):
                if ps[i]<.15 or not lo: break
                for a,j in enumerate(lo):
                    if which==2 and rows[i][-1]==rows[j][-1]: continue
                    bank.append((i,j)); lo.pop(a); break
        if bank: assert len(set(sum(([i,j] for i,j in bank),[])))==2*len(bank)
        pairs.append(bank)
    # In this cross the first side is Han, the second boundary.
    han=[i for i,r in enumerate(rows) if r[-1] not in BIDS]
    sep=[i for i,r in enumerate(rows) if r[-1] in BIDS]
    pairs.append(list(zip(han,sep)) if t%4==0 else [])
    return pairs

def stock_check(ids,p=None,a=None):
    c={}; raw=m.forward(ids,c).exp()
    if p is not None:
        checks['preforward']=max(checks['preforward'],err(p,raw[:,-1]))
        checks['writing']=max(checks['writing'],err(sampler(p),sampler(raw[:,-1])))
    if a is not None: checks['L0']=max(checks['L0'],err(a,c['layers.0.mlp'][:,-1,U]))

def fresh():
    print('\nPHASE II raw P(。) before forcing, T=1 unmasked, pointer on; draw law 0.85, ＊ masked')
    print(f'{K} blocks x {N} = {K*N} fresh ~ continuations, {T} draws = {K*N*T} prefixes, seeds {SEED}..{SEED+K-1}')
    xs=[]; ps=[]; acts=[]; primary=[]; relaxed=[]; other=defaultdict(list)
    with Path('fresh.jsonl').open('w') as out:
        for b in range(K):
            g=torch.Generator().manual_seed(SEED+b)
            cache=KV(N,T+1); x=torch.zeros((N,T+1),dtype=torch.long)
            pp=[]; aa=[]; drawn=[]; unit=[]
            for t in range(1,T+1):
                ids=x[:,:t]; raw,a=cache.step(ids); p=raw[:,dot]
                # Generation uses the same raw probabilities, not the sign trial.
                draw=torch.multinomial(sampler(raw),1,generator=g)[:,0]; x[:,t]=draw
                f=cache.forced(t); pp.append(p); aa.append(f)
                if b in (0,15,31):
                    drawn.append(raw); unit.append(a)
                    st=torch.cat((ids[:4],torch.full((4,1),dot)),dim=1)
                    stock_check(st,a=f[:4])
                if t<4: continue
                pairs=match(ids.tolist(),p.tolist(),t)
                for bank,dst in zip(pairs[:2],(primary,relaxed)):
                    dst.extend((t,b,i,j) for i,j in bank)
                # Different-character and Han/boundary prefix swaps. Original
                # HH, LL were scored above. Overwrite both last tokens in a
                # private branch using the history up to and excluding t-1.
                bank=pairs[2]+pairs[3]
                if not bank: continue
                ix=torch.tensor(bank); rows=ix.flatten()
                sub=cache.fork(rows,t-1); new=ids[rows].clone()
                new[:,-1]=ids[ix.flip(1).flatten(),-1]
                pr,_=sub.step(new); fa=sub.forced(t)
                if b in (0,15,31):
                    stock_check(new[:4],pr[:4]); stock_check(torch.cat((new[:4],torch.full((min(4,len(new)),1),dot)),1),a=fa[:4])
                hhll=torch.cat((p[rows,None],f[rows]),1).view(-1,2,3)
                hllh=torch.cat((pr[:,dot,None],fa),1).view(-1,2,3)
                grid=torch.stack([hhll[:,0],hllh[:,0],hllh[:,1],hhll[:,1]],dim=1)
                c=len(pairs[2])
                for name,z in [('diffHan',grid[:c]),('Han-boundary',grid[c:])]:
                    if len(z): other[name].append((b,z))
            if b in (0,15,31):
                cache0={}; stock=m.forward(x[:,:T],cache0).exp()
                pred=torch.stack(drawn,1); l0=torch.stack(unit,1)
                checks['generation raw']=max(checks['generation raw'],err(pred,stock))
                checks['generation sampler']=max(checks['generation sampler'],err(sampler(pred),sampler(stock)))
                checks['generation units']=max(checks['generation units'],err(l0,cache0['layers.0.mlp'][...,U]))
                # Check every actual draw by replaying the batched RNG with stock.
                gg=torch.Generator().manual_seed(SEED+b)
                rr=torch.cat([torch.multinomial(sampler(stock[:,t]),1,generator=gg) for t in range(T)],1)
                assert torch.equal(x[:,1:],rr)
                print(f'stock draw replay block {b} exact {rr.numel()}/{rr.numel()}')
            xs.append(x); ps.append(torch.stack(pp,1)); acts.append(torch.stack(aa,1))
            for i,row in enumerate(x.tolist()):
                out.write(json.dumps([b,i,m.decode(row)],ensure_ascii=False)+'\n')
            if b%8==7: print(f'generated {b+1}/{K} blocks {elapsed()}')
    gate(max(checks.values())<1e-9,'incremental, forced and crossed vs stock '+str(dict(checks)))
    X=torch.stack(xs); P=torch.stack(ps); A=torch.stack(acts)
    gate(not (X==1).any() and torch.isfinite(P).all() and torch.isfinite(A).all(),'valid fresh sample')
    print('fresh.jsonl sha256',sha('fresh.jsonl'))
    return X,P,A,sorted(primary),sorted(relaxed),other

# Independent full-sequence intervention used as a check on the cached edit.
def full_edit(ids,u,v):
    x=m.embed[ids]; t=ids.size(1)
    for l in (0,1):
        h=rms(x); z=0
        for i in (0,1):
            name=f'layers.{l}.heads.{i}'
            z=z+m._scores(h,name,i).softmax(-1)@(h@W[name+'.v'].T)@W[name+'.o'].T
        x=x+z
        a=(rms(x)@W[f'layers.{l}.first'].T).relu()
        if l==0: a[:,-1,u]=v
        x=x+a@W[f'layers.{l}.second'].T
    h=rms(x); logits=h@m.unembed.T+W['bias'][:t]
    mass=torch.cat((logits,m._scores(h,'pointer',2)),2).softmax(-1)
    return mass[:,-1,:384].scatter_add(1,ids,mass[:,-1,384:])

def interventions(ids,verify):
    # Input interleaves H, L pairs. Reconstruct only the cache of the original
    # prefix for layer 1 and the pointer. Last position is recomputed per arm.
    b,t=ids.shape; data={}; stock=m.forward(ids,data).exp()
    cache=KV(b,t); x=m.embed[ids]
    for l in (0,1):
        h=rms(x); z=0
        for i in (0,1):
            name=f'layers.{l}.heads.{i}'
            if l: cache.fill(h[:,:-1],name)
            z=z+data[name]@(h@W[name+'.v'].T)@W[name+'.o'].T
        x=x+z
        if l==0: pre=x[:,-1]
        x=x+data[f'layers.{l}.mlp']@W[f'layers.{l}.second'].T
    cache.fill(rms(x[:,:-1]),'pointer')
    a=data['layers.0.mlp'][:,-1]; read=a[:,U]
    out=[]
    for key,j,exchange in [('intact',-1,False),('mute8',0,False),('swap8',0,True),('mute30',1,False),('swap30',1,True)]:
        edit=a.clone()
        if j>=0:
            u=U[j]; edit[:,u]=a[:,u].reshape(-1,2).flip(1).flatten() if exchange else 0.
        q=cache.finish(pre+edit@W['layers.0.second'].T,ids)
        if j<0:
            checks['intact interventions']=max(checks['intact interventions'],err(q,stock[:,-1]))
        elif verify:
            n=min(8,b); ref=full_edit(ids[:n],u,edit[:n,u]); checks[key]=max(checks[key],err(q[:n],ref))
        out.append(torch.stack((q[:,targets],sampler(q)[:,targets]),1))
    return read,torch.stack(out,1)

def intervention_panel(ix):
    # Batch equal lengths, never mixing different length histories.
    acts=[]; outcomes=[]; q=0
    while q<len(ix):
        t=ix[q][0]; top=q+1
        while top<len(ix) and ix[top][0]==t: top+=1
        for s in range(q,top,32):
            part=ix[s:min(top,s+32)]; n=len(part); _,b,i,j=torch.tensor(part).T
            ids=X[b[:,None],torch.stack([i,j],1),:t].reshape(2*n,t)
            signs=torch.tensor([m.id[c] for c in MARKS])
            trials=torch.cat((ids.expand(len(MARKS),-1,-1),signs[:,None,None].expand(-1,2*n,1)),2).reshape(-1,t+1)
            a,y=interventions(trials,s==q)
            # [pair, mark, side, unit]; [pair, mark, side, condition, law, target]
            acts.append(a.reshape(4,n,2,2).transpose(0,1))
            outcomes.append(y.reshape(4,n,2,5,2,2).transpose(0,1))
        q=top
    return torch.cat(acts),torch.cat(outcomes)

class Panel:
    def __init__(self,b):
        self.b=b; self.n=len(b); self.counts=torch.bincount(b,minlength=K).double()
        self.den=boot@self.counts
    def stats(self,v,level=.95):
        assert v.shape==(self.n,) and torch.isfinite(v).all()
        sums=torch.bincount(self.b,weights=v.double(),minlength=K)
        reps=(boot@sums)[self.den>0]/self.den[self.den>0]
        tail=(1-level)/2
        lo,hi=torch.quantile(reps,torch.tensor([tail,1-tail],dtype=D)).tolist()
        return (float(sums.sum()/self.n),lo,hi)
    def line(self,label,v,level=.95):
        stats=self.stats(v,level)
        print(label,fmt(stats),f'CI={level*100:g}%')
        return stats

def fmt(stats): return '%+.6f [%+.6f, %+.6f]'%stats

def xreport(other):
    print('\nPREFIX SWAPS | HH HL LH LL = history then last char | diffHan: H=high, L=low; Han-boundary: H=Han, L=boundary, NOT p-selected')
    for name,chunks in other.items():
        z=torch.cat([v for _,v in chunks]); b=torch.cat([torch.full((len(v),),i) for i,v in chunks]); p=Panel(b)
        print(name,'pairs',len(z),'blocks',int((p.counts>0).sum()))
        groups={'pre P(。)':z[:,:,0]}
        for j,u in enumerate(U):
            groups[f'n{u} act/cut']=z[:,:,j+1]/cuts[j]
            groups[f'n{u} R']=(z[:,:,j+1]>cuts[j]).double()
        for key,g in groups.items():
            hh,hl,lh,ll=g.T
            hist=((hh-lh)+(hl-ll))/2; char=((hh-hl)+(lh-ll))/2; interaction=(hh-hl)-(lh-ll)
            assert err(hist+char,hh-ll)<1e-10
            print(name,key,'HH HL LH LL',' '.join(f'{v:.6f}' for v in g.mean(0).tolist()),'| gap',fmt(p.stats(hh-ll)),
                  '| history',fmt(p.stats(hist)),'| char',fmt(p.stats(char)),'| interaction',fmt(p.stats(interaction)))
            if abs(float((hh-ll).mean()))>.005:
                print(name,key,f'char share of signed gap {float(char.sum()/(hh-ll).sum()):.6f}')

def pairdata(ix,loosen=False):
    t,b,i,j=torch.tensor(ix).T; prev=X[b,i,t-1]
    assert (prev==X[b,j,t-1]).all() and not boundary[prev].any()
    layouts=[]
    for tt,bb,ii,jj in ix:
        a=layout(X[bb,ii,:tt].tolist()); z=layout(X[bb,jj,:tt].tolist())
        assert a[:3]==z[:3] and (loosen or a==z)
        layouts.append(a)
    ages=torch.tensor(layouts)[:,3]
    prior=torch.stack([P[b,k,t-1] for k in (i,j)],1)
    assert (prior[:,0]>=.15).all() and (prior[:,1]<=.05).all()
    act=torch.stack([A[b,k,t-1] for k in (i,j)],1)
    return t,b,prev,ages,prior,act

def sensitivity(label,b,prior,act):
    if len(b)==0: print(label,'empty'); return
    p=Panel(b)
    print(label,'pairs',len(b),'blocks',int((p.counts>0).sum()),'P(。) H L',' '.join(f'{v:.6f}' for v in prior.mean(0)))
    for j,u in enumerate(U):
        a=act[:,:,j]/cuts[j]; r=(a>1).double()
        print(label,f'n{u} R H={r[:,0].mean():.6f} L={r[:,1].mean():.6f} H-L',fmt(p.stats(r[:,0]-r[:,1])),
              '| act/cut H-L',fmt(p.stats(a[:,0]-a[:,1])))

def store(ix,pr,a,y):
    with Path('matched.tsv').open('w',newline='') as out:
        wr=csv.writer(out,delimiter='\t',lineterminator='\n')
        cols=['pair','t','block','row','side','prefix','prior','mark','n8','n30']
        cols += [f'{op}_{law}_{name}' for op in ('stock','off8','swap8','off30','swap30') for law in ('raw','writer') for name in ('newline','tilde')]
        wr.writerow(cols)
        for k,(t,b,h,l) in enumerate(ix):
            for side,r in enumerate((h,l)):
                words=json.dumps(m.decode(X[b,r,:t].tolist()),ensure_ascii=False)
                for ma,c in enumerate(MARKS):
                    wr.writerow([k,t,b,r,'HL'[side],words,float(pr[k,side]),c]+a[k,ma,side].tolist()+y[k,ma,side].flatten().tolist())
    print('matched.tsv sha256',sha('matched.tsv'))

def read_report(p,a,sign):
    print('\nREAD after insert | H=high pre P(。), L=low | R is call rate (recall only for 。); act/cut = response in own B cutoff units')
    r=(a>cuts).double(); d=r[:,:,0]-r[:,:,1]; norm=a/cuts; da=norm[:,:,0]-norm[:,:,1]
    for ma,c in enumerate(MARKS):
        for j,u in enumerate(U):
            v=a[:,ma,:,j]; h,l=v.T; rh,rl=r[:,ma,:,j].T; dh=d[:,ma,j]; dw=da[:,ma,j]
            print(f'{c} n{u} raw H={h.mean():.6f} L={l.mean():.6f} H-L',fmt(p.stats(h-l)),f'wins={int((h>l).sum())}/{p.n} ({(h>l).double().mean():.6f})',
                  f'| act/cut H={float((h/cuts[j]).mean()):.6f} L={float((l/cuts[j]).mean()):.6f} H-L',fmt(p.stats(dw)))
            print(f'{c} n{u} calls H={int(rh.sum())}/{p.n} ({rh.mean():.6f}) L={int(rl.sum())}/{p.n} ({rl.mean():.6f}) H-L',fmt(p.stats(dh)),
                  'pp',fmt(p.stats(100*dh)),f'H-only={int((dh>0).sum())} L-only={int((dh<0).sum())}')
            if ma==0: print(f'placebo random sides n{u} ΔR',fmt(p.stats(sign*dh)),'Δact/cut',fmt(p.stats(sign*dw)))
    a1=p.line('A1 。 n30 R gap (bar +0.050000)',d[:,0,1]); a2=p.line('A2 。 excess n30−n8 R gap (bar +0.030000)',d[:,0,1]-d[:,0,0])
    b1=p.line('B1 。 n30 act/cut gap (bar +0.030000)',da[:,0,1]); b2=p.line('B2 。 n30−n8 act/cut gap',da[:,0,1]-da[:,0,0]); b3=p.line('B3 。−avg(，？！) n30 act/cut gap',da[:,0,1]-da[:,1:,1].mean(1))
    return a1[0]>=.05 and a2[0]>=.03 and min(a1[1],a2[1])>0, b1[0]>=.03 and min(b1[1],b2[1],b3[1])>0

def wr_report(p,y,sign):
    print('\nWRITE | numbers in percentage points unless labeled | S=stock, Z=zero; effect=S−Z; exchange=mean within recipient [high donor−low donor], NOT restricted to cutoff-crossing pairs')
    print('LO = per-prefix log(p/(1-p)), O = p/(1-p); ODDS ratios are exp(mean difference in log odds), not ratios of mean probabilities')
    passed=False
    for ma,c in enumerate(MARKS):
        for law,label in enumerate(('raw','writer')):
            for g,target in enumerate(('newline','~')):
                v=y[:,ma,:,:,law,g]; base=v[:,:,0]
                tag=f'{c} {label} {target}'
                print(tag,'S H=%.6f%% L=%.6f%% gap'%(100*base[:,0].mean(),100*base[:,1].mean()),fmt(p.stats(100*(base[:,0]-base[:,1]))))
                for j,u in enumerate(U):
                    z=v[:,:,1+2*j]; sw=v[:,:,2+2*j]
                    if ma==0:
                        odds=lambda q:q/(1-q)
                        print(tag,f'n{u}',f'Z H={100*z[:,0].mean():.6f}% L={100*z[:,1].mean():.6f}%',
                              f'mean O stock H/L={odds(base)[:,0].mean():.6f}/{odds(base)[:,1].mean():.6f} Z H/L={odds(z)[:,0].mean():.6f}/{odds(z)[:,1].mean():.6f}')
                    for metric,fn in [('pp',lambda q:100*q),('LO',torch.logit)]:
                        s0,zero,swap=map(fn,(base,z,sw)); e=s0-zero; high,low=e.T
                        # S_H-Swap_H = high minus low activation on H recipient;
                        # Swap_L-S_L = high minus low activation on L recipient.
                        trH=s0[:,0]-swap[:,0]; trL=swap[:,1]-s0[:,1]; tr=(trH+trL)/2
                        exchange=p.stats(tr,.975)
                        print(tag,f'n{u}',metric,'S−Z H',fmt(p.stats(high)),'L',fmt(p.stats(low)),'pooled',fmt(p.stats(e.mean(1))),
                              'interaction',fmt(p.stats(high-low)),'exchange97.5',fmt(exchange),f'per recipient H/L {trH.mean():+.6f}/{trL.mean():+.6f}')
                        if ma==0 and metric=='LO':
                            print(tag,f'n{u}',f'geometric odds ratio intact/muted H={high.mean().exp():.6f} L={low.mean().exp():.6f} pooled={e.mean().exp():.6f} exchange={tr.mean().exp():.6f}')
                        if ma==0 and law==0 and metric=='pp':
                            passed0=abs(exchange[0])>=.25 and (exchange[1]>0 or exchange[2]<0)
                            print('C' if u==30 else 'control',tag,f'n{u} |exchange| >= 0.250000 pp, CI excludes zero:',passed0,'random-side placebo',fmt(p.stats(tr*sign,.975)))
                            if u==30: passed |= passed0
    return passed

def run():
    global m,W,dot,BIDS,boundary,modules,targets,checks,boot,X,P,A
    print('D151 | daughter-eim1 | L0 n8 vs n30 | runner-astra |',time.strftime('%Y-%m-%d %T %z'))
    print('weights start sha256',sha(WEIGHT)); print('PREREG start sha256',sha('PREREG.md'))
    print('analyze.py sha256',sha('analyze.py')); print('daughter.py sha256',sha(WEIGHT.parents[2]/'daughter.py'))
    gate(sha(WEIGHT)==PIN and sha('PREREG.md')==PLAN,'input pins')
    m=load(threads=1); W=m.W
    print(f'torch={torch.__version__} nice={os.nice(0)} threads={torch.get_num_threads()} dtype={m.embed.dtype} device={m.embed.device}')
    gate(torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==D,'CPU 1 thread float64')
    modules=[f'layers.{l}.heads.{i}' for l in range(2) for i in range(2)]+['pointer']
    BIDS=m.encode(BREAKS); dot=m.id['。']; targets=m.encode('\n~'); checks=defaultdict(float)
    boundary=torch.zeros(384,dtype=torch.bool); boundary[BIDS]=True
    gate(m.decode(BIDS)==BREAKS and all(i==1 or boundary[i] or '\u4e00'<=c<='\u9fff' for i,c in enumerate(m.vocab)),'boundary set ~ ⏎ ␣ 。 ， ？ ！; other generated glyphs Han')
    ok=audit()
    X,P,A,ix,loose,other=fresh()
    g=torch.Generator().manual_seed(151271999)
    boot=torch.zeros((5000,K),dtype=D).scatter_add_(1,torch.randint(K,(5000,K),generator=g),torch.ones((5000,K),dtype=D))
    print('\nBlock percentile bootstrap: 5000 resamples seed 151271999, CI 95% except exchange 97.5%, paired within block; random sides seed 151272000')
    breakdown('fresh uniform forced 。',X[:,:,:-1],A)
    breakdown('fresh sampled 。',X[:,:,:-1],A,X[:,:,1:]==dot)
    print('all fresh times 1..32, uniform forced; Han positions eligible for match at t=4..32')
    eligible=~boundary[X[:,:,3:-1]]; pool=P[:,:,3:][eligible]
    print(f'Han candidate prefix pool n={len(pool)} high >=0.15: {int((pool>=.15).sum())}, low <=0.05: {int((pool<=.05).sum())}')
    t,b,prev,age,prior,act=pairdata(ix); p=Panel(b)
    counts=Counter(prev.tolist()); lead=counts.most_common(1)[0][0]; first=age==t-1
    print(f'MAIN exact pairs={len(ix)} blocks={int((p.counts>0).sum())} min/max per block={int(p.counts.min())}/{int(p.counts.max())} first-stanza={int(first.sum())}/{len(ix)} ({100*first.double().mean():.3f}%)')
    print('previous types',len(counts),'leader share=%.3f%%'%(100*counts[lead]/len(ix)), ' '.join(f'{txt(c)}:{n}' for c,n in counts.most_common()))
    print('positions',' '.join(f'{c}:{n}' for c,n in sorted(Counter(t.tolist()).items())))
    print('nonidentical prefixes, pairing before mark sees no draw; pair-level P(。) gap',fmt(p.stats(prior[:,0]-prior[:,1])))
    sensitivity('exact',b,prior,act)
    for name,s in [('exclude '+txt(lead),prev!=lead),('later stanza',~first)]: sensitivity(name,b[s],prior[s],act[s])
    _,lb,_,_,lp,la=pairdata(loose,True); sensitivity('relax only distance to ~',lb,lp,la)
    xreport(other)
    print('\nPHASE III forced insertions, single-site zero and swap;',elapsed())
    am,y=intervention_panel(ix)
    checks['full stop repeated']=err(am[:,0],act)
    gate(max(checks.values())<1e-9 and torch.isfinite(y).all() and y.min()>0 and y.max()<1,'stock and full-sequence edit max abs <1e-9 '+str(dict(checks)))
    store(ix,prior,am,y)
    sign=torch.randint(0,2,(len(b),),generator=torch.Generator().manual_seed(151272000)).double()*2-1
    va,vb=read_report(p,am,sign)
    vc=wr_report(p,y,sign)
    votes=sum([va,vb,vc]); verdict=['REFUTED','PARTIALLY SUPPORTED','PARTIALLY SUPPORTED','SUPPORTED'][votes]
    adequate=p.n>=400 and int((p.counts>0).sum())>=20
    if not adequate or not ok: verdict='INCONCLUSIVE'
    print(f'\nA calls {va} | B activation {vb} | C continuation {vc} | {votes}/3 | adequate {adequate} | premise {ok}')
    Path('poem.txt').write_text(m.generate('~',80,.85,20261227))
    print('poem.txt stock seed 20261227 sha256',sha('poem.txt'))
    return verdict

if __name__=='__main__':
    out=Path('output.txt')
    if out.exists(): out.rename('prior-'+str(time.time_ns())+'.txt')
    v='INCOMPLETE'; rc=0
    with out.open('x',buffering=1) as f,contextlib.redirect_stdout(f),torch.inference_mode():
        try: v=run()
        except Exception:
            traceback.print_exc(file=f); rc=1
        finally:
            print('weights end sha256',sha(WEIGHT)); print('PREREG end sha256',sha('PREREG.md'))
            clean=sha(WEIGHT)==PIN and sha('PREREG.md')==PLAN
            if not clean: rc=1; v='INTEGRITY FAILURE'
            print('pins', 'PASS' if clean else 'FAIL','elapsed',elapsed())
            print('D151 VERDICT:',v)
    print('D151',v,elapsed(),'see output.txt'); sys.exit(rc)
