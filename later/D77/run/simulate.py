"""D77. Controlled edits to daughter.py and validated fast ancestral draws.
Reference uses the installed forward() with an in-memory score hook. The second
reader uses incremental KV (shifted half-key), packed heads and common random
numbers, following the lane D38/D70 batching technique. CPU double throughout.
"""
import sys
sys.dont_write_bytecode = True
from formulas import HERE, digest, load, sha, torch
import copy, math, time, gzip, json
from daughter import rms_norm

T, N, START, TEMP = 80, 2048, 7700000, 0.85
D = torch.float64
ARMS = ('stock', 'zero0', 'zero1', 'zero2', 'gate', 'route')
PAGES, LOG = HERE/'pages.jsonl.gz', HERE/'generation.txt'

def tables(m):
    return [m.W[f'position.{i}'] for i in range(3)]

class Ref:
    """Changed score rows only, leaving the stock mask and all other code alone."""
    def __init__(self,m,arm):
        self.m, self.arm = m, arm
        self.edit = copy.copy(m)
        self.edit.W = m.W.copy()
        self.orig = tables(m)
        self.extra = None
        self.tap = False
        pos = torch.arange(m.c['period']); offset = pos[:,None]-pos[None,:]
        # For the three literal ablations, set only legal cells to 0 in fresh arrays.
        for i,a in enumerate(self.orig):
            if arm == f'zero{i}': z = a.masked_fill(offset>=0,0.)
            elif arm == f'rev{i}': z = torch.where(offset>=0, a.gather(1,offset.clamp(min=0)), a)
            elif arm == f'plus{i}': z = a + (offset>=0)*torch.tensor(3.,dtype=D)
            elif arm == 'noBase' and i==2: z = a-(offset>=0)*a[1,0]
            elif arm == 'noSlope' and i==2: z = torch.where(offset>=0,a[1,0],a)
            else: continue
            assert torch.equal(z[offset<0],a[offset<0])
            if arm.startswith('rev'): assert torch.equal(z.sort(-1).values,a.sort(-1).values)
            self.edit.W[f'position.{i}']=z
        self.original_score = self.edit._scores
        self.edit._scores = self.score
        assert arm in ARMS or arm in ('rev0','rev1','rev2','noBase','noSlope','plus0','plus1','plus2','L0H0','L1H0','L0H1','L1H1')

    def score(self,x,name,i):
        s = self.original_score(x,name,i)
        T0 = x.shape[1]
        if i==2:
            if self.tap: self.extra=x
            if self.arm in ('gate','route'):
                z = s - self.orig[i][:T0,:T0]
                gap = z.logsumexp(-1,keepdim=True) - s.logsumexp(-1,keepdim=True)
                # Shift all slots identically to trade budgets while keeping relative scores.
                return s + gap if self.arm=='gate' else z - gap
        elif self.arm.startswith('L') and name==f'layers.{self.arm[1]}.heads.{self.arm[3]}':
            return s - self.orig[i][:T0,:T0]
        return s

    def read(self,ids):
        cache={}
        self.tap=True
        lp=self.edit.forward(ids,cache)
        self.tap=False
        V=(self.extra @ self.m.unembed.T + self.m.W['bias'][:ids.shape[1]]).softmax(-1)
        c=cache['copy']; g=c.sum(-1)
        h={f'L{l}H{i}':cache[f'layers.{l}.heads.{i}'] for l in (0,1) for i in (0,1)}
        self.extra=None
        return dict(p=lp.exp(),v=V,g=g,r=c/g[...,None],**h)

class Writer:
    def __init__(self,m):
        self.m=m
        W=m.W
        assert (m.c['width'],m.c['heads'],m.c['layers'],m.c['vocab'],m.c['period'])==(128,2,2,384,128)
        self.params=[]
        for l in (0,1):
            def w(i,key): return W[f'layers.{l}.heads.{i}.{key}'].T
            self.params.append((torch.cat([w(i,s) for s in 'qkv' for i in (0,1)],1).contiguous(),
                               torch.cat([w(i,'o') for i in (0,1)]).contiguous(),
                               W[f'layers.{l}.first'].T.contiguous(),W[f'layers.{l}.second'].T.contiguous()))
        self.packed = torch.cat([W['pointer.q'],W['pointer.k']]).T.contiguous()
        self.bias=W['bias']; self.a0,self.a1,self.a2=tables(m)
        self.poses=torch.stack((self.a0,self.a1))
        self.root=math.sqrt(m.c['width'])

    def draw(self,arm,seeds,trace=False):
        # Each 384-way, one-sample multinomial is an exponential race on CPU.
        # Match generator state across arms even when individual histories differ.
        m=self.m
        B=len(seeds); V=m.c['vocab']; mat=lambda *dims:torch.empty(*dims,dtype=D)
        race=mat(B,T,V)
        for n,seed in enumerate(seeds):
            race[n].exponential_(1.,generator=torch.Generator().manual_seed(seed))
        ids=torch.full((B,T+1),m.id['~'],dtype=torch.long)
        poses=self.poses.clone()
        if arm in ('zero0','zero1'): poses[int(arm[-1])].zero_() # only legal prefixes ever accessed
        keys=[mat(2*B,T,128) for _ in (0,1)]
        vals=[mat(2*B,T,128) for _ in (0,1)]
        lag=[torch.zeros(2*B,64,dtype=D) for _ in (0,1)]
        ptr=mat(B,T,128); pl=torch.zeros(B,64,dtype=D)
        budget=mat(B,T); stream=mat(B,T,V) if trace else None
        for t in range(T):
            u=t+1; x=m.embed[ids[:,t]]
            for l,(qkv,out,w1,w2) in enumerate(self.params):
                q,k,v=(z.reshape(2*B,128) for z in (rms_norm(x)@qkv).chunk(3,dim=-1))
                keys[l][:,t,:64]=lag[l]; keys[l][:,t,64:]=k[:,64:]; lag[l]=k[:,:64]
                vals[l][:,t]=v
                raw=torch.bmm(keys[l][:,:u],q.unsqueeze(-1)).reshape(B,2,u)/self.root
                a=(raw+poses[:,t,:u]).softmax(-1)
                x=x+torch.bmm(a.reshape(2*B,1,u),vals[l][:,:u]).reshape(B,256)@out
                x=x+(rms_norm(x)@w1).relu()@w2
            x=rms_norm(x)
            logits=x@m.unembed.T+self.bias[t]
            pq,pk=(x@self.packed).chunk(2,dim=-1)
            ptr[:,t,:64]=pl; ptr[:,t,64:]=pk[:,64:]; pl=pk[:,:64]
            bare=torch.bmm(ptr[:,:u],pq.unsqueeze(-1)).squeeze(-1)/self.root
            full=bare+self.a2[t,:u]
            if arm in ('gate','route'):
                # Direct factorization, independent of Ref.score's shift trick.
                s,r=(bare,full) if arm=='gate' else (full,bare)
                g=(s.logsumexp(-1)-logits.logsumexp(-1)).sigmoid()
                p=logits.softmax(-1)*(1.-g[:,None]); cp=r.softmax(-1)*g[:,None]
            else:
                s=bare if arm=='zero2' else full
                both=torch.cat([logits,s],-1).softmax(-1)
                p,cp=both[:,:V],both[:,V:]
            prob=p.scatter_add(1,ids[:,:u],cp)
            budget[:,t]=cp.sum(-1)
            if trace: stream[:,t]=prob
            lp=prob.log(); lp[:,1]=-math.inf
            ids[:,u]=((lp/TEMP).softmax(-1)/race[:,t]).argmax(-1)
        return ids,budget,stream

def anchor(m,writer,say):
    pages,budget,probs=writer.draw('stock',range(1,25),True)
    ids=pages[:,:-1]; cache={}; orig=m.forward(ids,cache).exp(); cp=cache['copy']
    assert float((cp.sum(-1)-budget).abs().max())<1e-9 and float((orig-probs).abs().max())<1e-9
    hit=torch.zeros_like(cp,dtype=torch.bool)
    hit[:,:,1:]=(ids[:,:,None]==ids[:,None,:-1]); hit=hit.tril()[:,20:]
    ok=hit.any(-1); correct=hit.gather(-1,cp[:,20:].argmax(-1,keepdim=True)).squeeze(-1)
    b=float(cp.sum(-1).mean()); a=float(correct[ok].double().mean())
    say(f'D09 anchors, seeds 1..24 t=0..79 all step budget {b:.3f}; t=20..79 match {int(correct[ok].sum())}/{int(ok.sum())} = {a:.3f}; expected 0.261 / 0.808')
    assert (f'{b:.3f}',f'{a:.3f}')==('0.261','0.808')
    # Locked tests on a small batch; compare all rows and full sequential draws.
    seeds=[1,24,START,START+99]
    for arm in ARMS:
        ref=Ref(m,arm); gen=ref.edit if arm!='stock' else m
        out,g,p=writer.draw(arm,seeds,True)
        data=ref.read(out[:,:-1]); losses=[float((data['p']-p).abs().max()),float((data['g']-g).abs().max())]
        if arm=='stock':
            cache={}; lp=m.forward(out[:,:-1],cache)
            losses += [float((lp.exp()-data['p']).abs().max())]
            for l in (0,1):
                for h in (0,1): losses.append(float((cache[f'layers.{l}.heads.{h}']-data[f'L{l}H{h}']).abs().max()))
        matches=sum(m.decode(row)==gen.generate('~',T,temperature=TEMP,seed=s) for row,s in zip(out.tolist(),seeds))
        say(f'writer {arm}: generate strings {matches}/{len(seeds)} max_abs prob/budget/cache vs reference {max(losses):.3g}')
        assert matches==len(seeds) and max(losses)<1e-9
    say('writer checks PASS')

def generate(m):
    with LOG.open('w',encoding='utf8') as logfile:
        def say(msg):
            print(msg,file=logfile,flush=True); print(msg,flush=True)
        say('simulate.py sha256 '+digest(__file__))
        say(f'generation: {N} poems/arm, {len(ARMS)} arms, seeds {START}..{START+N-1}, prompt ~, {T} new characters, temperature {TEMP}, ＊ masked, torch={torch.__version__}, CPU float64, threads={torch.get_num_threads()}')
        writer=Writer(m); anchor(m,writer,say)
        tmp=HERE/'pages.temp.gz'
        with gzip.GzipFile(filename=str(tmp),mode='wb',mtime=0) as f:
            for arm in ARMS:
                count=0; start=time.monotonic()
                for a in range(START,START+N,64):
                    seeds=range(a,min(a+64,START+N))
                    pages,budget,_=writer.draw(arm,seeds)
                    assert torch.all(pages[:,0]==0) and not torch.any(pages==1)
                    assert torch.all((budget>0)&(budget<1))
                    for s,ids,g in zip(seeds,pages.tolist(),budget.mean(-1).tolist()):
                        line=dict(arm=arm,seed=s,text=m.decode(ids),copy_share=g)
                        f.write((json.dumps(line,ensure_ascii=False)+'\n').encode('utf8')); count+=1
                    if count%512==0: print(f'{arm} {count}/{N} after {time.monotonic()-start:.1f}s',flush=True)
                say(f'{arm}: wrote {count} seed-labelled poems'); assert count==N
        tmp.replace(PAGES)
        say('pages.jsonl.gz sha256 '+digest(PAGES))
        say('generation PASS')

def retrieve(m):
    lines=LOG.read_text().splitlines()
    assert lines[0]=='simulate.py sha256 '+digest(__file__) and lines[-2]=='pages.jsonl.gz sha256 '+digest(PAGES) and lines[-1]=='generation PASS'
    pages={k:[] for k in ARMS}; budgets={k:[] for k in ARMS}
    with gzip.open(PAGES,'rt',encoding='utf8') as f:
        for line in f:
            r=json.loads(line); arm=r['arm']; ids=m.encode(r['text'])
            assert r['seed']==START+len(pages[arm]) and len(ids)==T+1 and ids[0]==0 and 1 not in ids and m.decode(ids)==r['text']
            pages[arm].append(ids); budgets[arm].append(r['copy_share'])
    assert all(len(pages[k])==N for k in ARMS)
    return {k:torch.tensor(v) for k,v in pages.items()}, {k:torch.tensor(v,dtype=D) for k,v in budgets.items()}

if __name__=='__main__':
    sha()
    with torch.inference_mode():
        model=load(threads=1); generate(model); retrieve(model)
    sha()
