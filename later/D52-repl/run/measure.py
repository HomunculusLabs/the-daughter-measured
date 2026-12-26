"""Independent fixed-prefix estimands, uncertainty, and falsification controls for D52."""
import sys
sys.dont_write_bytecode = True
import math, itertools
import torch
from machine import F, T, TEMP, UNK, PANEL, Bank, Daughter, say, gen, stamp, pretty

NSIM = 2000

class Observer(Daughter):
    # Inspect the actual stock state at the argument to the copy projection.
    def _scores(self,x,name,index):
        if name=='pointer':
            self.final = x
        return super()._scores(x,name,index)


def observer(m, edits=None):
    w = dict(m.W)
    if edits:
        w.update(edits)
    return Observer(w, {'config':m.c,'vocab':m.vocab})


def draw_probs(lp):
    adjusted = lp / TEMP
    adjusted[...,UNK] = -torch.inf
    return torch.softmax(adjusted,-1)


def shifted(p,delta):
    # One unshared target logit on a prefix where copying this token is impossible.
    scale = torch.exp(delta)
    return p * scale / (1 + p*(scale-1))


def rank_mixed(lp, candidates):
    cut = lp.index_select(-1,candidates)
    raw = torch.stack([1 + (lp > val[:,None]).sum(1) for val in cut.T],dim=1)
    return raw, raw - (lp[:,UNK,None] > cut).long()


def qtiles(x,qs):
    return torch.quantile(x, torch.tensor(qs,dtype=F),dim=0)


def band(x, alpha=.05):
    a,b = qtiles(x,[alpha/2,1-alpha/2]).tolist()
    return a,b


def weights(n,seed):
    # Each row is one multinomial draw of n poems (or independent insertion slots).
    g = gen(seed)
    out = torch.zeros(NSIM,n,dtype=F)
    for slab in out.split(50):
        idx = torch.randint(n,slab.shape,generator=g)
        slab.scatter_add_(1,idx,torch.ones_like(slab))
    return out


def summarize_lifts(p, valid, label, w):
    """Pool opportunities, not per-poem means. Resample entire poems jointly."""
    n = w.shape[1]
    def accum(mask):
        # Reuse a mask within each statistic, avoid creating [resamples,steps].
        a = mask.view(n,T,-1).sum(1,dtype=F)
        b = (p*mask).view(n,T,-1).sum(1)
        return b.sum(0)/a.sum(0), (w @ b)/(w @ a)
    p_in,bin_ = accum(valid & label[:,None])
    p_out,bout = accum(valid & ~label[:,None])
    return p_in/p_out,bin_/bout


class Study:
    def __init__(self,m,run,ids):
        self.m,self.run,self.ids = m,run,ids
        self.start,self.n,self.base,self.readN,self.echoN = PANEL[run]
        self.total = T*self.n
        self.res = {}
        self.check = {}
        self.cat,self.luck,self.de = [m.id[t] for t in '貓幸的']
        self.ghost = torch.tensor([self.cat,self.luck])
        self.words = [i for i,s in enumerate(m.vocab) if s not in '~＊。，？！\n ']
        b = m.W['bias']
        assert torch.equal(b,b[0].expand_as(b))
        self.bias = b[0]
        census = torch.expm1(b[0]-b.min()).round().long()
        self.rare = ((census>=4)&(census<=9)).nonzero().flatten()
        self.tests = torch.cat((self.ghost,self.rare))
        self.D = m.W['descriptors']
        self.on = self.D[:96] > .3
        self.family = {r:[i for i in range(len(m.vocab)) if i!=self.cat and self.on[r,i]] for r in [88,89]}
        say('\nPHASE',run, 'bare ~ T', TEMP, 'rng base',self.base, 'first seed',self.start,'last',self.start+self.n-1)
        say('census',f'{int(census.sum()):,}', 'types',len(census),'zero',m.decode((census==0).nonzero().flatten().tolist()),
            'counts 1..3',int(((census>0)&(census<4)).sum()), 'counts 4..9',len(self.rare),m.decode(self.rare.tolist()),
            'bias 貓=幸',f'{b[0,self.cat].item():.6f}')
        assert int(census.sum())==57330 and set((census==0).nonzero().flatten().tolist()) == set(self.ghost.tolist())
        assert len(self.rare)==29 and len(self.words)==376 and b[0,self.cat]==b[0,self.luck]
        assert self.on[:,self.cat].nonzero().flatten().tolist()==[88,89]
        for r in (88,89):
            say('other carriers',r,len(self.family[r]),m.decode(self.family[r]))
        self.offs = self.D[:96].amin(1)
        self.no_tags = self.D[:,self.cat].clone()
        self.no_tags[88:90] = 0.
        self.pairs = list(itertools.combinations([i for i in range(96) if i not in (88,89)],2))
        take = torch.randperm(len(self.pairs),generator=gen(self.base+4))[:200]
        self.pairs = [self.pairs[i] for i in take.tolist()]
        self.cards = self.D[:,self.cat].expand(200,-1).clone()
        self.cards[:,:96] = self.offs
        for uv,card in zip(self.pairs,self.cards):
            card[list(uv)] += math.sqrt(2.)
        self.direction = m.W['output.meaning'] @ (self.cards-self.D[:,self.cat]).T
        self.lossvec = m.W['output.meaning'] @ (self.no_tags-self.D[:,self.cat])
        self.prev = ids[:,:-1].reshape(-1)
        self.ok = (ids[:,:-1,None]==self.tests).cummax(dim=1).values.logical_not().flatten(0,1)

    def intervention_gate(self,mini,h,p,q):
        # Output-only interventions, with input held fixed. Each comparator is a
        # fresh model with only the requested unembedding column / bias differing.
        m,c = self.m,self.cat
        skip = ~mini.eq(c).cummax(1).values.reshape(-1)
        errs = []
        for col,d in [('tag0',self.lossvec),('noown',-m.W['output.word'][:,c]),
                      ('neutral',None),('pair0',self.direction[:,0])]:
            if d is None:
                b = m.W['bias'].clone()
                b[:,c] = 0.
                alt = observer(m,{'bias':b})
                delta = -self.bias[c]
            elif col=='noown':
                out = m.W['output.word'].clone()
                out[:,c] = 0.
                alt = observer(m,{'output.word':out})
                delta = h @ d
            else:
                alt = observer(m)
                v = self.no_tags if col=='tag0' else self.cards[0]
                alt.unembed[c] = m.W['output.word'][:,c] + m.W['output.meaning'] @ v
                delta = h @ d
            lp = alt.forward(mini)
            pv = (alt.final @ alt.unembed.T + alt.W['bias'][:T]).softmax(-1)[...,c].reshape(-1)
            qv = draw_probs(lp)[...,c].reshape(-1)
            for true,est in [(pv,shifted(p,delta)),(qv,shifted(q,delta/TEMP))]:
                errs.append((true[skip]-est[skip]).abs().max().item())
        say('GATE explicit output interventions',len(errs)//2,'on',len(mini),'poems max probability error',f'{max(errs):.4e}')
        assert max(errs)<1e-9

    def trace(self):
        m,c = self.m,self.cat
        seen = observer(m)
        n = self.total
        self.hidden = torch.empty((n,128),dtype=F)
        self.pre = torch.empty(n,len(self.tests),dtype=F)
        self.lp_v = torch.empty(n,2,dtype=F)
        self.mix = torch.empty_like(self.lp_v)
        self.q = torch.empty_like(self.lp_v)
        self.ranks = torch.empty(n,2,dtype=torch.int16)
        self.allowed = torch.empty_like(self.ranks)
        self.kin = torch.empty_like(self.lp_v)
        self.ed = torch.empty(n,3,dtype=F)
        ref_sum = 0.
        bias_delta = self.bias[c] - self.bias[self.rare]
        assert (bias_delta<0).all()
        self.ctrl_best = torch.full((len(self.rare),),384,dtype=torch.long)
        self.ctrl_maxq = torch.zeros(len(self.rare),dtype=F)
        floor_counts = torch.zeros(len(self.rare),3,dtype=torch.long)
        for batch,mini in enumerate(self.ids[:,:-1].split(50)):
            area = slice(batch*50*T,batch*50*T+len(mini)*T)
            lp = seen.forward(mini).reshape(-1,384)
            h = seen.final.reshape(-1,128)
            z = h @ m.unembed.T + self.bias
            pv = z.softmax(dim=-1)
            q = draw_probs(lp)
            self.hidden[area] = h
            self.lp_v[area] = z[:,self.ghost]
            self.pre[area] = pv[:,self.tests]
            self.mix[area] = lp[:,self.ghost].exp()
            self.q[area] = q[:,self.ghost]
            self.ranks[area],self.allowed[area] = rank_mixed(lp,self.ghost)
            for i,r in enumerate([88,89]):
                self.kin[area,i] = pv[:,self.family[r]].sum(dim=1)
            self.ed[area,0] = shifted(pv[:,c], h @ self.lossvec)
            self.ed[area,1] = shifted(q[:,c], -self.bias[c]/TEMP)
            self.ed[area,2] = shifted(q[:,c], -(h @ m.W['output.word'][:,c])/TEMP)
            ref_sum += lp[:,UNK].exp().sum().item()
            if batch==0:
                self.intervention_gate(mini,h,pv[:,c],q[:,c])
            if self.run=='fresh':
                # For each eligible word the new unnormalized mass shrinks.
                # Strictly higher OLD tokens include itself: subtract that self.
                # Its new rank is therefore exactly the left insertion index.
                keep = self.ok[area,2:]
                cq = shifted(q[:,self.rare],bias_delta/TEMP).masked_fill(~keep,0.)
                cost = -lp
                cost[:,UNK] = torch.inf
                target = cost[:,self.rare] - bias_delta
                cr = torch.searchsorted(cost.sort(dim=1).values,target.contiguous(),right=False)
                cr[~keep] = 384
                if batch==0:
                    for j,jid in enumerate(self.rare.tolist()):
                        cost2 = cost[:10].clone()
                        cost2[:,jid] = target[:10,j]
                        exact = 1 + (cost2<cost2[:,jid,None]).sum(1)
                        assert (exact[keep[:10,j]]==cr[:10,j][keep[:10,j]]).all()
                self.ctrl_best = torch.minimum(self.ctrl_best,cr.amin(0))
                self.ctrl_maxq = torch.maximum(self.ctrl_maxq,cq.amax(0))
                floor_counts += torch.stack([(cr<=200).sum(0),(cr<=40).sum(0),(cq>=.001).sum(0)],1)
            if (batch+1)%40==0:
                stamp(f'{self.run}: scored {area.stop:,}/{n:,}')
        self.res['unknown'] = ref_sum/n
        self.floor_counts = floor_counts
        places = torch.arange(T).expand(self.n,T)
        offset = places-((self.ids[:,:-1]==0)*places).cummax(1).values
        torch.save({'panel':self.run,'first_seed':self.start, 'tokens_including_prompt':self.ids.short(),
                    'offset_from_last_tilde':offset.to(torch.uint8),'labels':'貓幸',
                    'logit':self.lp_v.view(self.n,T,2),'vocabulary':self.pre[:,:2].clone().view(self.n,T,2),
                    'mixed':self.mix.view(self.n,T,2),'draw':self.q.view(self.n,T,2),
                    'rank':self.ranks.view(self.n,T,2),'allowed':self.allowed.view(self.n,T,2),
                    'already_seen':(~self.ok[:,:2]).view(self.n,T,2)},self.run+'_trace.pt')
        stamp(self.run+' trace recorded')

    def tail(self):
        m,ok = self.m,self.ok[:,0]
        for j,k in enumerate(self.ghost.tolist()):
            use = self.ok[:,j]
            r,a = self.ranks[use,j],self.allowed[use,j]
            q = self.q[use,j]
            seen = self.ids[:,1:]==k
            rank_avg = r.double().mean().item()
            frac = (q.topk(math.ceil(.01*q.numel())).values.sum()/q.sum()).item()
            hi = self.q[:,j]>=.001
            say(f'{m.vocab[k]} draws {int(seen.sum())} poems {int(seen.any(1).sum())} opportunities {q.numel():,} '
                f'censored {int((~use).sum())} mean logit {float(self.lp_v[use,j].mean()):.5f} '
                f'vocabulary {float(self.pre[use,j].mean()):.3e} mixed {float(self.mix[use,j].mean()):.3e} '
                f'draw {q.mean().item():.3e} mean raw rank {rank_avg:.1f} best raw {int(r.min())}/384 '
                f'best allowed {int(a.min())}/383 max q {q.max().item():.9g}')
            say(f'{m.vocab[k]} top 1% mass {frac:.6f} first q sum {q.sum().item():.7f} '
                f'per poem {q.sum().item()/self.n:.7e} one in {self.n/q.sum().item():,.0f}')
            for name,select in [('raw<=200',self.ranks[:,j]<=200),('allowed<=200',self.allowed[:,j]<=200),
                                ('allowed<=40',self.allowed[:,j]<=40),('q>=0.001',hi),('A union',(self.allowed[:,j]<=200)|hi)]:
                mask = select & use
                nh = int(mask.view(self.n,T).any(1).sum())
                bound = f' one-sided 95% upper/poem {1-.05**(1/self.n):.9f}' if nh==0 else ''
                say(f'{m.vocab[k]} {name} steps {int(mask.sum())} poems {nh}/{self.n:,}{bound}')
            if j==0:
                self.res.update(best=int(r.min()),mean_rank=rank_avg,pre=float(self.pre[use,j].mean()),
                                post=float(self.mix[use,j].mean()),draw=float(q.mean()),share=frac,
                                one_in=self.n/float(q.sum()),q_hits=int((q>=.001).sum()),k_hits=int((a<=200).sum()))
                self.check['A'] = self.res['q_hits']==0 and self.res['k_hits']==0
            else:
                self.res['luck_best'] = int(r.min())
        say('＊ raw mixed mean',f'{self.res["unknown"]:.4f}', 'sampler blocked')
        for i in range(0,self.total,4000*T):
            area = slice(i,i+4000*T)
            use = ok[area]
            r,a = self.ranks[area,0][use],self.allowed[area,0][use]
            q = self.q[area,0][use]
            say(f'block {1+i//(4000*T)} seeds {self.start+i//T}..{self.start+i//T+3999} '
                f'at-risk {len(q):,} best raw {int(r.min())} allowed {int(a.min())} '
                f'allowed<=200 {int((a<=200).sum())} max q {float(q.max()):.9g}')
        # Full reader on the winning prefixes, not a batched-rank approximation.
        chosen = self.q[:,0].masked_fill(~ok,-1.)
        best_allowed = int(self.allowed[ok,0].min())
        for label,idx in [('best_allowed',int(chosen.masked_fill(self.allowed[:,0]!=best_allowed,-1.).argmax())),
                          ('highest_q',int(chosen.argmax()))]:
            b,t = divmod(idx,T)
            seq = self.ids[b,:t+1]
            fwd = m.forward(seq[None,:])[:,-1]
            r,a = rank_mixed(fwd,self.ghost)
            dq = float(draw_probs(fwd)[0,self.cat])
            assert r[0,0]==self.ranks[idx,0] and a[0,0]==self.allowed[idx,0]
            assert abs(dq-float(chosen[idx])) < 1e-12 and self.cat not in seq.tolist()
            say(f'GATE stock witness {label} seed {self.start+b} draw {t+1} raw {int(r[0,0])} '
                f'allowed {int(a[0,0])} q {dq:.9g} prefix {pretty(m.decode(seq.tolist()))} '
                f'next {pretty(m.vocab[int(self.ids[b,t+1])])}')
        idx = ok & (self.allowed[:,0]<=200)
        if idx.any():
            say('eligible top-200 fraction of q mass',f'{float(self.q[idx,0].sum()/self.q[ok,0].sum()):.9g}')
        self.res['neutral'] = float(self.ed[ok,1].sum()/self.q[ok,0].sum())
        self.res['noown'] = float(self.ed[ok,2].sum()/self.q[ok,0].sum())
        self.check['E'] = self.res['neutral']>100 and self.res['noown']<2
        say('fixed prefix multiplier vs stock, neutral bias',f'{self.res["neutral"]:.2f}×',
            'own output removed',f'{self.res["noown"]:.2f}×')

    def controls(self):
        say('POWER | 29 independent one-token edits on shared text, bias to 貓, first opportunities only')
        say('token bestAllowed maxQ  nAllowed<=200 nAllowed<=40 nq>=0.001')
        for j,i in enumerate(self.rare.tolist()):
            say(self.m.vocab[i], int(self.ctrl_best[j]),f'{float(self.ctrl_maxq[j]):.7g}',*self.floor_counts[j].tolist())
        for j,name in enumerate(['allowed<=200','allowed<=40','q>=0.001']):
            hits = self.floor_counts[:,j]>0
            say('positive controls',name,f'{int(hits.sum())}/29',self.m.decode(self.rare[hits].tolist()))

    def card_effects(self):
        ok = self.ok[:,0]
        masks = [self.kin[:,i]>=torch.quantile(self.kin[:,i],.9) for i in [0,1]]
        # Integrate random cards a slab at a time; use fixed slot labels.
        totals = torch.zeros(3,200,dtype=F)
        labels = torch.stack([ok,masks[0]&ok,masks[1]&ok],1).double()
        for start in range(0,self.total,8000):
            area = slice(start,start+8000)
            alt = shifted(self.pre[area,0:1],self.hidden[area] @ self.direction)
            totals += labels[area].T @ alt
        del self.hidden
        counts = labels.sum(0)
        random_lifts = (totals[1:]/counts[1:,None])/((totals[0]-totals[1:])/(counts[0]-counts[1:])[:,None])
        # Store every draw for a direct recount of empirical percentiles.
        with open(self.run+'_cards.tsv','w',encoding='utf8') as f:
            print('r1\tr2\tliving\thouse',file=f)
            for (a,b),(lv,hv) in zip(self.pairs,random_lifts.T.tolist()):
                print(a,b,lv,hv,sep='\t',file=f)
        w = weights(self.n,self.base+31)
        p = torch.stack((self.pre[:,0],self.ed[:,0],self.pre[:,1]),dim=1)
        use = self.ok[:,[0,0,1]]
        is_de = self.prev==self.de
        ratio,br = summarize_lifts(p,use,is_de,w)
        for j,name in enumerate(['貓','貓 zero 88/89','幸']):
            lo,hi = band(br[:,j])
            say(f'after 的 {name} lift {float(ratio[j]):.2f} 95% [{lo:.2f}, {hi:.2f}] '
                f'full {float(ratio[j]):.7f}')
        after = ok & is_de
        say(f'的 opportunities {int(after.sum()):,} ({float(after.sum()/ok.sum()):.5f}) '
            f'share of q {float(self.q[after,0].sum()/self.q[ok,0].sum()):.5f} '
            f'mean rank {float(self.ranks[after,0].double().mean()):.1f} elsewhere {float(self.ranks[ok & ~is_de,0].double().mean()):.1f}')
        self.res['de'],self.res['de0'] = ratio[:2].tolist()
        self.check['B'] = self.res['share']>=.10 and self.res['de']>=5 and self.res['de0']<1.5
        keep = []
        for j,(r,mask) in enumerate(zip([88,89],masks)):
            lift,sims = summarize_lifts(self.pre,self.ok,mask,w)
            ix = ~self.on[r,self.rare]
            med = float(torch.quantile(lift[2:][ix],.5))
            cat = float(lift[0])
            lower,upper = band(sims[:,0]/torch.quantile(sims[:,2:][:,ix],.5,dim=1),.025)
            l,h = band(sims[:,0])
            yes = cat>=2 and cat/med>=1.5 and lower>1
            say(f'row {r} slots {int(mask.sum()):,} lift {cat:.2f} ({cat:.5f}) 95% [{l:.3f}, {h:.3f}] '
                f'vs {int(ix.sum())} rare median {med:.2f} ratio {cat/med:.3f} 97.5% [{lower:.3f}, {upper:.3f}] '
                f'幸 {float(lift[1]):.3f} C2 {yes}')
            cut = float(summarize_lifts(self.ed[:,0:1],self.ok[:,0:1],mask,w)[0][0])
            lost = 1-math.log(cut)/math.log(cat)
            wins = int((cat>random_lifts[j]).sum())
            share = wins/200
            c3 = lost>=.5 and share>=.95
            say(f'row {r} 88/89 off lift {cut:.3f} log lift lost {lost:.3f} own beats {wins}/200 ({share:.3f}) '
                f'C3 {c3}; median alternative {float(torch.quantile(random_lifts[j],.5)):.3f}')
            self.res.update({f'lift{r}':cat, f'rare{r}':med, f'lost{r}':lost, f'beats{r}':share})
            if yes:
                keep.append((cat,r,c3))
        best = max(keep) if keep else None
        self.check['C'] = bool(best and best[2])
        say('C2/C3 selected row',best[1] if best else 'none')
        del self.pre,w
        stamp(self.run+' contextual effects complete')

    def reading(self):
        m = self.m
        choices = set(self.words)
        rg = gen(self.base+5)
        slots = []
        for i,row in enumerate(self.ids[:self.readN].tolist()):
            eligible = [j for j in range(8,69) if row[j] in choices]
            t = eligible[torch.randint(len(eligible),(),generator=rg).item()]
            slots.append((t,i))
        lex = [i for i in self.words if i not in self.ghost.tolist()]
        # Process a shared cache of the past at each slot. Last query and keys
        # see the alternative token. Last alternative also loses its input tags.
        insert = torch.tensor([self.cat]+lex+[self.cat])
        emb = m.embed[insert]
        emb[-1] = m.W['input.word'][:,self.cat] + m.W['input.meaning'] @ self.no_tags
        alt = observer(m)
        alt.embed[self.cat] = emb[-1]
        err = 0.
        dist = torch.empty(self.readN,2,len(lex),dtype=F)
        def entropy(p):
            return -torch.special.xlogy(p,p).sum(dim=-1)
        for t,i in slots:
            hist = Bank(m,1)
            for x in self.ids[i,:t]:
                hist.step(x.view(1))
            prob = hist.step(insert,branch=True,embedding=emb)
            if i in (0,1,self.readN-1):
                batch = self.ids[i,:t+1].repeat(6,1)
                batch[:,-1] = insert[[0,1,9,69,99,-1]]
                ref = torch.cat((m.forward(batch[:-1])[:,-1],alt.forward(batch[-1:])[:,-1]))
                gap = (ref - prob[[0,1,9,69,99,-1]].log()).abs().max().item()
                err = max(err,gap)
            base = prob[1:-1]
            left = entropy(base)
            for j,p0 in enumerate([prob[0],prob[-1]]):
                dist[i,j] = entropy((base+p0)*.5) - .5*(left+entropy(p0))
        say(f'GATE reading stock & tag-removed input log p largest error {err:.3e}')
        assert err < 1e-9
        w = weights(self.readN,self.base+51)
        mean = dist.mean(0)
        boot = (w @ dist.flatten(1)).view(NSIM,2,-1)/self.readN
        say('C4 independent insertion slots',f'{len(slots):,}', 'comparison tokens',len(lex))
        for label,rows,j in [('both',[88,89],0),('living',[88],0),('house',[89],0),('input0',[88,89],1)]:
            y = self.on[rows][:,lex].any(0)
            def auc(x):
                diff = x[:,~y][:,None,:]-x[:,y][:,:,None]
                n = diff.shape[1]*diff.shape[2]
                return ((diff>0).sum((1,2)) + .5*(diff==0).sum((1,2)).double())/n
            a = float(auc(mean[j:j+1])[0])
            l,u = band(torch.cat([auc(z) for z in boot[:,j].split(100)]))
            say(f'C4 {label} positives {int(y.sum())} AUC {a:.3f} 95% [{l:.3f}, {u:.3f}] full {a:.8f}')
            self.res['auc_'+label] = a
            if label=='both':
                self.check['D'] = a>=.70 and l>.50
        stamp(self.run+' reading complete')

    def echo(self):
        m = self.m
        lexical = set(self.words)
        rg = gen(self.base+7)
        gains,baseline = [],[]
        for row in self.ids[self.readN:self.readN+self.echoN].tolist():
            spots = []
            for end in range(3,T):
                if row[end] not in lexical:
                    continue
                spots.extend((start,end) for start in range(max(1,end-40),end-2) if row[start]==row[end])
            if not spots:
                continue
            s,t = spots[torch.randint(len(spots),(),generator=rg).item()]
            seq = torch.tensor(row[:t+1]).repeat(len(self.tests)+1,1)
            seq[1:,s+1] = self.tests
            p = m.forward(seq)[:,-1].exp()
            baseline.append(p[0,self.cat])
            gains.append(p[1:,self.tests].diag()-p[0,self.tests])
        change = torch.stack(gains)
        a,b = float(change[:,0].mean()), float(torch.quantile(change[:,2:].mean(0),.5))
        before = float(torch.stack(baseline).mean())
        l,u = band(weights(len(gains),self.base+71) @ change[:,0] / len(gains))
        say(f'C5 spots {len(gains)}/{self.echoN} before {before:.2e} gain 貓 {a:.4f} 95% [{l:.4f}, {u:.4f}] '
            f'幸 {float(change[:,1].mean()):.4f} rare median {b:.4f} ratio {a/b:.3f} '
            f'pass absolute>=0.05 {a>=.05} pass relative>=0.5 {a/b>=.5} C5 {a>=.05 and a/b>=.5}')
        self.res.update(gain=a,rare_gain=b,before=before)
        prompt = '~我的貓。我的'
        p = m.forward(torch.tensor([m.encode(prompt)]))[0,-1].exp()
        rank = 1+int((p>p[self.cat]).sum())
        say(f'copy control {prompt} mixed P(貓) {float(p[self.cat]):.3f} rank {rank}')
        self.res.update(prompt=float(p[self.cat]),prompt_rank=rank)
        stamp(self.run+' echo complete')

    def measure(self):
        self.trace()
        self.tail()
        if self.run=='fresh':
            self.controls()
        self.card_effects()
        self.reading()
        self.echo()
        return self.res,self.check
