"""D77. From this directory: dispatcher/dpy analyze.py

Main program, including the formula search, generation (or checked seed cache),
matched fixed pages, swaps, free-writing summaries, paired bootstrap and gates.
Delete the local pages cache and generation log to regenerate from scratch.
"""
import sys
sys.dont_write_bytecode=True
from formulas import (HERE, torch, digest, load, sha, recover)
from simulate import D, T, N, START, TEMP, ARMS, LOG, PAGES, Ref, generate, retrieve
from order_eval import batches
from pathlib import Path
from collections import defaultdict
import time, math, json, gzip, traceback

NF, NS, BOOT, SEED = 1024,512,2000,770025
BATCH=16
HEADS=['L0H0','L1H0','L0H1','L1H1']
READ=list(ARMS)+['noBase','noSlope']+HEADS+['rev0','rev1','rev2']
TS=torch.arange(T); K=TS[:,None]-TS[None,:]
TRIALS=[(1,2),(4,5),(16,17)]
NOW=time.monotonic()

def progress(s): print(f'{time.monotonic()-NOW:.1f}s {s}',file=sys.__stderr__,flush=True)
def tv(a,b): return 0.5*(a-b).abs().sum(-1)
def kl(a,b): return (a*(a.log()-b.log())).sum(-1)
def maxerr(a,b): return float((a-b).abs().max())
def as_prob(q):
    assert q.dtype==D and q.isfinite().all() and (q>=0).all() and (q.sum(-1)-1.).abs().max()<1e-9

def data(p):
    # The comparison distribution for actual generated choices, in addition to raw KL and TV.
    lp=p.log(); lp[...,1]=-math.inf
    return (lp/TEMP).softmax(-1)

class Book:
    """One numerator, one denominator per seed for each measurement."""
    def __init__(self, label, count):
        self.items=defaultdict(list); self.label=label; self.n=count
    def add(self,key,x,mask=None):
        if x.ndim==1: x=x[:,None]
        assert x.ndim==2
        if mask is None:
            den=torch.full((len(x),),x.shape[1],dtype=D); num=x.sum(1,dtype=D)
        else:
            assert mask.shape==x.shape and mask.dtype==torch.bool
            den=mask.sum(1,dtype=D); num=x.masked_fill(~mask,0.).sum(1,dtype=D)
        self.items[key].append(torch.stack((num,den),1))
    def finish(self):
        keylist=list(self.items)
        self.x=torch.stack([torch.cat(self.items[k]) for k in keylist],1)
        assert self.x.shape==(self.n,len(keylist),2) and self.x.isfinite().all()
        self.idx={k:i for i,k in enumerate(keylist)}
        self.totals=self.x.sum(0)
        # One bootstrap draw of whole poems shared by every arm, including ratios.
        gen=torch.Generator().manual_seed(SEED)
        ids=torch.randint(self.n,(BOOT,self.n),generator=gen)
        counts=torch.zeros((BOOT,self.n),dtype=D).scatter_add_(1,ids,torch.ones_like(ids,dtype=D))
        sums=(counts @ self.x.reshape(self.n,-1)).reshape(BOOT,len(keylist),2)
        sums=torch.cat([self.totals.unsqueeze(0),sums],0)
        assert (sums[...,1]>0).all(), 'empty mask'
        self.obs=sums[...,0]/sums[...,1]
        self.items.clear()
        # Evidence with per-seed sufficient statistics, not weights or hidden states.
        outfile=HERE/f'{self.label}.tsv.gz'
        with gzip.GzipFile(filename=str(outfile),mode='wb',mtime=0) as f:
            f.write(('seed\t'+'\t'.join(k+'.num\t'+k+'.den' for k in keylist)+'\n').encode('utf8'))
            for i,row in enumerate(self.x.reshape(self.n,-1).tolist()):
                f.write((str(START+i)+'\t'+'\t'.join(map(str,row))+'\n').encode('utf8'))
        print(f'sufficient-statistics {outfile.name} {self.n} seeds {len(keylist)} estimates sha256 {digest(outfile)}')
        return self
    def __call__(self,k):return self.obs[:,self.idx[k]]
    def nobs(self,k): return int(self.totals[self.idx[k],1])
    def row(self,arm,fields):
        print(f'{arm:>12}', ' '.join(f'{float(self(arm+"."+x)[0]):.6f}' for x in fields))
    def table(self,arms,fields):
        print('         arm',*fields)
        for arm in arms:self.row(arm,fields)

def fmt(x):
    lo,hi=torch.quantile(x[1:],torch.tensor([.025,.975],dtype=D)).tolist()
    return f'{float(x[0]):+.6f} [{lo:+.6f}, {hi:+.6f}]'

def changes(book,ms,arms=ARMS[1:],base='stock'):
    print('paired change (edit minus '+base+'), intervals 95%')
    for a in arms:
        for key in ms:
            print(f'{a}.{key}: {fmt(book(a+"."+key)-book(base+"."+key))}')

def check_models(m,refs,pages,budgets):
    print('\n[GATES] independent mixtures, future, constants, generation read-back')
    ids=pages['stock'][:12,:T]; ref=refs['stock'].read(ids); ss=ref['p']
    assert maxerr(ss,m.forward(ids).exp())<1e-9
    cp_checks=[]
    for arm in ARMS:
        a=refs[arm].read(pages[arm][:16,:T]); cp_checks.append(maxerr(a['g'].mean(-1),budgets[arm][:16]))
    print('writer mean copy share read-back, first 16 per arm, max_abs',max(cp_checks)); assert max(cp_checks)<1e-9
    # Future-control: change all suffix tokens strictly after t=38. Check all arms before perturbation.
    y=ids.clone(); y[:,39:]=(y[:,39:]+5)%384
    per=[]
    for arm in READ:
        f=refs[arm].read(ids); z=refs[arm].read(y)
        per.append(maxerr(z['p'][:,:39],f['p'][:,:39]))
        for h in HEADS+['r']: assert not f[h].triu(1).any()
        if arm in ('rev0','rev1','rev2'):
            i=int(arm[-1]); k=f'position.{i}'; e=refs[arm].edit.W[k]; o=m.W[k]
            assert torch.equal(o.sort(-1).values,e.sort(-1).values)
    print('causal test all arms max_abs',max(per),'reversed histograms identical'); assert max(per)<1e-9
    for i in (0,1,2):
        alt=Ref(m,f'plus{i}').read(ids)
        print(f'position.{i} add constant 3 to legal cells: max_abs output {maxerr(ss,alt["p"]):.6g} gate {maxerr(ref["g"],alt["g"]):.6g}')
        if i<2: assert maxerr(ss,alt['p'])<1e-9
        else:
            assert maxerr(ref['r'],alt['r'])<1e-9 and maxerr(ref['g'],alt['g'])>.1
            assert maxerr((ref['g'].logit()+3).sigmoid(),alt['g'])<1e-9
    print('no-op, positive and masking controls PASS')

def free(m,pages,budgets):
    print('\n[FREE] exclude prompt from both bigrams and stanza counts; adjacent blocks width 2..6 count once per endpoint out of 80')
    book=Book('free',N)
    dot=m.id['。']; ai=m.id['愛']; ni=m.id['你']
    for arm in ARMS:
        x=pages[arm][:,1:]; left=x[:,:-1]; right=x[:,1:]; tilde=x==0
        pairs=left*384+right; srt=pairs.sort(-1).values
        distinct=(1+(srt[:,1:]!=srt[:,:-1]).sum(1)).double()/(T-1)
        loops=torch.zeros_like(x,dtype=torch.bool)
        for w in range(2,7):
            repeats=(x[:,:-w]==x[:,w:]).unfold(-1,w,1).all(-1)
            loops[:,2*w-1:] |= repeats
        # Independent literal Python check of all metrics that require windows.
        for j,row in enumerate(x[:16].tolist()):
            assert abs(float(distinct[j])-len(set(zip(row,row[1:])))/(T-1))<1e-12
            assert loops[j].tolist()==[any(t>=2*w and row[t-2*w:t-w]==row[t-w:t] for w in range(2,7)) for t in range(1,T+1)]
        for k,val in [('distinct',distinct),('tandem',loops),('copy',budgets[arm]),('tilde',tilde.sum(-1)),('aini',((left==ai)&(right==ni)).sum(-1)),('dot',(x==dot).sum(-1))]:book.add(arm+'.'+k,val)
        book.add(arm+'.close',right==0,left==dot)
    book.finish()
    names=['distinct','tandem','copy','tilde','dot','close','aini']
    book.table(ARMS,names); changes(book,names)
    for k in ['distinct','tandem','copy','tilde','close']:
        diff=book('gate.'+k)-book('route.'+k)
        inter=book('zero2.'+k)-book('gate.'+k)-book('route.'+k)+book('stock.'+k)
        print(f'{k}: gate minus route {fmt(diff)}; factorial interaction {fmt(inter)}')
    return book

def remixed(arm,base,off,refs,ids):
    # These variants cannot affect a transformer state. Use the two actual
    # forwards, not a fresh copy of both layers for each post-softmax hybrid.
    if arm=='gate': g,r=off['g'],base['r']
    elif arm=='route': g,r=base['g'],off['r']
    elif arm=='noBase':
        b=refs['stock'].orig[2][1,0]
        g,r=(base['g'].logit()-b).sigmoid(),base['r']
    elif arm=='noSlope':
        b=refs['stock'].orig[2][1,0]
        g,r=(off['g'].logit()+b).sigmoid(),off['r']
    elif arm=='rev2':
        # Reweight bare slot masses by exp(reversed position) before normalizing.
        s=off['r']*refs[arm].edit.W['position.2'][:T,:T].exp()
        z=s.sum(-1); g,r=(off['g'].logit()+z.log()).sigmoid(),s/z[...,None]
    else: raise KeyError(arm)
    p=(base['v']*(1.-g[...,None])).scatter_add(2,ids[:,None,:].expand_as(r),g[...,None]*r)
    return {**base,'p':p,'g':g,'r':r}

def fixed(m,pages,refs):
    print('\n[FIXED] first',NF,'stock poems,',T*NF,'queries; t=20..79 routing rows',NF*(T-20))
    book=Book('fixed',NF); dot=m.id['。']
    emax=0.; mixerr=0.; stepmax=0.; referr=0.
    for a in range(0,NF,BATCH):
        ids=pages['stock'][a:a+BATCH,:T]; y=pages['stock'][a:a+BATCH,1:]
        last=(TS*(ids==0)).cummax(1).values; age=TS-last
        prev=TS[None,:] < last[...,None]
        found=torch.zeros((len(ids),T,T),dtype=torch.bool)
        found[:,:,1:]=(ids[:,:,None]==ids[:,None,:-1]); found=found.tril()
        standing=ids==dot; young=standing&(last>0)&(age>=1)&(age<=5); old=standing&(age>=16)
        peak=(K==1); medium=(K>=3)&(K<=10)
        base=refs['stock'].read(ids)
        off=refs['zero2'].read(ids)
        p0=base['p']; v0=base['v']; q0=data(p0); l0=p0.log(); lv0=v0.log()
        for arm in READ:
            if arm in ('gate','route','noBase','noSlope','rev2'):
                d=remixed(arm,base,off,refs,ids)
                if a==0:
                    ref=refs[arm].read(ids)
                    referr=max(referr,*[maxerr(d[k],ref[k]) for k in d])
                    assert referr<1e-9
            else:d=base if arm=='stock' else off if arm=='zero2' else refs[arm].read(ids)
            p,v,g,r=[d[k] for k in ['p','v','g','r']]
            for z in [p,v,r]:as_prob(z)
            if arm in ('zero2','gate','route','noSlope','noBase'):
                emax=max(emax,maxerr(v,v0))
                if arm=='gate':emax=max(emax,maxerr(g,off['g']),maxerr(r,base['r']))
                if arm=='route':emax=max(emax,maxerr(g,base['g']),maxerr(r,off['r']))
                if arm=='noBase':emax=max(emax,maxerr(r,base['r']),maxerr(g,(base['g'].logit()-m.W['position.2'][1,0]).sigmoid()))
                if arm=='noSlope':emax=max(emax,maxerr(r,off['r']),maxerr(g,(off['g'].logit()+m.W['position.2'][1,0]).sigmoid()))
            mix=(v*(1.-g.unsqueeze(-1))).scatter_add(2,ids[:,None,:].expand(-1,T,-1),r*g.unsqueeze(-1))
            mixerr=max(mixerr,maxerr(mix,p))
            def put(k,z,w=None):book.add(arm+'.'+k,z,w)
            u=(p0*(l0-p.log())).sum(-1)
            put('KL',u); put('TV',tv(p0,p)); put('vocKL',(v0*(lv0-v.log())).sum(-1)); put('vocTV',tv(v0,v))
            q=data(p); put('sampleTV',tv(q0,q))
            stepmax=max(stepmax,maxerr(p[:,0],p0[:,0]) if arm not in ('zero2','gate','noBase','noSlope','rev2') else 0.)
            put('deltaNLL',(q0.gather(-1,y[...,None]).log()-q.gather(-1,y[...,None]).log()).squeeze(-1))
            put('copy',g); put('lateCopy',g[:,20:]); put('earlyCopy',g[:,:10]); put('endCopy',g[:,60:]); put('close',p[:,:,0],standing)
            put('young',p[:,:,0],young); put('old',p[:,:,0],old)
            put('youngLink',d['L0H0'].gather(2,last[...,None]).squeeze(2),young)
            put('topMatch',found.gather(2,r.argmax(-1,keepdim=True)).squeeze(2)[:,20:],found.any(-1)[:,20:])
            put('matchMass',(r*found).sum(-1)[:,20:],found.any(-1)[:,20:])
            for key in HEADS+['r']:
                att=d[key]
                for field,z in [('one',peak),('mid',medium),('lag',K),('prev',prev)]:
                    put(key+'_'+field,(att*z).sum(-1)[:,20:])
            for key in ('one','mid','lag','prev'):
                for h in ('H0','H1'):
                    kv=[arm+'.L'+str(l)+h+'_'+key for l in (0,1)]
                    book.items[arm+'.'+h+'_'+key].append((book.items[kv[0]][-1]+book.items[kv[1]][-1])/2.)
        if (a+BATCH)%256==0:progress(f'fixed {a+BATCH}/{NF}')
    print('pointer postprocessing vs independent full forward on first batch max_abs',referr)
    print(f'max_abs gate-route-vocabulary invariants={emax:.4g} reassembled raw probabilities={mixerr:.4g} length-one no-op where predicted={stepmax:.4g}')
    assert max(emax,mixerr,stepmax)<1e-9
    book.finish()
    print('KL=stock||arm nats, TV raw unless sampleTV (unknown masked, temperature 0.85); voc=without copying, deltaNLL measured on stock draws at sampling settings')
    book.table(READ,['KL','TV','vocKL','vocTV','sampleTV','deltaNLL'])
    print('copy all, early t=0..9, late t=20..79, end t=60..79. conditional route: k=1, k=3..10, lag, earlier stanzas. topMatch/matchMass among',book.nobs('stock.topMatch'),'eligible queries')
    book.table(READ,['copy','earlyCopy','lateCopy','endCopy','r_one','r_mid','r_lag','r_prev','topMatch','matchMass'])
    print('close: P(~ | standing on 。) n=',book.nobs('stock.close'),'young n=',book.nobs('stock.young'),'1..5 after internal ~; old n=',book.nobs('stock.old'),'depth >=16; youngLink = L0H0 mass to last ~ on young 。')
    book.table(READ,['close','young','old','youngLink'])
    print('Averages of both layers by head index. All attention diagnostics t=20..79. prev = before most recent ~, excluding that ~.')
    book.table(READ,[h+'_'+k for h in ('H0','H1') for k in ('one','mid','lag','prev')])
    for head in HEADS: book.table(['stock','zero0','zero1',head],[head+'_'+k for k in ('one','mid','lag','prev')])
    changes(book,['KL','TV','vocKL','deltaNLL','copy','lateCopy','r_lag','topMatch','close','young','old','youngLink'])
    changes(book,['H0_one','H0_lag','H1_mid','H1_lag'],['zero0','zero1','rev0','rev1'])
    changes(book,['lateCopy','r_lag'],['noBase','noSlope'])
    return book

def swaps(pages,refs):
    print('\n[SWAPS] raw next-character TV vs order-changed prefix in each arm; all distinct pairs; vocabulary-only as control')
    book=Book('swaps',NS); tt=torch.arange(20,71,10); count=len(tt); worst=0.
    print(f'first {NS} seeds, t={tt.tolist()}, {count*NS} candidates for each order swap')
    for a in range(0,NS,BATCH):
        ids=pages['stock'][a:a+BATCH,:71]
        for arm,(u,v),base,alt,err in batches(refs,ids,tt,TRIALS,test=(a==0)):
            eligible=ids[:,tt-u]!=ids[:,tt-v]
            worst=max(worst,err)
            for stream in ['p','v']:
                y=tv(base[stream],alt[stream])
                assert (y[~eligible]<1e-9).all()
                book.add(arm+'.'+stream+str(u),y,eligible)
        if (a+BATCH)%128==0:progress(f'swaps {a+BATCH}/{NS}')
    print('swap cache vs full reference, every condition and lag, first 2 seeds: max_abs',worst)
    book.finish()
    for u,v in TRIALS:print(f'lag {u}/{v}, distinct n={book.nobs("stock.p"+str(u))}')
    print('p = mixture; v = vocabulary only. Table entries are mean TV, not changes from stock.')
    book.table(ARMS[:4],[s+str(u) for s in ['p','v'] for u,v in TRIALS])
    print('fractional attenuation = 1 - edit/stock')
    for arm in ARMS[1:4]:
        for s in ('p','v'):
            for u,v in TRIALS: print(f'{arm} {s} {u}/{v}: {fmt(atten(book,arm,s+str(u)))}')
    return book

def atten(book,arm,metric):return 1.-book(arm+'.'+metric)/book('stock.'+metric)

def decisions(fixed,swap,free,F):
    print('\n[VERDICT] F', 'EXACT' if F else 'NOT EXACT')
    calls=defaultdict(list)
    def call(tag,k,y,val,kind='>='):
        point=float(y[0]); ok={'>=':point>=val, '>':point>val, 'abs<=':abs(point)<=val}[kind]
        print(f'{tag} {k} {fmt(y)} {kind} {val}: {"PASS" if ok else "MISS"}')
        calls[tag].append(ok)
    def lose(arm,key):return fixed('stock.'+key)-fixed(arm+'.'+key)
    call('A','H0 one-back loss',lose('zero0','H0_one'),0.20)
    call('A','swap 1/2 attenuation',atten(swap,'zero0','p1'),0.25)
    call('A','KL zero0 minus zero1',fixed('zero0.KL')-fixed('zero1.KL'),0.,'>')
    call('B','H1 k=3..10 loss',lose('zero1','H1_mid'),0.05)
    def broad(arm):return atten(swap,arm,'p4')-atten(swap,arm,'p1')
    print('  4/5 minus 1/2 attenuation zero1',fmt(broad('zero1')),'zero0',fmt(broad('zero0')))
    call('B','breadth contrast',broad('zero1')-broad('zero0'),0.,'>')
    call('B','KL zero1',fixed('zero1.KL'),0.001)
    call('C','late copy gain',-lose('zero2','lateCopy'),0.05)
    call('C','conditional lag gain',-lose('zero2','r_lag'),3.)
    call('C','top match change',-lose('zero2','topMatch'),0.10,'abs<=')
    call('C','free distinct loss',free('stock.distinct')-free('zero2.distinct'),0.02)
    call('C','route minus gate distinct',free('route.distinct')-free('gate.distinct'),0.,'>')
    ok=sum(all(vals) for vals in calls.values())
    for k,vals in calls.items():print(f'{k}: {sum(vals)}/{len(vals)} bars', 'SUPPORTED' if all(vals) else 'NOT SUPPORTED as registered')
    print(f'roles {ok}/3: '+('SUPPORTED' if ok==3 else 'PARTIALLY' if ok else 'REFUTED'))

class Printer:
    def __init__(self,out):self.out=out
    def write(self,s):self.out.write(s);self.out.flush();return sys.__stdout__.write(s)
    def flush(self): self.out.flush();sys.__stdout__.flush()

def run():
    print('D77 — position tables | 2026-12-25 | run 20261225-burn-D77 | EIM-1')
    prereg=digest('PREREG.md');print('PREREG.md sha256 start',prereg)
    for name in ['formulas.py','simulate.py','order_eval.py','analyze.py']:print(name,'sha256',digest(name))
    sha(); m=load(threads=1); assert torch.get_num_threads()==1
    print('CPU',torch.get_num_threads(),'thread',m.c)
    print('D09 anchors, D15 prior, D34 sign context; positions index H0/H1 in L0 and L1, then pointer. P0 P1 P2 = position.0 position.1 position.2')
    F=recover(m)
    if not PAGES.exists():generate(m)
    pages,budgets=retrieve(m);print(LOG.read_text().strip())
    print(f'data check: {N*len(ARMS)} poems; all seeds, lengths and vocab round trips PASS')
    print('arms stock, zero0, zero1, zero2 (legal cells zero, mask kept), gate/route change only named pointer component to zero2 value. LxHy nulls only that head\'s position term. noBase=no +0.70, noSlope=constant +0.70; rev=reverse legal offsets per row.')
    print('uncertainty: 95% paired percentile intervals over',BOOT,'whole-seed resamples; seed',SEED)
    refs={a:Ref(m,a) for a in READ}
    check_models(m,refs,pages,budgets)
    f=free(m,pages,budgets); progress('free complete')
    fix=fixed(m,pages,refs); progress('fixed complete')
    sw=swaps(pages,refs); progress('swaps complete')
    decisions(fix,sw,f,F)
    poem=m.generate('~',80,temperature=TEMP,seed=20261225)
    Path('poem.txt').write_text(poem+'\n',encoding='utf8')
    print('\nRitual: stock seed 20261225; verbatim',json.dumps(poem,ensure_ascii=False))
    sha();print('PREREG.md sha256 end',digest('PREREG.md'));assert digest('PREREG.md')==prereg
    print('D77 gates PASS; original hash unchanged; end')

if __name__=='__main__':
    with Path('output.txt').open('w',encoding='utf8') as out, torch.inference_mode():
        sys.stdout=Printer(out)
        try:run()
        except Exception:
            traceback.print_exc(file=out);raise
        finally:sys.stdout=sys.__stdout__
