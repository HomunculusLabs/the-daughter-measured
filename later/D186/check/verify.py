"""D186-v: independent SVD and last-state difference propagation.
Run in this directory with dispatcher/dpy verify.py
No imports from D186 or D118. All comparisons are against their read-only artifacts.
"""
import sys
sys.dont_write_bytecode = True
import csv, hashlib, json, math, random, re, contextlib
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
here = Path(__file__).resolve().parent
assert here == Path.cwd() and here.name == '20261227-burn-D186-v'
sys.path.insert(0, str(here.parents[1] / 'tools'))
from common import load, WDIR
import torch as t
from torch.nn.functional import linear

t.set_default_dtype(t.float64)
t.set_grad_enabled(False)
source = here.with_name('20261227-burn-D186')
prev = here.with_name('20261227-burn-D118')
wt = Path(WDIR) / 'model.safetensors'
expected = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
words = '聲音 時候 歲月 花兒 月亮 眼淚 心情 身影 童年 星光 歌曲'.split()
anchors = words[:2]
log = (source/'output.txt').read_text()
lines = log.splitlines()
err = defaultdict(float)
cols = 'live fixed Tfixed Tscale Clive Cfixed RMSodds rawLive rawFixed dRMS P_live_pp P_fixed_pp'.split()

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(name): return (source/name).read_text()
def number(x): return f'{float(x):+.4f}'
def nums(x): return ' '.join(number(i) for i in x)
def ids(q): return ','.join('L%dn%d'%divmod(i,128) for i in q)
def jsonl(path): return list(map(json.loads,path.read_text().splitlines()))
def exact(s):
    assert s in lines, s
    print('CONFIRMED',s)
def near(name,x,y=0.):
    e=float(t.as_tensor(x-y).abs().amax())
    assert e < 1e-9, (name,e)
    err[name]=max(err[name],e)

def provenance():
    print('D186-v, 2026-12-27. Verification registration',sha(here/'PREREG.md'),'code',sha(here/'verify.py'))
    print('start model',sha(wt)); assert sha(wt)==expected
    print('source read-only',source.name)
    for file in sorted(source.iterdir()):
        digest=sha(file)
        recorded=file.name not in ['brief.md','index_line.txt','output.txt','receipts.py','followups.json']
        if recorded: assert digest in log
        print(file.name,digest,'in original output' if recorded else 'audit pin')
    primary = hashlib.sha256(log.partition('\n=== D186 exploratory')[0].encode()).hexdigest()
    assert primary in log and primary in read('POSTHOC.md')
    print('pre-supplement primary',primary)
    assert sha(source/'PREREG.md')=='af4077a10337cb75d04002eac31a460264b0d363585ff1c3079286fe9ff14d59'
    order = ['PREREG.md','analyze.py','pages.jsonl','sets.json','paired.tsv','controls.tsv','POSTHOC.md','sensitivity.py','output.txt','brief.md']
    times = [(source/k).stat().st_mtime_ns for k in order]
    assert times == sorted(times)
    print('observed mtimes in order',*order)
    assert 'tags: [daughter-eim1, brief, runner-astra]' in read('brief.md')
    assert all(('## '+k) in read('brief.md') for k in ('Verified','What it means','Open questions'))
    assert len(read('index_line.txt').splitlines())==1
    follow=json.loads(read('followups.json')); assert 0<len(follow)<=2 and all(set(r)=={'title','goal'} for r in follow)
    pat = r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:/\d+)?'
    for file in ('brief.md','index_line.txt','followups.json'):
        toks=re.findall(pat,read(file))
        for v in set(toks):
            assert re.search(r'(?<![\d.])'+re.escape(v)+r'(?!\d|\.\d)',log),(file,v)
        print(file,'all numeric tokens',len(toks),'distinct',len(set(toks)),'missing 0, in order:',*toks)
    print('provenance, structure, token receipts PASS; semantic checks below')

def scale(x): return (1e-6 + t.sum(x*x,dim=-1,keepdim=True)/x.size(-1)).sqrt()
def unit(x): return x/scale(x)
def hk(l,i): return f'layers.{l}.heads.{i}'
def aff(x,n): return linear(x,W[n])
def value(h,s): return aff(aff(h,s+'.v'),s+'.o')
def neurons(u,l): return aff(unit(u),f'layers.{l}.first').clamp(min=0)
def project(a,l): return aff(a,f'layers.{l}.second')

def init():
    global m,W,embed,U,han,ref,readout,axes,rem,tn,wl,pick
    m=load(threads=1); W=m.W
    print('CPU',t.__version__,m.embed.dtype,'threads',t.get_num_threads())
    assert m.embed.dtype==t.float64 and m.embed.device.type=='cpu' and t.get_num_threads()==1
    embed=W['descriptors'].T @ W['input.meaning'].T + W['input.word'].T
    U=W['descriptors'].T @ W['output.meaning'].T + W['output.word'].T
    near('embedding',embed,m.embed); near('unembedding',U,m.unembed)
    han=[i for i,c in enumerate(m.vocab) if c not in '~＊。，？！\n ']
    assert han==[i for i,c in enumerate(m.vocab) if '\u4e00'<=c<='\u9fff']
    ref=[j for j,i in enumerate(han) if m.vocab[i] not in ''.join(words)]
    tn=[han.index(m.id[y]) for _,y in words]
    readout=U[han]; axes=readout[tn]-readout[ref].mean(0)
    head=hk(0,0)
    v0=W[head+'.o'] @ (W[head+'.v'] @ unit(embed[m.id['的']]))
    _,s,vh=t.linalg.svd(axes,full_matrices=False)
    rem=v0 - vh.T @ (vh @ v0)
    print('R via SVD, total vocab',len(U),'Han',len(han),'reference',len(ref),'rank',int(t.linalg.matrix_rank(axes)),'smallest singular',float(s[-1]),'norm',float(rem.norm()),'max absolute dot',float((axes@rem).abs().max()))
    assert (len(U),len(han),len(ref),int(t.linalg.matrix_rank(axes)))==(384,376,355,11)
    near('orthogonality',axes@rem)
    # Reproduce the source's arithmetic order ONLY for its floating-point residue claim.
    ax=m.unembed[[m.id[y] for x,y in words]]-m.unembed[[han[i] for i in ref]].mean(0)
    q=t.linalg.qr(ax.T).Q; d=value(unit(m.embed),head)[m.id['的']]; r=d-q@(q.T@d)
    near('svd vs source QR',r,rem)
    exact(f'max centered direct dot {float((ax@r).abs().max()):.3e} raw dots 音 候 {nums(m.unembed[[m.id[c] for c in "音候"]]@r)}')
    wl=t.vstack([W['layers.0.second'].T,W['layers.1.second'].T]).norm(dim=1)
    pick=t.randint(192,(4000,192),generator=t.Generator().manual_seed(18627))
    print('paired 95% percentile bounds: 4000 whole-page resamples seed 18627')

def generate():
    old=prev/'stems.jsonl'; archive=(prev/'output.txt').read_text()
    assert sha(old) in log and sha(old) in archive
    print('D118 stems.jsonl hash',sha(old))
    hist=jsonl(old); orig=[o['prefix'] for o in hist if o['set']=='test']; assert len(orig)==128
    seen={r['prefix'] for r in hist}
    pages=jsonl(source/'pages.jsonl')
    splits=[anchors[0]]*64+[anchors[1]]*64+['test']*192
    assert len(pages)==len(splits)
    stems=defaultdict(list)
    for seed,(entry,label) in enumerate(zip(pages,splits),18627000):
        text=m.generate('~',23,seed=seed,temperature=.85)
        assert text not in seen and len(text)==24 and '＊' not in text
        assert entry=={'seed':seed,'split':label,'prefix':text}
        stems[label].append(text); seen.add(text)
    print('regenerated',len(pages),'of',len(splits),'distinct 24-character pages, ~ plus 23 at 0.85, seeds 18627000 through',seed,'0 duplicates or D118 collisions')
    print('split',[(k,len(v)) for k,v in stems.items()])
    assert m.generate('~',80,temperature=.85,seed=20261227)==read('poem.txt')
    print('poem.txt exact, 80 draws, 20261227')
    return orig,stems

def logits(h,key,table):
    # Delay by shifting logits of the predecessor subspace, not by moving whole keys.
    q=aff(h,key+'.q'); k=aff(h,key+'.k'); n=h.size(1); half=h.size(2)//2
    past=q[:,:,:half]@k[:,:,:half].transpose(1,2)
    z=q[:,:,half:]@k[:,:,half:].transpose(1,2)
    z[:,:,1:] += past[:,:,:-1]
    z /= math.sqrt(h.size(2)); z+=W[f'position.{table}'][:n,:n]
    return z.masked_fill(t.ones((n,n),dtype=t.bool).triu(1),-t.inf)

def intact(seq):
    # Compute clean model independently incl. pointer. Preserve final position before/after each MLP.
    x=embed[seq]; cache={}; official=m.forward(seq,cache).exp()
    pre=[]; act=[]; after=[]; self_mass=[]
    for layer in [0,1]:
        h=unit(x)
        for head in [0,1]:
            key=hk(layer,head)
            a=t.softmax(logits(h,key,head),dim=-1)
            near('attention',a,cache[key])
            if layer==0 and head==0: amount=a[:,-1,-2].unsqueeze(1).clone()
            if layer==1: self_mass.append(a[:,-1,-1].unsqueeze(1).clone())
            x=x+value(a@h,key)
        pre.append(x[:,-1].clone())
        f=neurons(x,layer); near('clean post-ReLU',f,cache[f'layers.{layer}.mlp']); act.append(f[:,-1].clone())
        x=x+project(f,layer); after.append(x[:,-1].clone())
    h=unit(x)
    z=t.cat([linear(h,U)+W['bias'][:seq.size(1)],logits(h,'pointer',2)],-1).softmax(-1)
    combined=z[:,:,:len(U)].clone()
    for i in range(seq.size(1)):
        combined[t.arange(len(seq)),:,seq[:,i]]+=z[:,:,len(U)+i]
    near('stock incl pointer',combined,official)
    return pre,act,after,self_mass,amount,cache

class Experiment:
    """Propagate only changes relative to intact, using analytically frozen attention."""
    def __init__(self,prefixes,word,diagnostic=False):
        self.word=word; self.N=len(prefixes)
        seq=t.tensor([[m.id[c] for c in p+'的'+word[0]] for p in prefixes])
        u,a,v,mass,alpha,c= intact(seq)
        self.change = -alpha*rem
        self.final=v[1]; self.div=scale(self.final); self.bias=W['bias'][seq.size(1)-1,han]
        self.first_change=neurons(u[0]+self.change,0)-a[0]
        self.a=a; self.h0=v[0]; self.u1=u[1]; self.mass=mass
        self.clean = self.read(self.final[None])[0]
        near('fixed vs live intact',self.clean[...,0],self.clean[...,1]); near('direct clean vs cut',linear(self.change,axes))
        f0,second_change,_=self.intervene([[]]); self.base=self.read(f0)[0]
        self.delta=-t.cat((self.first_change,second_change[0]),dim=-1)
        self.size=wl*self.delta.norm(dim=0)/math.sqrt(self.N)
        self.E=self.clean-self.base
        self.all=self.run([list(range(256))])[0]
        near('CLAMP both MLPs',self.intervene([list(range(256))])[1]); near('identity',self.run([[]]))
        if diagnostic:
            # Verify reported local-vs-cache donor error in the source's specific summation order.
            x=m.embed[seq]; a0=unit(x)
            v0=[c[hk(0,i)]@value(a0,hk(0,i)) for i in [0,1]]
            b=(x+(v0[0]+v0[1]))[:,-1:]; local=neurons(b,0)[:,0,41]
            donor=c['layers.0.mlp'][:,-1,41]; near('L0n41 donor',donor,local)
            r=t.linalg.qr(axes.T).Q; de=value(unit(m.embed),hk(0,0))[m.id['的']]
            bad=neurons(b-c[hk(0,0)][:,-1:,-2:-1]*(de-r@(r.T@de)),0)[:,0,41]
            flaw=((donor-bad)-(local-bad)).abs().max()
            exact(f'{word} exact donor cache equality PASS, max difference from local replay {float(flaw):.3e}')
            self.fullcheck(seq,c)

    def intervene(self,groups):
        # Axes [intervention, page, feature]; zeroing a change restores the exact clean value.
        keep=t.ones(len(groups),256)
        for row,g in enumerate(groups): keep[row,g]=0.
        write0=project(self.first_change*keep[:,None,:128],0)
        dy=self.change+write0
        dh=unit(self.h0+dy)-unit(self.h0)
        dv=sum(value(dh*self.mass[i],hk(1,i)) for i in range(2))
        da=(neurons(self.u1+dy+dv,1)-self.a[1])*keep[:,None,128:]
        write1=project(da,1)
        return self.final+dy+dv+write1,da,(write0,dv,write1)

    def fullcheck(self,seq,c):
        # Slow full-trajectory comparator with donor from official stock and pooling before O.
        cases=[[],[41],[128,152],list(range(256)),[5,42,193,254]]
        f=self.intervene(cases)[0]
        for j,g in enumerate(cases):
            x=m.embed[seq[:6]]
            for l in range(2):
                h=unit(x)
                for i in range(2):
                    name=hk(l,i)
                    x=x+aff(c[name][:6]@aff(h,name+'.v'),name+'.o')
                if l==0: x[:,-1]+=self.change[:6]
                acts=neurons(x,l)
                for idx in g:
                    if idx//128==l:
                        fromcache=c[f'layers.{l}.mlp'][:6,-1,idx%128]
                        acts[:,-1,idx%128]=fromcache
                        assert t.equal(acts[:,-1,idx%128],fromcache)
                x=x+project(acts,l)
            near('full frozen vs differential last',f[j,:6],x[:,-1])

    def read(self,x):
        # Direct softmax, logit of conditional target p, centered changes in same reference gauge.
        den=scale(x); unscaled=linear(x,readout)
        def score(d):
            z=self.bias + unscaled/d
            probs=z.softmax(-1)[...,tn[:2]]
            odds=t.logit(probs)
            raw=z[...,tn[:2]]; ctr=raw-z[...,ref].mean(-1,keepdim=True)
            return odds,ctr,odds-ctr,raw,probs*100
        l,cl,rl,al,pl=score(den); f,cf,rf,af,pf=score(self.div)
        return t.stack((l,f,cf,cl-cf,rl,rf,l-f,al,af,den.expand_as(l),pl,pf),dim=-1)

    def run(self,groups):
        pieces=[]
        for start in range(0,len(groups),24):
            vals=self.read(self.intervene(groups[start:start+24])[0])-self.base
            near('live decomposition',vals[...,0],vals[...,2]+vals[...,3]+vals[...,4]); near('fixed decomposition',vals[...,1],vals[...,2]+vals[...,5])
            pieces.append(vals)
        return t.cat(pieces)

def ci(x): return t.quantile(x[pick].mean(1),t.tensor([.025,.975]),dim=0)
def description(x):
    lo,hi=ci(x); return f'{number(x.mean())} [{number(lo)}, {number(hi)}]'
def ranking(a): return t.argsort(a,descending=True,stable=True).tolist()
def anchor_test(orig):
    archive=(prev/'output.txt').read_text()
    for j,w in enumerate(anchors):
        b=Experiment(orig,w); e=b.E[:,j,0].mean(); a=b.all[:,j,0].mean()
        assert nums([e,e-a]) in archive
        exact(f'{w} {nums([e,e-a,a])}')
    print('D118 old 128 test pages replay PASS')

def discovery(stems):
    dis=[]; single=[]; selected={}; rank=[]
    for j,w in enumerate(anchors):
        b=Experiment(stems[w],w); dis.append(b)
        z=b.run([[i] for i in range(256)])[:,:,j]; single.append(z); av=z.mean(1)
        key='AB'[j]; r=ranking(av[:,0]); rf=ranking(av[:,1]); rank.append([r,rf])
        selected[key]=r[:8]; selected[key+'4']=r[:4]; selected[key+'16']=r[:16]; selected[key+'fixed']=rf[:8]
        for k in range(2): selected[key+'L'+str(k)]=[i for i in r[:8] if i//128==k]
        print('discovery',w,'live top 8 + next',ids(r[:9]),nums(av[r[:9],0]))
        for n,i in enumerate(r[:16],1):
            fields=nums([*av[i,[0,1,2,6,5]],b.delta[:,i].mean(),b.size[i]])
            assert f'{n} {ids([i])} {fields}' in lines
    floor=t.minimum(single[0][:,:,0].mean(1),single[1][:,:,0].mean(1))
    selected['minLive']=[i for i in ranking(floor) if floor[i]>0][:8]
    selected['overlap']=sorted(set(selected['A']) & set(selected['B']))
    selected['both']=sorted(set(selected['A']) | set(selected['B']))
    for k in 'AB': selected[k+'only']=[v for v in selected[k] if v not in selected['overlap']]
    assert selected==json.loads(read('sets.json'))
    print('sets.json',len(selected),'lists match including fixed ranks and joint criterion; overlap',ids(selected['overlap']),'exclusive sizes',len(selected['Aonly']),len(selected['Bonly']),'joint',ids(selected['minLive']))
    return dis,single,rank,selected

def test(stems,selected):
    held=[]; singles=[]; ledger={}; result=[]
    for r,w in enumerate(words):
        b=Experiment(stems['test'],w,diagnostic=r<2)
        charts={'E':b.E,'A_all':b.all,'E-A_all':b.E-b.all}
        charts.update(zip(selected,b.run(list(selected.values()))))
        for key in ['E','A_all','A','B','overlap','minLive']:
            for j,y in enumerate(anchors): ledger[w[0],y[1],key]=charts[key][:,j]
        result.append(charts)
        if r<2:
            held.append(b); singles.append(b.run([[i] for i in range(256)])[:,:,r]); print('recipient',w)
            exact('mean P among Han, stock/CUT/CLAMP, live % '+nums(x[:,r,10].mean() for x in (b.clean,b.base,b.base+b.all)))
            print('stock minus cut, all minus cut, stock minus all:',nums(charts[k][:,r,0].mean() for k in ['E','A_all','E-A_all']))
            print('columns',*cols)
            for k,z in charts.items():
                row=f'{w} {k} '+nums(z[:,r].mean(0)); assert row in lines,row
                if k in ('A','B','A_all','Aonly','Bonly','minLive','overlap'): print(row)
                if k in ['E','A_all','E-A_all','A','B','overlap','Aonly','Bonly','minLive','Afixed','Bfixed']:
                    text=f'{w} {k} '+' '.join(description(z[:,r,q]) for q in [0,1,2,6,5]); assert text in lines,text
                    if k in ('A','B','A_all'): print('paired intervals live, fixed, target, RMS, competition',text)
        row='的'+w[0]+' '+nums(charts[k][:,j,h].mean() for j in range(2) for k in 'AB' for h in (0,1)); assert row in lines
    print('mismatch tests: correct versus mean of 9, plus exact swap')
    for j,w in enumerate(anchors):
        for k in 'AB':
            mis=t.stack([z[k][:,j] for z in result[2:]]).mean(0)
            swap=result[1-j][k][:,j]; corr=result[j][k][:,j]
            exact(f'{w} {k} 9 mismatch mean live/fixed {description(mis[:,0])} {description(mis[:,1])} swapped {anchors[1-j][0]+w[1]} {description(swap[:,0])} {description(swap[:,1])}')
            exact(f'{w} {k} minus 9 mismatches live/fixed {description(corr[:,0]-mis[:,0])} {description(corr[:,1]-mis[:,1])} minus swap {description(corr[:,0]-swap[:,0])} {description(corr[:,1]-swap[:,1])}')
    return held,singles,ledger,result

def rows(name):
    with (source/name).open(newline='') as f:
        yield from csv.reader(f,delimiter='\t')

def check_data(dis,dis1,rank,held,singles,ledger,selected):
    stream=rows('paired.tsv'); assert next(stream)==['page','starter','target','edit',*cols]
    found=set(); maxdiff=0
    for page,x,y,k,*values in stream:
        key=(x,y,k,int(page)); assert 0<=int(page)<192 and key not in found; found.add(key)
        maxdiff=max(maxdiff,float((ledger[x,y,k][int(page)]-t.tensor(list(map(float,values)))).abs().max()))
    assert len(found)==len(ledger)*192 and maxdiff<5.1e-11
    print('paired.tsv complete',len(found),'rows',len(found)*len(cols),'numeric cells, max abs',maxdiff)
    stream=rows('neurons.tsv'); assert next(stream)==['dest','unit','rankLive','rankFixed','discRMSwrite','discAvgChange','heldRMSwrite','heldAvgChange',*[p+k for p in ('disc_','held_') for k in cols]]
    n=0; maxdiff=0
    for j,w in enumerate(anchors):
        for i in range(256):
            dest,label,r,rf,*values=next(stream)
            assert dest==w and label==ids([i])
            assert int(r)==rank[j][0].index(i)+1 and int(rf)==rank[j][1].index(i)+1,(w,i,r,rf,rank[j][0].index(i)+1,rank[j][1].index(i)+1)
            calc=t.tensor([dis[j].size[i],dis[j].delta[:,i].mean(),held[j].size[i],held[j].delta[:,i].mean(),*dis1[j][i].mean(0),*singles[j][i].mean(0)])
            maxdiff=max(maxdiff,float((calc-t.tensor(list(map(float,values)))).abs().max())); n+=1
    assert next(stream,None) is None and maxdiff<5.1e-11
    print('neurons.tsv complete',n,'rows, live/fixed ranks and',n*len(values),'other numeric cells, max abs',maxdiff)
    g=selected['minLive']; both=(singles[0][g,:,0].mean(1)>0)&(singles[1][g,:,0].mean(1)>0)
    same=held[0].delta[:,g].mean(0)*held[1].delta[:,g].mean(0)>0
    exact(f'minLive same mean activation sign {int(same.sum())}/{len(g)} positive single live at both {int(both.sum())}/{len(g)}')
    for j,w in enumerate(anchors):
        for i in g:
            z=singles[j][i]; row=f'minLive {w} {ids([i])} live {description(z[:,0])} fixed {description(z[:,1])}'
            assert row in lines

# Stratify per recipient from the new discovery traces. Ascending, stable within equal sizes.
def labels(b,kind):
    groups=[i//128 for i in range(256)]
    if kind=='response':
        for layer in (0,1):
            nonzero=[i for i in range(128*layer,128*(layer+1)) if b.size[i]>0]
            ranks=sorted(nonzero,key=lambda i:float(b.size[i]))
            for i in range(128*layer,128*(layer+1)):
                groups[i]=5*layer+(1+4*ranks.index(i)//len(ranks) if i in ranks else 0)
    return groups

def sample(rng,g,group,measure=None,condition='any'):
    need=Counter(group[i] for i in g)
    pools=[([i for i,k in enumerate(group) if k==code],count) for code,count in sorted(need.items())]
    if measure is not None: weight=sum(measure[i] for i in g)
    draws=[]; tries=0
    while len(draws)<255 and tries<200000:
        tries+=1
        draw=[]
        for unitset,take in pools: draw.extend(rng.sample(unitset,take))
        draw.sort()
        if condition=='size' and abs(sum(measure[i] for i in draw)-weight)>.05*weight: continue
        if condition=='force41' and 41 not in draw:continue
        assert len(set(draw))==8 and need==Counter(group[i] for i in draw)
        draws.append(draw)
    assert len(draws)==255
    return draws,tries

def controls(dis,held,selected,result):
    stream=rows('controls.tsv'); assert next(stream)==['destination','list','family','draw','units','meanLive','meanFixed','sumDiscWrite','sumHeldWrite']
    rng=random.Random(186255); bars={}; count=0; maxerr=0; extra=[]
    for j,w in enumerate(anchors):
        for k in 'AB':
            obs=result[j][k][:,j].mean(0)[:2]
            for family in ('layer','response'):
                group=labels(dis[j],family)
                samples,tries=sample(rng,selected[k],group)
                z=held[j].run(samples)[:,:,j,:2].mean(1)
                a=dis[j].size[samples].sum(1); b=held[j].size[samples].sum(1)
                exact(f'{w} {k} {family} sizeDisc/set vs null, sizeHeld/set vs null '+nums([dis[j].size[selected[k]].sum(),a.mean(),held[j].size[selected[k]].sum(),b.mean()])+f' distinct {len(set(map(tuple,samples)))}')
                for ix,draw in enumerate(samples):
                    dest,key,family_id,idx,units,*vals=next(stream)
                    assert (dest,key,family_id,int(idx),units)==(w,k,family,ix,ids(draw))
                    compare=t.tensor([*z[ix],a[ix],b[ix]])-t.tensor(list(map(float,vals)))
                    maxerr=max(maxerr,float(compare.abs().max())); count+=1
                bars[j,k,family]=t.quantile(z,.95,dim=0)
                for q,mode in enumerate(('live','fixed')):
                    v=z[:,q]; bar=bars[j,k,family][q]; beat=int((v<obs[q]).sum()); absbeat=int((v.abs()<obs[q].abs()).sum())
                    exact(f'{w} {k} {family} {mode} '+nums([obs[q],v.mean(),v.quantile(.5),bar,v.max()])+f' {beat}/255 {absbeat}/255 {bool(obs[q]>bar)}')
                if k=='BA'[j]: extra.append((w,k,family,z,obs))
    assert maxerr<5.1e-11 and next(stream,None) is None
    print('controls.tsv correct, all',count,'seeded groups, membership, stratification and',count*4,'numeric cells; max abs',maxerr)
    return bars,extra

def decision(result,bars):
    print('Predefined: replication 0.50; sensitivity 0.15 and 20%; transfer 0.10 and 25% plus positive lower and both 95th percentiles; cue gap 0.05 and positive lower; fixed centered target positive lower')
    def above(x): return bool(ci(x)[0]>0)
    passed=[]
    for j,w in enumerate(anchors):
        home='AB'[j]; other='BA'[j]; data=result[j]
        loss=data['E'][:,j,0]; rescue=data['A_all'][:,j,0]
        assert min(loss.mean(),rescue.mean())>=.5 and above(loss) and above(rescue)
        own=data[home][:,j,:2]; x=data[other][:,j,:2]
        def thresh(k): return t.maximum(bars[j,k,'layer'],bars[j,k,'response'])
        assert own[:,0].mean()>=max(.15,.2*rescue.mean(),thresh(home)[0]) and above(own[:,0])
        mismatch=t.stack([z[other][:,j,:2] for z in result[2:]]).mean(0)
        target=data[other][:,j,2]
        assert above(target)
        print('destination',w,'replicate and sensitivity PASS; own/all',number(own[:,0].mean()/rescue.mean()),'target',description(target))
        outcomes=[]
        for h,label in enumerate(('live','fixed')):
            s=x[:,h]; o=own[:,h]; gap=s-mismatch[:,h]
            gates=[s.mean()>=.1,o.mean()>0 and s.mean()>=.25*o.mean(),above(s),s.mean()>thresh(other)[h]]
            print(other,'to',w,label,'transfer',description(s),'cross-0.10',description(s-.1),'cross-25%own',description(s-.25*o),'margin to stricter null',number(s.mean()-thresh(other)[h]),'cue gap',description(gap),'pass',all(gates))
            assert gap.mean()>=.05 and above(gap); outcomes.append(all(gates))
        passed.append(outcomes)
    print('Transfer [live,fixed] in recipient order',anchors,passed)
    assert passed==[[False,False],[True,True]]
    exact('D186 primary ASYMMETRIC robust cue-sensitive sharing False')

def supplement(dis,dis1,held,selected,result):
    print('EXPLORATORY replication, not used in decisions')
    rng=t.Generator().manual_seed(18628)
    for j,w in enumerate(anchors):
        idx=t.randint(64,(2000,64),generator=rng)
        z=dis1[j][:,:,0].T
        scores=t.cat([z[ch].mean(1) for ch in idx.split(100)])
        g=t.argsort(scores,dim=-1,descending=True,stable=True)[:,:8]
        count=Counter(tuple(sorted(row)) for row in g.tolist())
        dest=anchors[1-j]; vals=held[1-j].run(list(count))[:,:,1-j,:2].mean(1)
        draws=t.repeat_interleave(vals,t.tensor(list(count.values())),dim=0)
        incl=t.tensor([41 in grp for grp,n in count.items() for i in range(n)])
        exact(f'{w} to {dest} distinct lists {len(count)} exact membership {count[tuple(sorted(selected["AB"[j]]))]}/2000 includes L0n41 {int(incl.sum())}/2000')
        for name,use in [('all',t.ones_like(incl)),('with41',incl),('without41',~incl)]:
            if not use.any(): continue
            for q,mode in enumerate(('live','fixed')):
                x=draws[use,q]
                exact(f'{w} to {dest} {name} {mode} mean {number(x.mean())} p2.5 median p97.5 '+nums(t.quantile(x,t.tensor([.025,.5,.975])))+f' clear size {int((x>=.1).sum())}/{len(x)}')
    alt=random.Random(18629)
    for j,w in enumerate(anchors):
        k='BA'[j]; src=anchors[1-j]
        for mode in ['size','force41']:
            draws,tries=sample(alt,selected[k],labels(dis[j],'response'),dis[j].size.tolist(),mode)
            exact(f'{src} to {w} {mode} accepted {len(draws)} of {tries} unique {len(set(map(tuple,draws)))} includes L0n41 {sum(41 in trial for trial in draws)}/{len(draws)}')
            vals=held[j].run(draws)[:,:,j,:2].mean(1)
            for q,title in enumerate(['live','fixed']):
                obs=result[j][k][:,j,q].mean(); x=vals[:,q]
                exact(f'{src} to {w} {mode} {title} actual {number(obs)} random mean q95 '+nums([x.mean(),x.quantile(.95)])+f' beaten {int((x<obs).sum())}/{len(x)}')
    print('5% additional total-size match uses same discovery sizes as primary.')
    for j,w in enumerate(anchors):
        b=held[j]; f,_,terms=b.intervene([[],[41]])
        immediate=b.delta[:,41,None]*W['layers.0.second'][:,41]
        near('n41 residual',terms[0][1]-terms[0][0],immediate)
        comps=[linear(part[1]-part[0],axes[j:j+1]).flatten()/b.div.flatten() for part in terms]
        direct=(b.read((f[0]+immediate)[None])[0]-b.base)[:,j]
        out=result[j]['overlap'][:,j]
        near('trace additivity',sum(comps),out[:,2]); near('direct score',comps[0],direct[:,2])
        exact(f'{w} L0n41 lower {int((b.delta[:,41]<0).sum())}/{b.N} mean change {number(b.delta[:,41].mean())} full live {description(out[:,0])} fixed {description(out[:,1])}')
        exact(f'{w} L0n41 centered target {description(out[:,2])} write {description(comps[0])} self {description(comps[1])} MLP1 {description(comps[2])}')
        exact(f'{w} L0n41 odds direct live fixed {description(direct[:,0])} {description(direct[:,1])}')

def diagnostic(extra):
    print('EXTRA verifier diagnostic only: bootstrap each empirical control distribution alone, not pages. Seed 18630, 4000 resamples of 255. Fraction of cutoffs below observed, live/fixed. Not population probabilities.')
    generator=t.Generator().manual_seed(18630)
    for w,k,family,z,obs in extra:
        idx=t.randint(255,(4000,255),generator=generator)
        cuts=t.quantile(z[idx],.95,dim=1)
        print(k,'to',w,family,'fraction',nums((cuts<obs).double().mean(0)),'central 95% for q95 by column',nums(t.quantile(cuts,t.tensor([.025,.975]),dim=0).T.flatten()))

def main():
    provenance(); init(); orig,stems=generate(); anchor_test(orig)
    d,d1,ranks,sel=discovery(stems)
    h,h1,ledger,result=test(stems,sel)
    check_data(d,d1,ranks,h,h1,ledger,sel)
    bars,extra=controls(d,h,sel,result)
    decision(result,bars); supplement(d,d1,h,sel,result); diagnostic(extra)
    print('numerical gates absolute errors, <1e-9')
    for k,e in sorted(err.items()): print(k,f'{e:.6e}')
    print('end model',sha(wt)); assert sha(wt)==expected
    print('D186-v computations complete; all assertions passed.')

if __name__=='__main__':
    with (here/'output.txt').open('w',buffering=1) as file,contextlib.redirect_stdout(file): main()
    print('D186-v all numerical checks passed; see output.txt')
