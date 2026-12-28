"""A third implementation: stock prefixes, branch only at the intervention, route the current key separately.
No study code is imported or executed. The study's TSVs are checked against, never used to choose, examples or donors.
"""
import sys
sys.dont_write_bytecode=True
from replay import *
import re
from math import sqrt
import statistics
import torch.nn.functional as F

def read_tsv(name):
    with (REPL/name).open() as f:
        r=csv.reader(f,delimiter='\t'); h=next(r); return h,list(r)

def match(got,old,what,eps=1e-9):
    assert got.shape==old.shape,(what,got.shape,old.shape)
    err=float((got-old).abs().max()); assert err<eps,(what,err)
    stamp(f'{what}: {got.numel()} cells, max abs error {err:.3g}')
    return err

def norm(h):return t.sqrt(1e-6+(h*h).sum(-1,keepdim=True)/h.size(-1))

def ledger(q,dd=2,unit='%'):
    lo,hi=t.quantile(q[1:],t.tensor([.025,.975]))
    return f'{q[0]:.{dd}f}{unit} [{lo:.{dd}f}, {hi:.{dd}f}]'

def must(line,*patterns):
    for p in patterns:
        assert p in line,(p,line)

def line(i): return RAW.splitlines()[i-1]

def bootstrap(phase):
    seed=20261224 if phase=='anchor' else 17439997
    draws=t.randint(0,N,(2000,N),generator=t.Generator().manual_seed(seed))
    b=t.stack([t.bincount(row,minlength=N) for row in draws]).double()
    assert (b.sum(1)==N).all()
    stamp(f'paired whole-poem resampling, 95% intervals, {b.shape[0]} replicates RNG {seed}')
    return t.cat((t.ones(1,N),b))

class Experiment:
    def __init__(self):
        self.m=m=reader();self.v=m.vocab
        self.age,self.year,self.moon=map(m.id.get,'歲年月')
        self.u=m.W['input.word'].T
        self.proj=F.linear(m.W['descriptors'].T,m.W['input.meaning'])
        self.out=m.W['output.word'].T+F.linear(m.W['descriptors'].T,m.W['output.meaning'])
        match(self.proj+self.u,m.embed,'F.linear (transposed GEMM) vs stock input',1e-14)
        match(self.out,m.unembed,'F.linear (transposed GEMM) vs stock output',1e-14)
        assert t.equal((m.W['input.meaning']@m.W['descriptors']).T+self.u,m.embed)
        assert t.equal((m.W['output.meaning']@m.W['descriptors']).T+m.W['output.word'].T,m.unembed)
        self.bias=m.W['bias'][0]
        self.han=[i for i,c in enumerate(self.v) if c not in '~。，？！\n ＊']
        assert all('\u4e00'<=self.v[i]<='\u9fff' for i in self.han)
        self.bare=self.readout(m.embed)

    def readout(self,h,div=None):
        score=F.linear(h/(norm(h) if div is None else div),self.out)+self.bias
        return score.softmax(-1)

    def bare_controls(self):
        s=self.age; j=self.moon
        bare=reader('bare');test_ids=t.arange(len(self.v))[:,None]
        for tag,x in [('all',self.m.embed),('projection',self.proj),('learned',self.u),('bias',self.u*0)]:
            bare.embed=x
            p=self.readout(x)
            match(p,bare.forward(test_ids).exp()[:,0],f'bare {tag} vs stock ablated')
            held=100*self.readout(x[s],norm(self.m.embed[s]))[j]; normal=100*p[s,j]
            stamp(f'bare {tag} own {normal:.3f}% / {normal:.2f}% intact divisor {held:.3f}%')
            i={'all':166,'projection':167,'learned':168,'bias':169}[tag]
            must(line(i),f'own {normal:.3f}% fixed divisor {held:.3f}%')
            if tag!='bias':must(line(60),f'{normal:.2f}%');must(line(139),f'{normal:.2f}%')
        for i in (0,1,15,50,79): assert t.equal(self.bias,self.m.W['bias'][i])
        self.others=[k for k in self.han if k!=s]
        p=self.bare[self.others,j];count=int((p>=.42).sum());rank=1+int((p>self.bare[s,j]).sum())
        stamp(f'bare Han rank {rank}/{len(self.han)} other actual Han at least 42% {count}/{len(self.others)}')
        must(line(170),f'{rank}/{len(self.han)}',f'{count}/{len(self.others)}')
        assert rank==1 and not count

    def summaries(self,phase):
        k=phase=='fresh'; m=self.m; x=self.x; b=self.b; j=self.moon
        counts,moon,agg=t.load(HOME/f'check-{phase}.pt',weights_only=True,map_location='cpu')
        self.baseline=moon['intact']
        before=x.roll(1,1);before[:,0]=-1
        masks={c:x.eq(m.id[c]) for c in '歲夜年冬明'}
        masks['我是']=x.eq(m.id['是']) & before.eq(m.id['我'])
        masks['歲歲']=masks['歲'] & before.eq(self.age)
        masks['年歲']=masks['歲'] & before.eq(self.year)
        masks['other→歲']=masks['歲'] & ~(masks['歲歲']|masks['年歲'])
        masks['pool']=sum(masks[c].long() for c in CUES).bool()
        assert t.equal(t.stack([masks[c].sum(1) for c in CUES],1),counts[:,0,:,0])
        labels=['pool',*CUES,'冬','明','歲歲','年歲','other→歲']
        fields={'seed':t.arange(N)+START[phase]}
        for c in labels:
            fields['n_'+c]=masks[c].sum(1)
            for a,q in moon.items():fields[f'sum_{c}_{a}']=t.where(masks[c],q,0).sum(1)
        for i,a in enumerate(ARMS):
            for l,c in enumerate(CUES):
                for y,label in enumerate(['n','月']):fields[f'free_{a}_{c}_{label}']=counts[:,i,l,y]
        h,rows=read_tsv(phase+'-poems.tsv'); assert set(fields)==set(h)
        match(t.stack([fields[z] for z in h],1),t.tensor([list(map(float,r)) for r in rows]),phase+' all per-poem TSV incl. counts & sums')
        rates={};loss={};arms=ARMS+['a0','sample']
        for ix,c in enumerate(labels):
            cn=fields['n_'+c].double(); n=b@cn
            p=100*(b@t.stack([fields[f'sum_{c}_{a}'] for a in arms],1))/n[:,None]
            rates[c]=p; loss[c]=L=100*(p[:,0,None]-p)/p[:,0,None]
            intro=f'{c} n={int(n[0])} | poems={int(cn.count_nonzero())}'
            report=line((116 if k else 37)+ix)
            must(report,intro,'intact '+ledger(p[:,0]),'sampler '+ledger(p[:,-1]))
            terms=['intact '+ledger(p[:,0])]
            for ai in range(1,6):
                term=f'{arms[ai]} {p[0,ai]:.2f}% loss {ledger(L[:,ai],1)}'
                must(report,term);terms.append(term)
            stamp(intro+' | '+' | '.join(terms)+' | sampler '+ledger(p[:,-1]))
        L=loss['pool'];winners=[]
        for ai in range(2,5):
            d=L[:,1]-L[:,ai]; winners.append(bool(d[1:].quantile(.025)>0))
            term=f'table vs {ARMS[ai]} '+ledger(d,1,' pp');stamp(term);must(line((125 if k else 46)+ai),term)
        ord0=L[0,1:5].argsort(descending=True).tolist()
        term=' > '.join(ARMS[z+1] for z in ord0);must(line(130 if k else 51),term);stamp('fixed order by loss: '+term)
        # Free writing uses the pooled intact cue proportions for each corresponding bootstrap row.
        assert counts.sum(0)[:,:,0].min()>=20
        den,hit=[(b@counts[:,:,:,i].reshape(N,-1).double()).view(len(b),len(ARMS),-1) for i in range(2)]
        assert den.min()>0
        weight=den[:,0]/den[:,0].sum(1)[:,None]
        fr=100*t.einsum('btc,bc->bt',hit/den,weight)
        fl=100*(fr[:,0,None]-fr)/fr[:,0,None]
        for ai,a in enumerate(ARMS):
            pair=' '.join(f'{c} {int(hits)}/{int(nc)}' for c,hits,nc in zip(CUES,hit[0,ai],den[0,ai]))
            pr=100*hit[:,ai,0]/den[:,ai,0]
            term=f'{a} {pair} | weighted {ledger(fr[:,ai])} loss {ledger(fl[:,ai],1)} | 歲 alone {ledger(pr)}'
            must(line((132 if k else 53)+ai),term);stamp(term)
        diff=fr[:,1]-fr[:,0];text=ledger(diff,2,' pp');must(line(137 if k else 58),text);stamp('free table minus intact: '+text)
        P=[all(winners),ord0==[0,1,2,3],bool(L[0,1]>=50),bool(fr[0].argmin()==1 and diff[1:].quantile(.975)<0)]
        term=' '.join(f'P{i}={z}' for i,z in enumerate(P,1))+f' {sum(P)}/4';must(line(138 if k else 59),term);stamp('A '+term)
        assert P==[True,False,True,True]
        gap=100*self.bare[self.age,j]-rates['歲'][:,0];text=ledger(gap,2,' pp');stamp('B bare minus stock '+text);must(line(140 if k else 61),text)
        if k:
            assert gap[1:].quantile(.025)>=10 and loss['歲'][0,1]>=50 and all(rates['歲'][0,0]>rates[c][0,0] for c in CUES[1:])
            v0=moon['intact'][masks['歲']]; v1=moon['ptr'][masks['歲']]; bare=self.bare[self.age,j]
            stamp(f'Verifier diagnostic (not a gate): stock P(月) exceeds bare at {int((v0>bare).sum())}/{v0.numel()} sites. Interpret the result as a mean, not a universal. Stock without copy {100*v1.mean():.2f}%; bare minus no-copy {100*(bare-v1.mean()):.2f} pp.')
        n=t.bincount(x.flatten(),minlength=len(self.v)); prob=agg['intact']/n.clip(min=1)[:,None]
        elig=n>=100; idx=t.where(elig)[0]; winner=int(idx[prob[idx,j].argmax()])
        assert self.v[winner]=='冬'
        a,b0=[r[elig,j].argsort().argsort() for r in (prob,self.bare)]
        num=int(elig.sum());rho=1-6*int(((a-b0)**2).sum())/(num**3-num)
        txt=f'冬 {prob[winner,j]*100:.2f}%';stamp(f'≥100 reads leads {txt}, rank r {rho:+.3f} n={num}')
        must(line(142 if k else 63),txt);must(line(143 if k else 64),f'{rho:+.3f} eligible {num}')
        pairs=[]; vals=[]; good=t.where(n>=200)[0]
        for y in self.han:
            source=int(good[prob[good,y].argmax()]);best=prob[source,y]
            if y!=j and best>=.10:
                pairs.append(self.v[source]+self.v[y]);vals.append([n[source],best,self.bare[source,y]]+[100*(1-agg[a][source,y]/agg['intact'][source,y]) for a in ARMS[1:]])
        head,body=read_tsv(phase+'-pairs.tsv');assert pairs==[r[0] for r in body]
        match(t.tensor(vals),t.tensor([list(map(float,r[1:])) for r in body]),phase+' strong-pair TSV')
        term=f'{len(pairs)} median loss {statistics.median([float(z[3]) for z in vals]):.1f}%';stamp('S7 '+term);must(line(144 if k else 65),term)
        if not k:
            orig=(ORIG/'output.txt').read_text().splitlines()
            assert int(fields['n_pool'].sum())==10323
            for ai in range(5):
                groups=re.findall(r'(?:歲|夜|年|我是)\s+(\d+), 月\s+(\d+)',orig[35+ai]);assert counts.sum(0)[ai].tolist()==[list(map(int,g)) for g in groups]
                must(orig[16+ai],f'{rates["pool"][0,ai]:.2f}%');must(orig[44+ai],f'{fr[0,ai]:.2f}%')
                if ai:
                    must(orig[16+ai],f'loss {L[0,ai]:+.1f}%');must(orig[44+ai],f'loss {fl[0,ai]:+.1f}%')
            for l,c in enumerate(CUES):must(orig[75+l],f'{rates[c][0,0]:.2f}%')
            must(orig[75],f'{loss["歲"][0,1]:+.1f}%');must(orig[259],f'{prob[winner,j]*100:.2f}%')
            must(orig[268],f'{rho:+.3f}');must(orig[169],' '.join(pairs));must(orig[171],f'+{statistics.median([float(z[3]) for z in vals]):.1f}%')
            must(orig[66],', '.join(f'P{i} {z}' for i,z in enumerate(P,1)))
            for v in (self.m.embed,self.proj,self.u):must(orig[260],f'{100*self.readout(v[self.age])[j]:.2f}%')
            stamp('Direct D37 output comparisons PASS: 40 counts, pooled rates/losses, order result, cues, winter, S7 and bare')

    def branch(self,signals,ids,post,which,options):
        # All active queries share earlier keys/values. Give the latest slot its own
        # appended logit, masking the old one. Mix raw states before the V map.
        m=self.m; w=m.W; D=m.c['width']; half=D//2
        B=len(post); r=t.arange(B); mask=t.arange(ids.size(1))[None,:]>=post[:,None]
        assert post.min()>0
        def scores(old,new,name,p):
            q=F.linear(new,w[name+'.q']); src=F.linear(old,w[name+'.k'])
            delayed=F.pad(src[:,:-1,:half],(0,0,1,0))
            current=F.linear(new,w[name+'.k'][half:])
            earlier=(q[:,:,:half]@delayed.transpose(1,2)+q[:,:,half:]@src[:,:,half:].transpose(1,2))/sqrt(D)
            latest=(q[:,:,:half]*src[r,post-1,:half].unsqueeze(1)).sum(2)+(q[:,:,half:]*current).sum(2)
            pos=w['position.'+str(p)];past=earlier+pos[post,:ids.size(1)].unsqueeze(1)
            last=latest/sqrt(D)+pos[post,post].view(B,1)
            return t.cat((past.masked_fill(mask[:,None],-t.inf),last.unsqueeze(2)),2)
        h=options[None,:,:].expand(B,-1,-1)
        for layer in range(2):
            prev=signals[layer][which];cur=h/norm(h);key=f'layers.{layer}.'
            add=[]
            for hno in [0,1]:
                name=key+f'heads.{hno}';a=scores(prev,cur,name,hno).softmax(2)
                summary=a[:,:,:-1]@prev+a[:,:,-1:]*cur
                add.append(F.linear(F.linear(summary,w[name+'.v']),w[name+'.o']))
            h=h+sum(add)
            h=h+F.linear(F.relu(F.linear(h/norm(h),w[key+'first'])),w[key+'second'])
        z=h/norm(h);vocab=F.linear(z,self.out)+self.bias
        ptr=scores(signals[2][which],z,'pointer',2)
        # Last token in this audit is never 月, even when given 月's projection.
        assert not (ids[which,post]==self.moon).any()
        moon_copy=ptr[:,:,:-1].masked_fill(ids[which,None]!=self.moon,-t.inf)
        num=t.logaddexp(vocab[:,:,self.moon],moon_copy.logsumexp(2))
        den=t.logaddexp(vocab.logsumexp(2),ptr.logsumexp(2))
        return (num-den).exp()

    def control(self,sites,choices,values):
        # Replace only the final embedding (not even a placeholder ID) and call the stock model.
        ref=copy.copy(self.m); original=ref.embed; errs=[]
        class Inject:
            def __getitem__(self,ids):
                z=original[ids];z[:,-1]=choices;return z
        ref.embed=Inject()
        for i in (0,len(sites)//3,len(sites)-1):
            row,pos=sites[i];ids=self.x[row,:pos+1].expand(len(choices),-1)
            errs.append((ref.forward(ids).exp()[:,-1,self.moon]-values[i]).abs().max())
        mx=float(max(errs)); assert mx<1e-9
        stamp(f'Independent stock current-embedding positive controls {len(errs)*len(choices)}, max error {mx:.3g}')

    def hybrids(self,phase):
        fresh=phase=='fresh';m=self.m;x=self.x;g=t.Generator().manual_seed(20261229)
        s=self.age;y=self.year;opts={};sites={};values={}
        for name,active in (('歲',s),('年',y)):
            ix=(x==active).nonzero()
            if not fresh:ix=ix[t.randperm(len(ix),generator=g)[:2000]]
            sites[name]=ix
            opts[name]=t.stack([self.proj[i]+self.u[j] for i in [s,y] for j in [s,y]]+[self.u[active]])
        if fresh:
            ix=sites['歲'];g=t.Generator().manual_seed(17439998)
            sites['panel']=ix[t.randperm(len(ix),generator=g)[:256]]
            # Start from the full embedding of 歲 and explicitly remove the original projected part.
            donors=F.normalize(self.proj[self.others],dim=1)*self.proj[s].norm()
            delta=donors-self.proj[s];change=t.cat([t.zeros(1,donors.size(1)),-self.proj[s,None],delta])
            opts['panel']=m.embed[s]+change
        for name in sites:values[name]=t.full((len(sites[name]),len(opts[name])),t.nan)
        observed={};score=m._scores
        def tap(h,name,index):
            if name=='pointer':observed[2]=h
            elif index==0:observed[int(name.split('.')[1])]=h
            return score(h,name,index)
        m._scores=tap
        for off in range(0,N,32):
            keys={key:((ix[:,0]>=off)&(ix[:,0]<off+32)).nonzero().flatten() for key,ix in sites.items()}
            ids=x[off:off+32];observed.clear();m.forward(ids)
            for key,indices in keys.items():
                if not len(indices):continue
                rows,post=sites[key][indices].T
                values[key][indices]=self.branch(observed,ids,post,rows-off,opts[key])
        m._scores=score
        for name,ix in sites.items():
            ans=values[name];identity=3 if name=='年' else 0
            assert t.isfinite(ans).all()
            match(ans[:,identity],self.baseline[ix[:,0],ix[:,1]],name+' identity vs stock')
            self.control(ix,opts[name],ans)
            fn='donor-sites.tsv' if name=='panel' else phase+'-swap-'+name+'.tsv'
            head,rows=read_tsv(fn)
            assert (ix+t.tensor([START[phase],0])).tolist()==[list(map(int,r[:2])) for r in rows]
            match(ans,t.tensor([list(map(float,r[2:])) for r in rows]),fn+' all probability entries')
            if name=='panel':
                self.panel(ix,opts[name],ans,head[2:]);continue
            assert head[2:]==['SS','SY','YS','YY','cut_current']
            # Compute the table attribution independently, then take the complementary share.
            ns=t.bincount(ix[:,0],minlength=N).double(); vals=t.zeros(N,5).index_add_(0,ix[:,0],ans)
            p=(self.b@vals)/(self.b@ns).unsqueeze(1);ss,sy,ys,yy=t.logit(p[:,:4]).T
            tablehalf=((ss-ys)+(sy-yy))/2
            learned=100*(1-tablehalf/(ss-yy));removed=100*(1-p[:,4]/p[:,identity]);j=0 if name=='歲' else 3
            index=(149 if fresh else 70)+j
            stamp(f'{name} {len(ix)} contexts SS SY YS YY cut: '+ ' '.join(f'{100*z:.2f}%' for z in p[0])+f' loss {ledger(removed,1)}; learned {ledger(learned,1)} ({learned[0]:.0f}%)')
            for label,z in zip(('歲/歲','歲/年','年/歲','年/年','none/'+name),p[0]):must(line(index),f'{label} {100*z:.2f}%')
            must(line(index+1),'learned share '+ledger(learned,1),'current-only loss '+ledger(removed,1))
            if fresh:
                assert learned[0]>50 and (name=='年' or removed[0]>=40)
            else:
                original=(ORIG/'output.txt').read_text().splitlines()
                must(original[156+2*j],f'learned half decides {learned[0]:.0f}%')
                if not j:must(original[140],f'loss +{removed[0]:.1f}%')
        if not fresh:stamp('Anchor group crosschecks including S5/S6: 16/16 PASS')

    def panel(self,ix,emb,ans,names):
        assert names==['歲','noProjection']+[self.v[i] for i in self.others]
        poems=len(ix[:,0].unique());stamp(f'C: {len(ix)} 歲 sites, {poems} distinct poems, seed 17439998')
        must(line(157),f'{len(ix)} sites from {poems} poems')
        bare=self.readout(emb)[:,self.moon];full=ans.mean(0);lengths=(emb-self.u[self.age]).norm(dim=1)
        assert (lengths[2:]-lengths[0]).abs().max()<1e-12
        nums=t.stack([lengths,emb.norm(dim=1),bare,full],1)
        h,table=read_tsv('donors.tsv');assert [r[0] for r in table]==names
        match(nums,t.tensor([list(map(float,r[1:])) for r in table]),'rederived donor norms and means')
        for mode,z,lineno in [('bare',100*bare,159),('full',100*full,161)]:
            true,no=z[:2];others=z[2:];med=others.median();margin=true-med;n=int((true>others).sum());frac=n/len(others)
            leader=int(z[2:].argmax())+2
            term=f'{mode} identity {true:.3f}% deleted {no:.3f}% median donor {med:.3f}% advantage {margin:+.3f} pp beats {n}/{len(others)} ({frac:.2%})'
            lead=f'{names[leader]} {z[leader]:.3f}%';stamp(term+' best replacement '+lead);must(line(lineno),term);must(line(lineno+1),lead)
            assert frac>=.95 and (mode=='bare' or margin>=5)
        stamp('C: 95% donor and +5 point registered thresholds passed')
        # Same panel, same learned vector. Does assigning a different donor the label "true" also pass C?
        # This is an end-to-end decision check, NOT a sampling probability or a significance test.
        permitted=[]
        for k in range(2,len(names)):
            compare=t.arange(len(names));compare=compare[(compare!=1)&(compare!=k)]
            if (float((bare[k]>bare[compare]).double().mean())>=.95 and float((full[k]>full[compare]).double().mean())>=.95 and float(full[k]-full[compare].median())>=.05):
                permitted.append(names[k])
        stamp(f'Verifier diagnostic (not a gate): {len(permitted)}/{len(names)-2} alternative labels pass both ranks and margin when each is treated as true on the same panel: '+''.join(permitted)+'. Not a p-value.')

    def run(self):
        self.bare_controls()
        for phase in START:
            stamp(f'{phase} {START[phase]}..{START[phase]+N-1} {N} paired seeds, 5 arms, ~ + {T}, T=0.85 mask ＊, raw T=1')
            self.x=data(self.m,phase,'intact')[:,:-1]
            self.b=bootstrap(phase)
            self.summaries(phase)
            self.hybrids(phase)
        stamp('ANCHOR + A + B + C PASS, REPLICATED')

if __name__=='__main__':
    gate('start');stamp('audit.py '+sha(__file__))
    Experiment().run()
    gate('end');stamp('PASS')
