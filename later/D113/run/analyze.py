"""D113. Run via the campaign dpy analyze.py, here. Artifacts written below cwd only.
Single CPU process. No downloading, training or writing model files.
"""
import sys
sys.dont_write_bytecode = True
import math, csv, json, hashlib, time, contextlib, traceback, copy
from pathlib import Path
from collections import defaultdict, Counter
import gzip, builtins
import torch
sys.path.insert(0, str(Path('../../tools').resolve()))
from common import load, WDIR, ROOT

SOURCE = Path('../20261225-burn-D37-repl/fresh-pairs.tsv')
PIN = 'a596476d55427ef6e795dcbc2d0e98066f0046b70aad5c28e957f5035ef96e91'
WPIN = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
WEIGHTS = Path(WDIR)/'model.safetensors'
N, T, SEED, TEMPERATURE, BOOT = 2048, 80, 1132727001, .85, 2000
F64 = torch.float64
# bitwise in forward order; M is the group of the middle three.
ARM = dict(H=0, I=1, F=16, IF=17, B=2, C=4, D=8, M=14, MI=15, MF=30, N=31)
MASKS = list(ARM.values())
LABELS = list(ARM)+['H_vocab','N_vocab']
H, NAT = LABELS.index('H'), LABELS.index('N')
MARGINS = (0., .10, .25)

def scalar(v):return v.item() if isinstance(v,torch.Tensor) and v.ndim==0 else v
def print(*args,**kw):return builtins.print(*map(scalar,args),**kw)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def tsv(fn, header, data):
    with open(fn,'w',encoding='utf-8',newline='') as stream:
        w=csv.writer(stream,delimiter='\t',lineterminator='\n'); w.writerow(header); w.writerows(map(scalar,row) for row in data)
def rms(x): return (x.square().mean(-1,keepdim=True)+1e-6).sqrt()
def logit(p):
    assert torch.all((p>0)&(p<1))
    return p.log()-torch.log1p(-p)
def gap(p): return logit(p[...,0])-logit(p[...,1])
def signs(g): return torch.where(g.abs()<=1.e-10,0,g.sign()).long()
def qual(g,d): return (g.abs()>=d)&(g.abs()>1.e-10)
def eligible(g,d): return qual(g,d).all(-1)
def rev(g,d): return eligible(g,d)&(signs(g[...,0])!=signs(g[...,1]))
def ci(x): return torch.quantile(x.double(),torch.tensor([.025,.975],dtype=F64),dim=0)
def interval(x):
    lo,hi=ci(x);return f'[{lo:+.4f}, {hi:+.4f}]'
def hashed_start():
    print('D113 | EIM-1 | retained P minus retained L | temperature 1, unmasked raw predictions')
    print('weights sha256 start',sha(WEIGHTS));assert sha(WEIGHTS)==WPIN
    print('PREREG sha256 start',sha('PREREG.md'));print('script sha256',sha(__file__))
    print('model code sha256',sha(Path(ROOT)/'daughter.py'),'config sha256',sha(Path(WDIR)/'config.json'))
    print('D37-repl source',SOURCE,'sha256',sha(SOURCE));assert sha(SOURCE)==PIN
    return sha('PREREG.md')

class Panel:
    def __init__(self,m):
        with SOURCE.open() as f: old=list(csv.DictReader(f,delimiter='\t'))
        focal=[row['pair'] for row in old]
        assert len(focal)==48 and ' '.join(focal) in Path('PREREG.md').read_text()
        assert len(set(p[1] for p in focal))==len(focal) and '歲月' not in focal
        self.old=old;self.focal=focal;self.n=len(focal);self.anchor=self.n
        self.orig=focal+['歲月'];self.names=self.orig.copy()
        self.cues=list(dict.fromkeys(x[0] for x in self.names))
        self.mask_self=torch.tensor([a==b for a,b in focal]); w=m.W
        census=(w['bias'][0]-w['bias'][0].min()).exp().round().long()
        assert (census-1).sum()==57330 and (w['bias']==w['bias'][0]).all()
        self.p=(w['input.meaning']@w['descriptors']).T
        self.l=w['input.word'].T
        self.parts=torch.stack([self.p,self.l],1)
        assert torch.equal(self.p+self.l,m.embed)
        features=torch.column_stack([census.double(),*[z.norm(dim=1) for z in [self.p,self.l,(w['output.meaning']@w['descriptors']).T,w['output.word'].T]]])
        han=[c for c in m.vocab if '\u4e00'<=c<='\u9fff']
        assert (features[[m.id[c] for c in han]]>0).all()
        fnames=['countplus1','P_in','L_in','P_out','L_out'];self.fnames=fnames
        tsv('features.tsv',['char','id',*fnames],([c,m.id[c],*features[m.id[c]]] for c in han))
        scale=torch.tensor([1.50,1.25,1.25,1.25,1.25],dtype=F64).log();targets=set(z[1] for z in self.orig)
        self.matches={};self.backup={};self.dist={};self.ratios={};self.ok={}
        candidates={}; best={};self.tight={}
        for r,(a,b) in enumerate(focal):
            if a!=b and (a not in best or float(old[r]['full'])>float(old[best[a]]['full'])):best[a]=r
            opts=[]
            for u in han:
                if u==a or a+u in self.orig:continue
                k=(r,u); ratio=features[m.id[u]]/features[m.id[b]];z=ratio.log()/scale
                self.ratios[k]=ratio;self.dist[k]=float(z@z);self.ok[k]=bool(abs(z).max()<=1+1e-12);opts.append(u)
            opts.sort(key=lambda u:(self.dist[r,u],m.id[u]))
            self.backup[r]=opts[:4];self.tight[r]=[u for u in opts if self.ok[r,u]][:4]
            candidates[r]=[u for u in opts if self.ok[r,u] and u not in targets]
        take=sorted(best.values(),key=lambda r:(len(candidates[r]),r));used=set()
        self.reps=sorted(take)
        for _ in range(4):
            for r in take:
                u=next((u for u in candidates[r] if u not in used),None)
                if u: self.matches.setdefault(r,[]).append(u);used.add(u)
        self.matches=dict(sorted(self.matches.items()));self.tight={r:us for r,us in self.tight.items() if us}
        records=[];self.sets={}
        for kind,pool in [('primary',self.matches),('caliper',self.tight),('nearest',self.backup)]:
            self.sets[kind]={}
            for r,q in enumerate(focal):
                a,b=q; ids=[]
                for u in pool.get(r,[]):
                    if a+u not in self.names:self.names.append(a+u)
                    ids.append(self.names.index(a+u))
                    records.append([kind,r,q,m.id[a],m.id[b],a+u,m.id[u],self.ok[r,u],self.dist[r,u],*self.ratios[r,u]])
                if ids:self.sets[kind][r]=ids
        tsv('matches.tsv',['panel','row','original','cueID','targetID','control','altID','within','distance2',*['altdivtrue_'+f for f in fnames]],records)
        tsv('frozen.tsv',['row','pair','cueID','targetID','role','self','primary_panel','old_reads','old_full'],
            ([r,q,m.id[q[0]],m.id[q[1]],'original' if r<self.n else 'anchor' if r==self.n else 'alternative',q[0]==q[1],r in self.matches,old[r]['reads'] if r<self.n else '',old[r]['full'] if r<self.n else ''] for r,q in enumerate(self.names)))
        self.files={k:sha(k) for k in ('frozen.tsv','matches.tsv','features.tsv')}
        print('FREEZE before generation:',len(focal),'originals',len(self.cues),'distinct cues, self',int(self.mask_self.sum()),'nonself',int((~self.mask_self).sum()),'anchor 歲月 separate')
        print('Originals:',' '.join(focal));print('Prior screen: strongest cue read >=200 and P >=0.10 per Han target excluding 月')
        print('Primary distinct nonself representatives',len(take),'matched',len(self.matches),'alternative slots',len(used),'set sizes (alternatives only)',dict(Counter(map(len,self.matches.values()))))
        print('Primary unmatched:', ' '.join(focal[r] for r in self.reps if r not in self.matches) or 'none')
        print('Primary matched:', ' '.join(f'{focal[r]}:{"".join(q)}' for r,q in self.matches.items()))
        print('calipers frequency factor 1.50 and four lengths 1.25; ratio >=1 means larger/smaller')
        for kind,pool in [('primary',self.matches),('caliper',self.tight),('nearest',self.backup)]:
            pairs=[(r,u) for r,us in pool.items() for u in us]
            diffs=torch.stack([self.ratios[k].log().abs() for k in pairs]);ct=sum(self.ok[k] for k in pairs)
            print('Balance',kind,len(pool),'sets,',f'{ct}/{len(pairs)} within limits,', 'median/max factors',*[f'{f} {d.quantile(.5).exp():.4f}/{d.max().exp():.4f}' for f,d in zip(fnames,diffs.T)])
        print('Frozen hashes:',self.files,flush=True)
        self.nr=len(self.names);self.a=torch.tensor([m.id[p[0]] for p in self.names]);self.b=torch.tensor([m.id[p[1]] for p in self.names]);self.iscue=torch.zeros(len(m.vocab),dtype=torch.bool);self.iscue[self.a]=True
        # Build a padded row index per cue so a site is evaluated just once for all its targets.
        counts=self.a.bincount(minlength=len(m.vocab));self.lookup=torch.full((len(m.vocab),int(counts.max())),-1,dtype=torch.long)
        for a in self.a.unique():self.lookup[a,:counts[a]]=(self.a==a).nonzero().flatten()

    def bare(self,m):
        x=self.parts[self.a];native=x/rms(x);held=x/rms(x.sum(1,keepdim=True))
        raw=((m.embed/rms(m.embed))@m.unembed.T+m.W['bias'][0]).softmax(-1)
        self.bare_intact=raw[self.a,self.b]
        probs=(torch.stack([held,native],1)@m.unembed.T+m.W['bias'][0]).softmax(-1)
        self.bare_p=probs[torch.arange(self.nr),:,:,self.b]
        anchor=[f'{100*v:.3f}%' for v in self.bare_p[self.anchor,[1,0]].flatten()]
        err=(self.bare_intact[:self.n]-torch.tensor([float(x['bare']) for x in self.old],dtype=F64)).abs().max()
        print('Gate bare 歲月 native P,L then held P,L:',*anchor,'; archive intact bare max error',f'{err:.3g}')
        assert anchor==['23.157%','31.431%','12.545%','8.728%'] and err<1e-9

class Local:
    """Cached natural histories. For any intervention, only the queried position changes.
    The incoming half of its self-key stays from the preceding (intact) site.
    """
    def __init__(self,m):
        self.m=m;w=m.W;self.width=m.c['width'];self.half=self.width//2;self.v=len(m.vocab)
        self.pos=[];self.ops=[];self.out=[];self.mlp=[];self.bias=w['bias'][0]
        for l in range(2):
            self.mlp.append(tuple(w[f'layers.{l}.{j}'].T for j in ['first','second']))
        for j in range(5):
            n='pointer' if j==4 else f'layers.{j//2}.heads.{j%2}'
            self.ops.append(torch.cat([w[n+'.'+u] for u in ('qk' if j==4 else 'qkv')],0).T.contiguous())
            if j!=4:self.out.append(w[n+'.o'].T)
            pos=w[f'position.{2 if j==4 else j%2}'][:T,:T]
            self.pos.append(pos.masked_fill(torch.ones(T,T,dtype=torch.bool).triu(1),-torch.inf))
        self.steps=[]
        prev=[0]
        for i in range(5):
            active=list(dict.fromkeys(z & ((2<<(i))-1) for z in MASKS))
            self.steps.append((torch.tensor([prev.index(z&((1<<i)-1)) for z in active]),torch.tensor([bool(z&(1<<i)) for z in active])[None,:,None,None]))
            prev=active
        assert active==MASKS
    def ff(self,z,l):
        a,b=self.mlp[l];return (z@a).relu()@b
    def sample(self,first,B):
        half=self.half;W=self.width;V=self.v
        seq=torch.zeros((B,T+1),dtype=torch.long); assert self.m.id['~']==0
        make=lambda:torch.zeros((B,T,W),dtype=F64)
        self.key=[make() for _ in self.ops];self.val=[make() for _ in self.out]
        self.denom=torch.empty((B,T,5),dtype=F64);prob=torch.empty((B,T,V),dtype=F64)
        generators=[torch.Generator().manual_seed(first+b) for b in range(B)]
        def att(z,j,t):
            q,k,*v=(z@self.ops[j]).split(W,dim=-1);key=self.key[j]
            key[:,t,half:]=k[:,half:]
            if t+1<T:key[:,t+1,:half]=k[:,:half]
            s=(q[:,None]@key[:,:t+1].transpose(1,2))[:,0]/math.sqrt(W)+self.pos[j][t,:t+1]
            if j==4:return s
            value=self.val[j];value[:,t]=v[0]
            return (s.softmax(-1)[:,None]@value[:,:t+1])[:,0]@self.out[j]
        for t in range(T):
            x=self.m.embed[seq[:,t]]
            for i in range(5):
                d=rms(x);self.denom[:,t,i]=d[:,0];z=x/d
                if i==4:break
                if i%2:x=x+self.ff(z,i//2)
                else:x=x+(att(z,i,t)+att(z,i+1,t))
            lgt=z@self.m.unembed.T+self.bias
            joint=torch.cat([lgt,att(z,4,t)],-1).softmax(-1)
            pr=joint[:,:V].scatter_add(1,seq[:,:t+1],joint[:,V:]);prob[:,t]=pr
            lp=pr.log();lp[:,1]=-torch.inf;sampler=(lp/TEMPERATURE).softmax(1)
            seq[:,t+1]=torch.cat([torch.multinomial(p,1,generator=g) for p,g in zip(sampler.unbind(),generators)])
        self.seq=seq;self.prob=prob;return seq
    def score(self,rows,cols,parts):
        # Shape (sites, unique release histories so far, P/L, width).
        W=self.width;half=self.half;B=len(cols);r=torch.arange(B)
        d=self.denom[rows,cols];tok=self.seq[rows,:T];x=parts[:,None]
        def att(z,j):
            q,k,*v=(z@self.ops[j]).split(W,dim=-1)
            kg=self.key[j].index_select(0,rows)
            # Compute earlier scores in one multiplication for all local interventions.
            # Replace current key's second half, leaving delayed first half intact.
            s=q@kg.transpose(1,2)
            s[r,:,cols]=(q[:,:,:half]*kg[r,cols,None,:half]).sum(-1)+(q[:,:,half:]*k[:,:,half:]).sum(-1)
            s=s/math.sqrt(W)+self.pos[j][cols,None,:]
            if j==4:return s
            a=s.softmax(-1);vg=self.val[j].index_select(0,rows);vg[r,cols]=0
            y=a@vg+a[r,:,cols,None]*v[0]
            return y@self.out[j]
        for i,(idx,release) in enumerate(self.steps):
            x=x.index_select(1,idx)
            z=x/torch.where(release,rms(x),d[:,i,None,None,None]);z=z.flatten(1,2)
            if i==4:break
            inc=self.ff(z,i//2) if i%2 else att(z,i)+att(z,i+1)
            x=x+inc.reshape_as(x)
        vl=z@self.m.unembed.T+self.bias;ptr=att(z,4)
        joint=torch.cat([vl,ptr],-1).softmax(-1)
        prob=joint[:,:,:self.v].scatter_add(2,tok[:,None].expand_as(ptr),joint[:,:,self.v:])
        vocab=vl.reshape(B,len(ARM),2,self.v)[:,[H,NAT]].softmax(-1)
        return torch.cat([prob.reshape(B,len(ARM),2,self.v),vocab],dim=1)

def direct(m,ids,last=None,held=None,mask=31):
    """Gate only: recompute every position from scratch, stock ops, no sharing."""
    w=m.W;V=m.c['vocab'];t=ids.shape[1];x=m.embed[ids];den=[]
    if last is not None:x[:,-1]=last
    def normalize(x):
        i=len(den);den.append(rms(x))
        return x/(den[i] if (mask>>i)&1 else held[i])
    for l in range(2):
        z=normalize(x);inc=0
        for j in range(2):
            name=f'layers.{l}.heads.{j}'
            inc=inc+m._scores(z,name,j).softmax(-1)@(z@w[name+'.v'].T)@w[name+'.o'].T
        x=x+inc
        x=x+(normalize(x)@w[f'layers.{l}.first'].T).relu()@w[f'layers.{l}.second'].T
    z=normalize(x);vl=z@m.unembed.T+w['bias'][:t];cp=m._scores(z,'pointer',2)
    joint=torch.cat([vl,cp],-1).softmax(-1)
    pr=joint[:,:,:V]+torch.zeros_like(vl).scatter_add_(2,ids[:,None].expand(-1,t,-1),joint[:,:,V:])
    return pr[:,-1],vl[:,-1].softmax(-1),den

class LastEmbedding:
    def __init__(self,m,last):self.table=m.embed;self.last=last
    def __getitem__(self,ids):
        x=self.table[ids];x[:,-1]=self.last;return x

def local_gates(m,engine,panel):
    ss=engine.seq;indices=(0,1,2);matched=0
    for j in indices:
        matched+=int(m.generate('~',T,temperature=TEMPERATURE,seed=SEED+j)==m.decode(ss[j].tolist()))
    print('Gate stock generate',f'{matched}/{len(indices)}');assert matched==len(indices)
    # Test first, last and interior positions, including repeats on the same page.
    cols=torch.tensor([0,1,7,19,36,59,75,79]);rows=torch.arange(8)
    parts=panel.parts[ss[rows,cols]];pr=engine.score(rows,cols,parts)
    errors=defaultdict(float)
    def diff(name,x,y):errors[name]=max(errors[name],float((x-y).abs().max()))
    for j,t in enumerate(cols.tolist()):
        ids=ss[j:j+1,:t+1];intact,_,div=direct(m,ids)
        diff('intact',intact,engine.prob[j,t]);diff('divisors',torch.cat(div,-1)[0],engine.denom[j,:t+1])
        for h in range(2):
            ch=parts[j,h];patched=copy.copy(m);patched.embed=LastEmbedding(m,ch)
            diff('native_stock_last',patched.forward(ids)[0,-1].exp(),pr[j,NAT,h])
            for k,mask in enumerate(MASKS):
                full,voc,_=direct(m,ids,ch,div,mask);diff('release',full,pr[j,k,h])
                if k in (H,NAT):diff('vocab',voc,pr[j,len(ARM)+int(k==NAT),h])
    print('Gate',len(cols),'prefixes x 2 cuts x',len(MASKS),'masks vs slow replay; max absolute errors',*[f'{k}={v:.3g}' for k,v in errors.items()],flush=True)
    assert max(errors.values())<1e-9

def measure(m,p):
    print('Holdout seeds',f'{SEED}..{SEED+N-1}',N,'poems, ~, 80 draws, ＊ masked, temperature 0.85. Scored positions 0..79')
    engine=Local(m);nr=p.nr;batch=64
    counts=torch.zeros((N,nr),dtype=torch.long);endpoints=torch.zeros((N,nr,2,2),dtype=F64);stock=torch.zeros(nr,dtype=F64)
    sums=torch.zeros((nr,len(LABELS),2),dtype=F64);site_sum=torch.zeros((nr,2),dtype=F64);site_rev=torch.zeros((nr,len(MARGINS)),dtype=F64)
    sumd=torch.zeros((nr,5),dtype=F64);maxerr=0;tot_sites=0;pagefile=Path('holdout.jsonl');t0=time.monotonic()
    with pagefile.open('w',encoding='utf-8') as fh:
        for b in range(0,N,batch):
            ss=engine.sample(SEED+b,min(N-b,batch));land=ss[:,:T]
            if b==0:local_gates(m,engine,p)
            ref=m.forward(land).exp();maxerr=max(maxerr,float((ref-engine.prob).abs().max()));assert maxerr<1e-9
            for k,row in enumerate(ss.tolist()):
                fh.write(json.dumps(dict(seed=SEED+b+k,text=m.decode(row)),ensure_ascii=False)+'\n')
            rows,cols=p.iscue[land].nonzero(as_tuple=True);tot_sites+=len(rows)
            for R,C in zip(rows.split(128),cols.split(128)):
                cues=land[R,C];out=engine.score(R,C,p.parts[cues]);assert (out.sum(-1)-1).abs().max()<1e-10
                tab=p.lookup[cues];i,j=(tab>=0).nonzero(as_tuple=True);rr=tab[i,j];yy=p.b[rr];page=R[i];tt=C[i]
                prob=out[i,:,:,yy];ab=prob[:,[H,NAT]];g=gap(ab);ij=(b+page,rr)
                counts.index_put_(ij,torch.ones_like(rr),accumulate=True);endpoints.index_put_(ij,ab,accumulate=True);sums.index_add_(0,rr,prob)
                stock.index_add_(0,rr,ref[page,tt,yy]);sumd.index_add_(0,rr,engine.denom[page,tt])
                site_sum.index_add_(0,rr,g)
                site_rev.index_add_(0,rr,torch.stack([rev(g,d) for d in MARGINS],dim=1).double())
            if b==0 or (b+batch)%512==0:print('Progress',b+batch,'poems,',tot_sites,'distinct cue sites, elapsed',f'{time.monotonic()-t0:.1f}s',flush=True)
    print('Gate stock forward across',N*T,'prediction sites max abs probability error',f'{maxerr:.3g}')
    print('Poem file',pagefile,'sha256',sha(pagefile));assert all(sha(f)==v for f,v in p.files.items())
    p.counts=counts;p.nread=counts.sum(0);p.pages=(counts>0).sum(0);assert p.nread.min()>0
    p.probs=sums/p.nread[:,None,None];p.intact=stock/p.nread;p.divs=sumd/p.nread[:,None]
    p.site_gap=site_sum/p.nread[:,None];p.site_rev=site_rev/p.nread[:,None]
    p.full=gap(p.probs);p.hn=p.full[:,[H,NAT]];p.vocab=p.full[:,[-2,-1]];p.bg=gap(p.bare_p)
    assert (p.probs[:,[H,NAT]]-endpoints.sum(0)/p.nread[:,None,None]).abs().max()<1e-10
    nr0=p.n;print('Originals',nr0,'exposures range',f'{p.nread[:nr0].min()}..{p.nread[:nr0].max()}', 'distinct poems per cue',f'{p.pages[:nr0].min()}..{p.pages[:nr0].max()}','distinct cue sites',tot_sites,'rows incl shared cue reuse',p.nread[:nr0].sum())
    with gzip.open('poem_sums.tsv.gz','wt',encoding='utf-8',compresslevel=4) as fh:
        w=csv.writer(fh,delimiter='\t',lineterminator='\n');w.writerow(['seed','row','n','H_P','H_L','N_P','N_L'])
        idx=counts.nonzero(as_tuple=True)
        w.writerows([SEED+a,b,c,*z] for a,b,c,z in zip(idx[0].tolist(),idx[1].tolist(),counts[idx].tolist(),endpoints[idx].flatten(1).tolist()))
    # Same whole-poem resampling weights for every row and every cut.
    rng=torch.Generator().manual_seed(113113);r=nr0+1
    boot=torch.zeros(BOOT,N,dtype=F64).scatter_add_(1,torch.randint(N,(BOOT,N),generator=rng),torch.ones(BOOT,N,dtype=F64))
    expo=boot@counts[:,:r].double();assert expo.min()>0
    probs=(boot@endpoints[:,:r].reshape(N,-1)).reshape(BOOT,r,2,2)/expo[:,:,None,None]
    p.bdiff=gap(probs);p.lo,p.hi=ci(p.bdiff)
    p.conf=((p.lo>0)|(p.hi<0)).all(-1)&(signs(p.lo)==signs(p.hn[:r])).all(-1)
    print('Bootstrap whole poems:',BOOT,'paired resamples, 95% marginal percentile intervals, 113113')

def write_tables(p):
    fields=['row','pair','sites','poems','rms_P','rms_L','rms_sum','hold_I','hold_B','hold_C','hold_D','hold_F','bare_intact','full_intact']
    for a in ['bareH','bareN']+LABELS:fields.extend([a+s for s in ['_P','_L','_gap']])
    fields+=['site_Hgap','site_Ngap','site_flip0','site_flip10','site_flip25']
    for a in ['bare','full']:
        for d in MARGINS:fields.extend([f'{a}_{d:.2f}_eligible',f'{a}_{d:.2f}_flip'])
    fields+=['H_lo','H_hi','N_lo','N_hi','both_conf','resample_flip0','resample_flip10','resample_flip25']
    def records():
        for i,q in enumerate(p.names):
            x=p.parts[p.a[i]]
            row=[i,q,p.nread[i],p.pages[i],*rms(x).flatten().tolist(),float(rms(x.sum(0))),*p.divs[i],p.bare_intact[i],p.intact[i]]
            for vals in [*p.bare_p[i],*p.probs[i]]:row.extend([*vals,gap(vals)])
            row.extend([*p.site_gap[i],*p.site_rev[i]])
            for g in [p.bg[i],p.hn[i]]:
                for d in MARGINS:row.extend([int(eligible(g,d)),int(rev(g,d))])
            if i<=p.n:row.extend([p.lo[i,0],p.hi[i,0],p.lo[i,1],p.hi[i,1],int(p.conf[i]),*[rev(p.bdiff[:,i],d).double().mean() for d in MARGINS]])
            else:row.extend(['']*8)
            assert len(row)==len(fields);yield row
    tsv('trace.tsv',fields,records());print('Detailed trace records',p.nr,'trace.tsv',sha('trace.tsv'))
    print('Order H fixed | I pre-attention0 | B pre-MLP0 | C pre-attention1 | D pre-MLP1 | M=B+C+D | F final | N recompute all')
    print('Per row: raw probabilities, signs from unrounded P-L gaps. Plus favors projection. H,N. Marginal CIs full.')
    for i,q in enumerate(p.orig):
        print('ROW',q,'sites',p.nread[i],'poems',p.pages[i], 'bare intact',f'{p.bare_intact[i]:.3%}', 'full intact',f'{p.intact[i]:.3%}')
        for kind,val,g in [('bare',p.bare_p[i],p.bg[i]),('full',p.probs[i,[H,NAT]],p.hn[i])]:
            print(' ',kind,q,*[f'{a} P={x[0]:.3%} L={x[1]:.3%} gap={z:+.4f}'+(' '+interval(p.bdiff[:,i,k]) if kind=='full' else '') for k,(a,x,z) in enumerate(zip(['H','N'],val,g))], 'flip',*[int(rev(g,d)) for d in MARGINS])
        print('  trace',q,*[f'{k}={g:+.4f}' for k,g in zip(LABELS,p.full[i])], 'site flip raw/clear',*[f'{v:.2%}' for v in p.site_rev[i,:2]], 'resample flip clear',f'{rev(p.bdiff[:,i],.1).double().mean():.2%}')

def right_tail(prob,nwin):
    """Exact finite reference: assign the focal label uniformly in each intact set."""
    prob=torch.atleast_2d(prob);size,n=prob.shape
    x=torch.zeros((size,n+1),dtype=F64);x[:,0]=1
    for j in range(n):
        z=prob[:,j,None];x[:,1:j+2]=x[:,1:j+2]*(1-z)+x[:,:j+1]*z;x[:,0]*=1-z[:,0]
    assert abs(x.sum(1)-1).max()<1e-10
    return (x*(torch.arange(n+1)[None]>=torch.atleast_1d(nwin)[:,None])).sum(1).clip(0,1)

def sensitivity(ks,ncontrol,kind,rng):
    base=(1+int(ncontrol))/(int(ks.sum())+2);draws=4000
    print('SIMULATED only:',kind,'independent Bernoulli sets',draws,'per panel; control baseline',f'{base:.4f}')
    for plus in (0.,.20,.35):
        f=(torch.rand((draws,len(ks)),dtype=F64,generator=rng)<min(1,base+plus)).double()
        y=((torch.rand((draws,len(ks),4),dtype=F64,generator=rng)<base)&(torch.arange(4)<ks[:,None])).double().sum(-1)
        pp=right_tail((f+y)/(ks+1),f.sum(1));passed=(pp<=.025)&(f.mean(1)>(y/ks).mean(1))&(len(ks)>=20)
        print('  SIMULATED',kind,'absolute excess',f'{plus:+.2f}','rejections',f'{passed.sum()}/{draws}',f'{passed.double().mean():.2%}')

def controls(p):
    rng=torch.Generator().manual_seed(113114);flags={};results=[]
    print('MATCHED REFERENCE: primary requires >=20 sets, one-sided p <=0.025, clear flips over all. Matched labels are not randomized data. Primary includes no self cases.')
    for kind,g in [('bare',p.bg),('full',p.hn)]:
        for d in MARGINS:
            event=rev(g,d);ok=eligible(g,d)
            for name,sets in p.sets.items():
                for cond in (False,True):
                    if cond and d==0:continue
                    ss={i:[j for j in js if not cond or ok[j]] for i,js in sets.items() if not cond or ok[i]}
                    ss={i:js for i,js in ss.items() if js};n=len(ss)
                    if not n:print('No matches',kind,d,name,cond);continue
                    f=event[list(ss)];y=torch.stack([event[js].sum() for js in ss.values()]);ks=torch.tensor([len(js) for js in ss.values()])
                    rate=(y.double()/ks).mean();diff=f.double().mean()-rate;prob=right_tail((f.double()+y)/(ks+1),f.sum())[0]
                    pref='eligible' if cond else 'all'
                    print('REF',kind,f'margin={d:.2f}',name,pref,'original',f'{f.sum()}/{n}',f'{f.double().mean():.2%}', 'control paired',f'{rate:.2%}', 'pooled',f'{y.sum()}/{ks.sum()}',f'diff={100*diff:+.2f}pp',f'p={prob:.6f}' if name=='primary' else 'descriptive')
                    results.append([kind,d,name,pref,n,int(f.sum()),f.double().mean(),rate,y.sum(),ks.sum(),diff,prob if name=='primary' else ''])
                    if name=='primary' and d==.1 and not cond:
                        flags[kind]=bool(n>=20 and prob<=.025 and diff>0)
                        print('  Original successes in primary:', ' '.join(p.names[i] for i in ss if event[i]) or 'none')
                        print('  Control successes in primary:', ' '.join(p.names[j] for js in ss.values() for j in js if event[j]) or 'none')
                        intact=p.bare_intact if kind=='bare' else p.intact
                        print('  Mean conditional probability original vs paired alternatives',kind,*[f'{v:.4%}' for v in (intact[list(ss)].mean(),torch.stack([intact[js].mean() for js in ss.values()]).mean())])
                        sensitivity(ks,y.sum(),kind,rng)
    tsv('reference.tsv',['readout','margin','panel','base','sets','orig_n','orig_rate','paired_control_rate','alt_n','alt_total','delta','ref_p'],results)
    print('Excess over matched panel at registered cutoff:',flags)

def report(p):
    n=p.n;names=p.focal
    def show(mask):return ' '.join(q for q,take in zip(names,mask.tolist()) if take) or 'none'
    for k,g in [('bare',p.bg),('full',p.hn),('vocab_no_copy',p.vocab),('mean_site_log_odds',p.site_gap)]:
        g=g[:n];s=signs(g)
        print('WINNERS',k, 'P retained H / N',*[f'{c}/{n}' for c in (s==1).sum(0)], 'L retained H / N',*[f'{c}/{n}' for c in (s==-1).sum(0)])
        for d in MARGINS:
            r=rev(g,d);a=eligible(g,d)
            print('FLIP',k,f'margin={d:.2f}',f'{r.sum()}/{n}',f'{r.double().mean():.2%}', 'eligible',f'{r.sum()}/{a.sum()}',f'{r.sum().double()/a.sum():.2%}' if a.any() else 'NA', 'P to L',int((r&(s[:,0]==1)).sum()),'L to P',int((r&(s[:,0]==-1)).sum()),'self',f'{r[p.mask_self].sum()}/{p.mask_self.sum()}', 'nonself',f'{r[~p.mask_self].sum()}/{(~p.mask_self).sum()}',show(r))
    for j,d in enumerate(MARGINS):
        rb=rev(p.bg[:n],d);rf=rev(p.hn[:n],d);same=rb&rf&(signs(p.bg[:n,0])==signs(p.hn[:n,0]));conf=rf&p.conf[:n]
        print('PAIR OVERLAP',f'margin={d:.2f}', 'both',f'{(rb&rf).sum()}/{rb.sum()}','of bare, same direction',same.sum(),show(same), 'opposite',show(rb&rf&~same),'full only', show(rf&~rb))
        bs=rev(p.bdiff[:,:n],d).sum(1)
        print('STABILITY',f'margin={d:.2f}', 'full endpoints both exclude zero',f'{conf.sum()}/{rf.sum()}',show(conf),'same direction & confident',int((same&conf).sum()), 'resampled counts central 95%',f'[{ci(bs)[0]:.2f}, {ci(bs)[1]:.2f}]')
        print('SITE flip rates, equal weight per pair: mean',f'{p.site_rev[:n,j].mean():.2%}','median',f'{p.site_rev[:n,j].quantile(.5):.2%}')
        print('RELEASES from H, among full N reversals',f'margin={d:.2f}')
        for k in ARM:
            if k in ['H','N']:continue
            z=p.full[:n,LABELS.index(k)];nlike=(signs(z)==signs(p.hn[:n,1]))&rf;clear=nlike&qual(z,d)
            hlike=(signs(z)==signs(p.hn[:n,0]))&rf
            print(' ',k,'N sign',f'{nlike.sum()}/{rf.sum()}',show(nlike),'N sign with margin',f'{clear.sum()}/{rf.sum()}',show(clear),'H sign',f'{hlike.sum()}/{rf.sum()}','H sign with margin',int((hlike&qual(z,d)).sum()))
        if d==.10:
            A=bool(rb.sum()>=5);B=bool(conf.sum()>=3 and (same&conf).any())
            hit={k:torch.sum(rf&(signs(p.full[:n,LABELS.index(k)])==signs(p.hn[:n,1]))) for k in ['F','I']}
            C=bool(hit['F']>hit['I']) if rf.any() else None
            print('Clear winners: H P -> N L bare',show(rb&(p.bg[:n,0]>0)), 'full',show(rf&(p.hn[:n,0]>0)))
            print('Clear winners: H L -> N P bare',show(rb&(p.bg[:n,0]<0)), 'full',show(rf&(p.hn[:n,0]<0)))
            print('Clear full, other readouts: retained in vocabulary-only',show(rf&rev(p.vocab[:n],d)),'retained in mean site log odds',show(rf&rev(p.site_gap[:n],d)))
    print('Exploratory length check. P vs L vector length influences relative gain, not absolute contribution.')
    lengths=p.parts[p.a].norm(dim=-1);short=lengths[:,0]<lengths[:,1]
    print('P shorter among originals',int(short[:n].sum()),'of',n,'median P/L length',f'{(lengths[:n,0]/lengths[:n,1]).quantile(.5):.4f}')
    for k,gg in [('bare',p.bg),('full',p.hn)]:
        sel=rev(gg[:n],.1);right=(gg[:n,1]>0)==short[:n]
        print(k,'native winner shorter among clear reversals',f'{(sel&right).sum()}/{sel.sum()}')
    for i,q in enumerate(p.orig):
        if i==n or rev(p.bg[i],.1) or rev(p.hn[i],.1):
            print('GAIN',q,'intact RMS / own RMS (P L)',*[f'{v:.4f}' for v in (rms(p.parts[p.a[i]].sum(0))/rms(p.parts[p.a[i]])).flatten().tolist()])
    controls(p)
    votes=sum(bool(k) for k in [A,B,C]);label=['REFUTED','PARTIAL','PARTIAL','SUPPORTED'][votes]
    print('A >=5 clear bare',A,'B >=3 confident clear full and >=1 same as bare',B,'C F>I among clear full by sign',C,'F',hit['F'],'I',hit['I'])
    print('D113 registered predictions',label,f'{votes}/3')

@torch.inference_mode()
def run():
    pre=hashed_start();m=load(threads=1)
    print('CPU threads',torch.get_num_threads(),m.embed.dtype,m.embed.device,'width',m.c['width'],'layers',m.c['layers'],'vocab',len(m.vocab))
    assert m.embed.device.type=='cpu' and m.embed.dtype==F64 and torch.get_num_threads()==1
    p=Panel(m);p.bare(m);measure(m,p);write_tables(p);report(p)
    Path('poem.txt').write_text(m.generate('~',80,temperature=.85,seed=20261227),encoding='utf-8')
    print('Ritual stock, seed 20261227, poem.txt',sha('poem.txt'))
    print('weights sha256 end',sha(WEIGHTS));print('PREREG sha256 end',sha('PREREG.md'))
    assert sha(WEIGHTS)==WPIN and sha('PREREG.md')==pre and sha(SOURCE)==PIN
    print('GATES PASS. D113 done. Hashes unchanged.')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf-8',buffering=1) as stream, contextlib.redirect_stdout(stream):
        try:run()
        except Exception:
            traceback.print_exc(file=stream);raise
