"""Rerun D151 without its modules. Invoke with campaign dpy from D151-v.
Stock forward for history likelihood, RNG replay, crossed pages, matched edits.
Dot-only L0 shortcut for all possible insertion times; compare actual and matched.
"""
import sys,os
sys.dont_write_bytecode=True
from pathlib import Path
HOME=Path.cwd().resolve()
assert HOME==Path(__file__).resolve().parent and HOME.name=='20261227-burn-D151-v'
os.environ['TMPDIR']=str(HOME)
sys.path.insert(0,str(HOME.parents[1]/'tools'))
from common import load,WDIR,ROOT
import torch as T
import csv, json, re, math, hashlib, time, traceback, contextlib
from collections import Counter,defaultdict
from statistics import NormalDist
source=HOME.parent/'20261227-burn-D151'
old=HOME.parent/'20261225-burn-D02-repl.cut1'
wt=Path(WDIR)/'model.safetensors'
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
reg='96f8593cf28f809f040b51b0dd93b375f3306d836263c60ade65d43e7788194d'
vr='7d5074dfed2d1df1f121d2d63f4110b7317c49eef6fad9cf2da3ec9144dfb015'
log=(source/'output.txt').read_text()
lines=['']+log.splitlines()
start=time.monotonic()
units=[8,30];marks='。，？！';breaks='~\n '+marks
B,N,L=32,256,32
DT=T.float64

def elapsed(): return '%.2fs'%(time.monotonic()-start)
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
def rows(p): return [json.loads(s) for s in p.read_text().splitlines()]
def table(p):
    with p.open(newline='') as f: return list(csv.DictReader(f,delimiter='\t'))
checks=Counter()
def receipt(ln,*pieces):
    for item in pieces:
        assert str(item) in lines[ln],(ln,item,lines[ln])
        checks[ln]+=1

def integrity():
    print('D151-v independent stock audit |',time.strftime('%F %T %z'))
    print('command dispatcher/dpy verify.py')
    print('verifier PREREG',sha(HOME/'PREREG.md'),'verify.py',sha(HOME/'verify.py'))
    assert sha(wt)==expected and sha(source/'PREREG.md')==reg and sha(HOME/'PREREG.md')==vr
    assert sha(source/'output.txt')=='e726dcc2bc4ea7fc04eb727a3f41c3d8f931a34252fc7fb282a9a8348515d3fa'
    print('weights start sha256',sha(wt))
    print('source output.txt sha256',sha(source/'output.txt'))
    seq=['PREREG.md','analyze.py','fresh.jsonl','matched.tsv','poem.txt','POSTHOC.md','supplement.py','index_line.txt','brief.md']
    stamps=[(source/n).stat().st_mtime_ns for n in seq]
    assert stamps==sorted(stamps)
    print('source mtimes ordered:',*seq)
    main,addon=log.split('\nBEGIN D151 DESCRIPTIVE ADDENDUM')
    prior=hashlib.sha256(main.encode()).hexdigest()
    receipt(254,prior);assert prior in (source/'POSTHOC.md').read_text()
    print('primary log prefix matches post hoc record',prior)
    for f,line in [(wt,2),(source/'PREREG.md',3),(source/'analyze.py',4),(Path(ROOT)/'daughter.py',5),(source/'fresh.jsonl',48),(source/'matched.tsv',116),(source/'poem.txt',247),(source/'supplement.py',255)]:
        receipt(line,sha(f));print('pinned',f.name,sha(f))
    for i in (248,317):receipt(i,expected)
    for i in (249,316):receipt(i,reg)
    oldlog=(old/'output.txt').read_text()
    for i,n in enumerate(('poems-B.jsonl','poems-C.jsonl','transfer-B-to-C.tsv','transfer-B-to-crossC.tsv'),12):
        digest=sha(old/n);receipt(i,digest);assert digest in oldlog; print('cut1',n,digest)
    assert 'CHECKSUM GATES PASS' in oldlog and 'weights end sha256 '+expected in oldlog
    assert 'Traceback' not in log and 'FAIL' not in log
    print('date/hash gates PASS; order is filesystem/log evidence, not external timestamping')

def optimize(y,v):
    # For each eligible label, evaluate every positive threshold level via ranks
    # from two sorted arrays. Ties fully included, then F1, higher score, id.
    a=v.sort().values.contiguous(); levels=a[a>0].unique(); freq=T.bincount(y,minlength=len(m.vocab))
    nf=(len(a)-T.searchsorted(a,levels)).double(); best=(-1.,)
    for c in T.where(freq>=5)[0].tolist():
        vc=v[y==c].sort().values.contiguous(); tp=len(vc)-T.searchsorted(vc,levels)
        joint=tp/nf.clamp(min=len(vc)); inds=T.where(joint==joint.max())[0]
        if joint[inds[0]].item()<best[0]: continue
        f1=2*tp[inds]/(len(vc)+nf[inds]); ix=int(inds[T.where(f1==f1.max())[0][-1]])
        key=(float(joint[ix]),float(f1.max()),float(levels[ix]),-c)
        if key>best:
            best=key;cut=(float(levels[ix])+(float(levels[ix-1]) if ix else 0.))/2
    return -best[-1],cut

def archive():
    refs={}
    for name in ['C','crossC']:
        ts=table(old/f'transfer-B-to-{name}.tsv')
        for u in units:
            row,=[r for r in ts if r['layer']=='0' and int(r['neuron'])==u];refs[name,u]=row
            assert row['target']=='。' and int(row['train_pass'])==1
    thresholds=T.tensor([float(refs['C',u]['tau']) for u in units],dtype=DT)
    for name,num,seed in [('B',240,250212500),('C',960,250222500)]:
        poems=rows(old/f'poems-{name}.jsonl');assert len(poems)==num
        assert all(r['seed']==seed+i and r['text'][0]=='~' and len(r['text'])==81 for i,r in enumerate(poems))
        for i in (0,num-1):assert m.generate('~',80,.85,seed+i)==poems[i]['text']
        x=T.tensor([m.encode(r['text']) for r in poems]);assert not (x==1).any()
        y=x[:,:80].flatten();cachevals=[]
        for part in x[:,:80].split(24):
            c={};m.forward(part,c);cachevals.append(c['layers.0.mlp'][:,:,units].reshape(-1,2))
        a=T.cat(cachevals);print(name,'poems',num,'0..79; first and last regenerated')
        for j,u in enumerate(units):
            if name=='B':
                label,tau=optimize(y,a[:,j]);assert label==dot and abs(tau-float(thresholds[j]))<1e-12
                print('all eligible labels winner',m.vocab[label],u,'estimated',tau,'frozen',float(thresholds[j]))
            target=y==dot; fires=a[:,j]>thresholds[j]
            h,k,n=int((fires&target).sum()),int(fires.sum()),int(target.sum())
            assert h/max(k,n)>.90
            if name=='C': assert [h,k,n]==[int(refs['C',u][f]) for f in ('TP','fires','n')]
            details=f'TP/fires/n={h}/{k}/{n} P={h/k:.6f} R={h/n:.6f}'
            receipt({('B',8):19,('B',30):21,('C',8):24,('C',30):25}[name,u],details)
            print(name,'natural n'+str(u),details,'both >0.90')
    # Use the causal diagonal at variable t with real suffix still appended.
    test=x[:158,:80].clone();t=T.arange(158)%79+1;idx=T.arange(len(t));test[idx,t]=dot
    c={};m.forward(test,c);acts=c['layers.0.mlp'][idx,t][:,units]
    for j,u in enumerate(units):
        r=refs['crossC',u];h=int((acts[:,j]>thresholds[j]).sum())
        assert float(r['tau'])==thresholds[j] and h==int(r['TP']) and len(t)==int(r['n'])
        v=f'hits={h}/{len(t)} misses={len(t)-h} R={h/len(t):.6f}';receipt(26,'n'+str(u)+' '+v)
        print('D02-repl.cut1 forced',u,v)
    print('archived premise PASS',elapsed())
    return thresholds

def write_law(logp):
    z=logp/.85;z[...,1]=-T.inf;return z.softmax(-1)

def dot_lookup():
    # L0: every forced mark has the same normalized query. Split the score
    # into a token lookup plus a predecessor lookup. Precompose both OV maps.
    w=m.W;E=m.embed; H=E/T.sqrt(E.square().mean(dim=1,keepdim=True)+1e-6)
    lookup=[]
    for i in range(2):
        pref=f'layers.0.heads.{i}.';q=w[pref+'q']@H[dot]/math.sqrt(H.shape[-1]);k=H@w[pref+'k'].T
        left,right=(k*q).chunk(2,dim=1)
        V=(H@w[pref+'v'].T)@w[pref+'o'].T
        lookup.append((left.sum(-1),right.sum(-1),V,w[f'position.{i}']))
    return lookup

def all_dots(x,lookup):
    # Simultaneously insert at all prefix lengths, keeping diagonal separate.
    n,width=x.shape;t=T.arange(1,width+1);col=T.arange(width)
    h=m.embed[dot].expand(n,width,-1).clone()
    for left,right,V,pos in lookup:
        scores=right[x];scores[:,1:]+=left[x[:,:-1]]
        z=scores.unsqueeze(1)+pos[1:width+1,:width]
        z.masked_fill_(col[None,:]>=t[:,None],-T.inf)
        diag=right[dot]+left[x]+pos[t,t]
        a=T.cat((z,diag.unsqueeze(-1)),dim=2).softmax(-1)
        h+=a[:,:,:-1]@V[x]+a[:,:,-1:]*V[dot]
    return ((h/T.sqrt(h.square().mean(dim=-1,keepdim=True)+1e-6))@m.W['layers.0.first'][units].T).clamp_min(0)

def fresh():
    assert m.generate('~',80,.85,20261227)==(source/'poem.txt').read_text()
    print('stock poem seed 20261227 exact')
    data=rows(source/'fresh.jsonl');assert len(data)==B*N
    for ix,(block,i,s) in enumerate(data):
        assert (block,i)==divmod(ix,N) and s[0]=='~' and len(s)==L+1 and 1 not in m.encode(s)
        assert all(c in breaks or '\u4e00'<=c<='\u9fff' for c in s)
    text=[s for _,_,s in data];x=T.tensor([m.encode(s) for s in text]).view(B,N,L+1)
    lookup=dot_lookup();prior=T.empty(B,N,L,dtype=DT);act=T.empty(B,N,L,2,dtype=DT)
    err=0;diff=0
    for b,block in enumerate(x):
        # One stock teacher-forcing pass gives every RNG-conditioned next law;
        # token-by-token equality verifies the batched recursion by induction.
        c={};lp=m.forward(block,c)[:,:-1];prior[b]=lp[:,:,dot].exp()
        g=T.Generator().manual_seed(151271000+b)
        for j in range(L):
            nxt=T.multinomial(write_law(lp[:,j]),1,generator=g).squeeze(1)
            diff+=int((nxt!=block[:,j+1]).sum())
        act[b]=all_dots(block[:,:-1],lookup)
        sampled=block[:,1:]==dot
        err=max(err,float((act[b]-c['layers.0.mlp'][:,1:,units])[sampled].abs().max()))
    assert diff==0 and err<1e-9
    print('fresh.jsonl stock draws',B,'blocks',N,'rows/block',len(data),'continuations, lengths 1 to 32,',prior.numel(),'tokens, errors',diff,'max L0 error sampled 。',err,elapsed())
    prev=x[:,:,:-1];sample=x[:,:,1:]==dot;mask=T.isin(prev,T.tensor(m.encode(breaks)))
    labels=['all','Han','boundary']+list(breaks);groups=[T.ones_like(mask),~mask,mask]+[prev==i for i in m.encode(breaks)]
    allr=[]
    for k,(tag,sel) in enumerate([('forced',groups[0]),('sampled',sample)]):
        counts=[]
        for j,(label,take) in enumerate(zip(labels,groups)):
            ok=take&sel;n=int(ok.sum());q=act[ok];hit=(q>cuts).sum(0).tolist();counts.append([n]+hit)
            ln=51+10*k+j;receipt(ln,f'n={n}')
            line=f'{tag} {repr(label)} n={n}'
            for iu,u in enumerate(units):
                hits=hit[iu];piece=f'n{u} hits={hits}/{n} misses={n-hits} R={hits/n:.6f} ({100*hits/n:.3f}%) mean={q[:,iu].mean():.6f}'
                receipt(ln,piece);line+=' '+piece
            print(line)
        allr.append(T.tensor(counts,dtype=DT))
        pct=f'{100*counts[2][0]/counts[0][0]:.2f}%';receipt(256+3*k,pct);print(tag,'boundary',pct)
    f,s=allr;cells=[1]+list(range(3,len(groups)))
    for i,u in enumerate(units,1):
        mix=(f[cells,i]/f[cells,0])@(s[cells,0]/s[0,0]);a=f[0,i]/f[0,0];end=s[0,i]/s[0,0]
        msg=f'forced {100*a:.2f}% standardized {100*mix:.2f}% sampled {100*end:.2f}%';receipt(261+i,msg);print('post hoc n'+str(u),msg)
    return text,x,prior,act

def match():
    # Strata are local to (b,t); use literal positions instead of distances.
    banks=[[] for _ in range(4)];pool=high=low=0
    for t in range(4,L+1):
        for b in range(B):
            vals=P[b,:,t-1].tolist();tx=[s[:t] for s in txt[b*N:(b+1)*N]];words=[];other=[]
            groups=[defaultdict(list) for _ in range(3)]
            for i,s in enumerate(tx):
                if s[-1] in breaks: other.append(i);continue
                words.append(i);pool+=1
                if vals[i]>=.15: high+=1
                elif vals[i]<=.05:low+=1
                else:continue
                last=max(map(s.rfind,breaks));start=s.rfind('~')
                keys=((last,s[last],start,s[-1]),(last,s[last],s[-1]),(last,s[last],start))
                for g,key in zip(groups,keys):g[key].append(i)
            for k,g in enumerate(groups):
                for members in g.values():
                    order=sorted(members,key=lambda i:(vals[i],i));lo=[i for i in order if vals[i]<=.05];hi=[i for i in order[::-1] if vals[i]>=.15]
                    if k<2:banks[k].extend((t,b,i,j) for i,j in zip(hi,lo))
                    else:
                        for i in hi:
                            j=next((j for j in lo if tx[i][-1]!=tx[j][-1]),None)
                            if j is not None:banks[k].append((t,b,i,j));lo.remove(j)
            if not t%4:banks[3].extend((t,b,i,j) for i,j in zip(words,other))
    receipt(72,f'n={pool}',f'0.15: {high}',f'0.05: {low}')
    print('t=4..32 Han eligible',pool,'>=0.15',high,'<=0.05',low,'exact/relaxed/different/Han-boundary',list(map(len,banks)))
    for k,ids in enumerate(banks):
        assert len({(b,t,i) for t,b,h,l in ids for i in (h,l)})==len(ids)*2
        banks[k]=T.tensor(sorted(ids))
    return banks

def take(panel):
    t,b,h,l=panel.T;ii=T.stack([h,l],dim=1)
    return P[b[:,None],ii,t[:,None]-1],A[b[:,None],ii,t[:,None]-1]

def cross(panel,name,base):
    ps,acts=take(panel);v=T.cat((ps.unsqueeze(-1),acts),dim=2)
    swapped=T.empty_like(v)
    for t in range(4,L+1):
        ix=T.where(panel[:,0]==t)[0]
        for batch in ix.split(128):
            if not len(batch):continue
            part=panel[batch]; x=X[part[:,1,None],part[:,2:],:t+1].clone()
            x[:,:,t-1]=x.flip(1)[:,:,t-1];x[:,:,t]=dot
            c={};lp=m.forward(x.flatten(0,1),c)
            val=T.column_stack((lp[:,t-1,dot].exp(),c['layers.0.mlp'][:,t,units]))
            swapped[batch]=val.view(-1,2,3)
    grid=T.stack((v[:,0],swapped[:,0],swapped[:,1],v[:,1]),dim=1)
    receipt(base,name,f'pairs {len(panel)}'); print(name,len(panel),'pairs (HH HL LH LL)')
    for j,(label,arr) in enumerate([('pre P(。)',grid[:,:,0]),('n8 act/cut',grid[:,:,1]/cuts[0]),('n8 R',(grid[:,:,1]>cuts[0]).double()),('n30 act/cut',grid[:,:,2]/cuts[1]),('n30 R',(grid[:,:,2]>cuts[1]).double())]):
        means=arr.mean(0);gap=means[0]-means[-1];hist=means[:2].mean()-means[2:].mean();last=means[::2].mean()-means[1::2].mean();inter=means[0]+means[3]-means[1]-means[2]
        assert abs(float(hist+last-gap))<1e-10
        row=' '.join(f'{x:.6f}' for x in means)
        receipt(base+1+2*j,row,f'gap {gap:+.6f}',f'history {hist:+.6f}',f'char {last:+.6f}',f'interaction {inter:+.6f}')
        print(label,row,f'gap {gap:+.6f} history {hist:+.6f} char {last:+.6f} interaction {inter:+.6f}')
    print('stock crossed pages PASS',elapsed())

class Replace(dict):
    # Stock Daughter.forward publishes the actual ReLU tensor to cache before
    # the residual write. Modify just the designated coordinate, not weights.
    def __init__(self,op):super().__init__();self.op=op;self.done=False
    def __setitem__(self,key,a):
        if key=='layers.0.mlp':
            assert not self.done;self.done=True
            if self.op:
                u=units[(self.op-1)//2]
                if self.op%2:a[:,-1,u]=0
                else:a[:,-1,u]=a[:,-1,u].view(-1,2).flip(1).flatten()
        super().__setitem__(key,a)

def matched(panel):
    n=len(panel);pr,acts=take(panel)
    activ=T.empty((n,4,2,2),dtype=DT);out=T.empty((n,4,2,5,2,2),dtype=DT)
    signs=T.tensor(m.encode(marks));targets=m.encode('\n~')
    for t in range(4,L+1):
        for batch in T.where(panel[:,0]==t)[0].split(24):
            if not len(batch):continue
            part=panel[batch]; x=X[part[:,1,None],part[:,2:],:t+1]
            trial=x[:,None].repeat(1,4,1,1);trial[:,:,:,t]=signs[None,:,None];ids=trial.flatten(0,2)
            for op in range(5):
                c=Replace(op);lp=m.forward(ids,c)[:,-1];assert c.done
                read=c['layers.0.mlp'][:,-1,units].reshape(-1,4,2,2)
                if not op:activ[batch]=read
                else:
                    want=activ[batch].clone();u=(op-1)//2;want[:,:,:,u]=0 if op%2 else want.flip(2)[:,:,:,u]
                    assert T.equal(read,want)
                probs=T.stack([lp.exp()[:,targets],write_law(lp)[:,targets]],dim=1)
                out[batch,:,:,op]=probs.view(-1,4,2,2,2)
    err=(activ[:,0]-acts).abs().max().item();assert err<1e-9
    print('stock mark vs L0 simultaneous insertion worst',err)
    ledger=table(source/'matched.tsv');assert len(ledger)==8*n
    cols=[o+'_'+d+'_'+y for o in ['stock','off8','swap8','off30','swap30'] for d in ['raw','writer'] for y in ['newline','tilde']]
    assert list(ledger[0])==['pair','t','block','row','side','prefix','prior','mark','n8','n30']+cols
    vals=T.cat([pr[:,None,:,None].expand(-1,4,-1,1),activ,out.flatten(3)],dim=-1)
    got=T.full_like(vals,T.nan);used=set()
    for r in ledger:
        k=int(r['pair']);a=marks.index(r['mark']);s='HL'.index(r['side']);t,b,h,l=panel[k].tolist();i=[h,l][s]
        assert list(map(int,[r['t'],r['block'],r['row']]))==[t,b,i]
        assert json.loads(r['prefix'])==txt[b*N+i][:t]
        assert T.isnan(got[k,a,s]).all();got[k,a,s]=T.tensor([float(r[z]) for z in ['prior','n8','n30']+cols],dtype=DT)
        used.add((b,i))
    errors=(got-vals).abs().flatten(0,2).amax(0);assert float(errors.max())<1e-9
    print('matched.tsv metadata exact',len(ledger),'rows,',n,'pairs,',2*n,'sites,',len(used),'continuations',vals.numel(),'numerics; worst prior/activations/outcomes',float(errors[0]),float(errors[1:3].max()),float(errors[3:].max()),elapsed())
    receipt(264,f'{n} pairs',f'{2*n} distinct sites',f'{len(used)} continuations')
    return pr,activ,out

class Boot:
    def __init__(self,block):
        self.count=T.bincount(block,minlength=B);self.block=block;self.den=self.count[resamples].sum(1)
        assert self.den.min()>0
    def calc(self,x,level=.95):
        totals=T.zeros(B,dtype=DT).index_add_(0,self.block,x.double());r=totals[resamples].sum(1)/self.den
        q=(1-level)*.5;lo,hi=T.quantile(r,T.tensor([q,1-q],dtype=DT)).tolist()
        return (x.double().mean().item(),lo,hi,float(r.std()))
    def fmt(self,x,level=.95):
        val,a,b,_=self.calc(x,level);return f'{val:+.6f} [{a:+.6f}, {b:+.6f}]'

def review(panel,loose,pr,activ,out):
    global resamples
    resamples=T.randint(B,(5000,B),generator=T.Generator().manual_seed(151271999))
    n=len(panel);t,b,h,l=panel.T;boot=Boot(b);calls=(activ>cuts).double();dc=calls[:,:,0]-calls[:,:,1];da=(activ[:,:,0]-activ[:,:,1])/cuts
    placebo=T.randint(2,(n,),generator=T.Generator().manual_seed(151272000)).double()*2-1
    first=T.tensor([txt[bb*N+hh][:tt].count('~')==1 for tt,bb,hh,ll in panel.tolist()]);prev=X[b,h,t-1];lead=int(prev.mode().values)
    assert T.equal(prev,X[b,l,t-1]);assert (pr[:,0]>=.15).all() and (pr[:,1]<=.05).all()
    print('exact pairs',n,'blocks',int((boot.count>0).sum()),'min/max',int(boot.count.min()),int(boot.count.max()),'first',int(first.sum()),'leading',m.vocab[lead],int((prev==lead).sum()))
    assert n>=400 and int((boot.count>0).sum())>=20
    receipt(73,f'pairs={n}',f'blocks={int((boot.count>0).sum())}',f'first-stanza={int(first.sum())}/{n}')
    for v,c in Counter(prev.tolist()).items():receipt(74,m.vocab[v]+':'+str(c))
    for v,c in Counter(t.tolist()).items():receipt(75,f'{v}:{c}')
    def avg(label,ln,x):
        a,z=x.double().mean(0)*100;val=f'H {a:.2f}% L {z:.2f}% difference {a-z:+.2f} pp';receipt(ln,val);print(label,val)
    avg('pre P(。)',265,pr)
    for name,ln,panel0 in [('exact',77,panel),('exclude leader',80,panel[prev!=lead]),('later',83,panel[~first]),('relaxed',86,loose)]:
        prior,rr=take(panel0);bt=Boot(panel0[:,1]);receipt(ln,f'pairs {len(panel0)}',' '.join(f'{v:.6f}' for v in prior.mean(0)))
        print(name,len(panel0))
        for j,u in enumerate(units):
            hits=(rr[:,:,j]>cuts[j]).double();resp=rr[:,:,j]/cuts[j]
            r=bt.fmt(hits[:,0]-hits[:,1]);a=bt.fmt(resp[:,0]-resp[:,1]);receipt(ln+1+j,'H-L '+r,'H-L '+a);print(' n'+str(u),'recall',r,'response',a)
    print('paired high minus low; 32-block bootstrap 5000 draws; 95%, exchange 97.5%')
    for j,u in enumerate(units):
        for k,mark in enumerate(marks):
            avg(mark+' n'+str(u),[270,273,274,275][k]+14*j,calls[:,k,:,j]);ln=[119,125,129,133][k]+2*j+(j if k==0 else 0)
            receipt(ln,boot.fmt(da[:,k,j]));receipt(ln+1,boot.fmt(dc[:,k,j]))
        for sub,tag,ln in [(first,'first',271),(~first,'later',272)]:
            receipt(ln+14*j,f'n={int(sub.sum())}');avg(f'{tag} n={int(sub.sum())} n{u}',ln+14*j,calls[sub,0,:,j])
        pll=boot.fmt(dc[:,0,j]*placebo);plr=boot.fmt(da[:,0,j]*placebo);receipt(121+j*3,pll,plr);print('placebo n'+str(u),pll,plr)
    # Check the sub-gates quantitatively and display actual bootstrap SEs.
    ab=[]
    for ix,(key,x,bar) in enumerate([('A1',dc[:,0,1],.05),('A2',dc[:,0,1]-dc[:,0,0],.03),('B1',da[:,0,1],.03),('B2',da[:,0,1]-da[:,0,0],0.),('B3',da[:,0,1]-da[:,1:,1].mean(1),0.)]):
        receipt(137+ix,key,boot.fmt(x));v,lo,hi,se=boot.calc(x);ab.append(v>=bar and lo>0)
        print(key,boot.fmt(x),'bar',f'{bar:+.6f}',f'SE {se:.6f}','pass',ab[-1])
    held=[];diag={}
    for law,label in enumerate(['raw','writer']):
        for k,target in enumerate(['newline','tilde']):
            q=out[:,0,:,:,law,k];base=q[:,:,0];avg(label+' '+target,266+law+2*k,base)
            for j,u in enumerate(units):
                mute=q[:,:,1+2*j];sw=q[:,:,2+2*j]
                diff=100*(base-mute);exchange=T.stack((base[:,0]-sw[:,0],sw[:,1]-base[:,1]),1)*100;paired=exchange.mean(1)
                delta=T.log(base/(1-base))-T.log(mute/(1-mute));odds=math.exp(float(delta.mean()))
                snip=f'intact−mute pooled {diff.mean():+.3f} pp, H {diff[:,0].mean():+.3f} L {diff[:,1].mean():+.3f}; geometric odds ratio {odds:.4f}; exchange {paired.mean():+.4f} pp; mean abs per recipient {exchange.abs().mean():.4f} pp'
                print(label,target,'n'+str(u),snip)
                receipt(277+14*j+4*k+2*law,snip)
                ln=[[147,152],[158,163],[169,173],[178,182]][k+2*law][j]
                receipt(ln,'pooled '+boot.fmt(diff.mean(1)),'interaction '+boot.fmt(diff[:,0]-diff[:,1]),'exchange97.5 '+boot.fmt(paired,.975))
                receipt(ln+2-law,'pooled '+boot.fmt(delta.mean(1)))
                print('    pooled mute pp',boot.fmt(diff.mean(1)),'exchange',boot.fmt(paired,.975))
                if not law:
                    pl=boot.fmt(paired*placebo,.975);receipt(ln+1,pl);print('    shuffled exchange',pl);diag[j,k]=paired
                    if u==30:
                        v,lo,hi,se=boot.calc(paired,.975);held.append(abs(v)>=.25 and lo*hi>0);print('    C',target,'bar 0.25 pp',f'SE {se:.6f}','pass',held[-1])
    votes=[all(ab[:2]),all(ab[2:]),any(held)];decision=['REFUTED','PARTIALLY SUPPORTED','PARTIALLY SUPPORTED','SUPPORTED'][sum(votes)]
    print('D151 gates',votes,f'{sum(votes)}/3',decision);receipt(246,f'A calls {votes[0]} | B activation {votes[1]} | C continuation {votes[2]} | {sum(votes)}/3 | adequate True | premise True');receipt(251,decision)
    z=NormalDist().inv_cdf;print('planning normal approximation, 400 independent pairs, two-sided 5%, 80% power',f'{(z(.975)+z(.8))/math.sqrt(400):.2f}','paired SD; not the achieved cluster precision')
    print('post hoc 9999 random sign draws; diagnostic only')
    dat=T.stack([v for j in range(2) for v in [dc[:,0,j],da[:,0,j],diag[j,0],diag[j,1]]],1)
    gen=T.Generator().manual_seed(151272001)
    for k,w in enumerate([dat,T.stack([dat[b==i].sum(0) for i in range(B)])]):
        # Same torch stream as registered; one-signed sum per draw.
        sg=T.randint(2,(9999,len(w)),generator=gen)*2-1
        ss=(sg.double()@w/n).abs();qu=T.quantile(ss,T.tensor([.95,.99],dtype=DT),dim=0)
        for j in range(dat.size(1)):
            msg=f'observed={dat[:,j].mean():+.6f} original pair placebo={(dat[:,j]*placebo).mean():+.6f} absQ95={qu[0,j]:.6f} absQ99={qu[1,j]:.6f}'
            ln=299+8*k+j;receipt(ln,msg);print(lines[ln].split('observed=')[0]+msg)

# Manually keyed source ranges (1-based) for numeric lines in each deliverable.
# Numerical values are rebuilt above; here check that the literal quoted forms
# are also greppable on the subject-specific source lines, including rounding.
def crosswalk():
    refs={'brief.md':{2:[1],4:[1],6:[1,246],10:[1,18,19,21,23,24,25,26,253],12:[1,38,52,54,55,56,57,256,259],14:[72,73,265],18:[270,273,274,275],19:[284,287,288,289],21:[78,79,137,139,141],23:[91,100,102,111],25:[266,268],29:[277],30:[281],31:[291],32:[295],34:[1,37,152,163,291,293,295,297],36:[1,38,50,298],38:[115],42:[263],44:[1,268,295],48:[285,286]},'index_line.txt':{1:[1,73,246,263,270,284,291,295]},'followups.json':{1:[1,285,286]}}
    assert len((source/'index_line.txt').read_text().splitlines())==1
    follow=json.loads((source/'followups.json').read_text());assert 1<=len(follow)<=2 and all(set(f)=={'title','goal'} and all(f.values()) for f in follow)
    assert (source/'brief.md').read_text().startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D151')
    assert re.findall('^## (.*)$',(source/'brief.md').read_text(),re.M)==['Verified','What it means','Open questions']
    for name,link in refs.items():
        count=0;print('numeric receipts for',name,'sha256',sha(source/name))
        for i,s in enumerate((source/name).read_text().splitlines(),1):
            vals=re.findall(r'[+-]?\d+(?:\.\d+)?(?:[eE]-?\d+)?(?:/\d+)?%?',s)
            if not vals:continue
            count+=len(vals);assert i in link,(name,i,vals)
            # >0.90 and the insertion range/thresholds are design values from
            # PREREG. Explicitly verified against their numerical tests too.
            assert all(x in log for x in vals), (name,i,vals)
            design=(source/'PREREG.md').read_text().splitlines()[6] if (name,i)==('brief.md',10) else ''
            missing=[x for x in vals if not any(x in lines[k] for k in link[i]) and not (x=='0.90' and '≥0.90' in design)]
            print(f'{name}:L{i} <= source output {link[i]}'+(' and PREREG L7 for 0.90' if design else '')+':',*vals)
            assert not missing,(name,i,missing)
        print(name,'matched numeric tokens',count)
    print('source exact field / phrase tests',sum(checks.values()),'on',len(checks),'source lines')

def main():
    global m,dot,cuts,txt,X,P,A
    integrity();m=load(threads=1);dot=m.id['。']
    print('CPU',m.embed.device,'dtype',m.embed.dtype,'torch',T.__version__,'threads',T.get_num_threads(),'nice',os.nice(0))
    assert m.embed.device.type=='cpu' and m.embed.dtype==DT and T.get_num_threads()==1
    cuts=archive();txt,X,P,A=fresh();exact,loose,diff,sep=match()
    pr,ac,y=matched(exact);review(exact,loose,pr,ac,y)
    cross(diff,'diffHan',91);cross(sep,'Han-boundary',102);crosswalk()
    assert sha(wt)==expected and sha(HOME/'PREREG.md')==vr and sha(source/'PREREG.md')==reg
    print('weights end sha256',sha(wt),'both preregs unchanged')
    print('independent numerical checks PASS',elapsed())

if __name__=='__main__':
    with (HOME/'output.txt').open('w',buffering=1) as out,contextlib.redirect_stdout(out),T.inference_mode():
        try:main()
        except Exception:traceback.print_exc(file=out);raise
    print('D151-v numerical audit complete; see output.txt',elapsed())
