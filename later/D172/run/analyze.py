"""D172. From this directory: dispatcher/dpy analyze.py
One CPU thread, no updates. Output.txt is generated here; audit.py contains selection/spelling checks.
"""
import sys
sys.dont_write_bytecode=True
import os, time, csv, gzip, hashlib, math, itertools as it
from collections import defaultdict
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
HERE=Path(__file__).resolve().parent
assert HERE==Path.cwd()
sys.path.insert(0,str(HERE.parents[1]/'tools'))
from common import WDIR, load, torch, poem
from daughter import rms_norm
import audit
from audit import V,S,M,N,C,B,H,P,T,L,PART,PRON,WORDS,LABEL,vis,SIZE

WT=Path(WDIR)/'model.safetensors'
PIN={WT:'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
     audit.ARCH:'82f11801392189df8234e12f3403ed725879b77c7bf082457da6c22ac8a9e833',
     audit.D53:'fba3be7c1d77f2e0d7f32e5ca6f3966054b08d95fbebdb59dddadf861ab5f5cf',
     audit.D100/'corpus.jsonl':'5ba3be6f237ba78a67a89ca45f943660f198b949f3f902ca08ddc843552abe20',
     audit.D100/'panel.jsonl':'0b44bca68878a9c1fca33d5848926da4d9d6fe44e91b87b16f4906033ba1dc4a',
     audit.D105/'panel.jsonl':'b2e990e1259dcd492b7531b50886003a06c99cb1c2d0ebdd5c9306251ec77c85'}
OTH=[WT.with_name('config.json'),WT.parents[2]/'daughter.py',HERE.parents[1]/'tools/common.py',HERE/'PREREG.md',HERE/'analyze.py',HERE/'audit.py']
D=torch.float64; R=5000; NUM=len(V); VOCAB=384
MODE=['stock','off','cool']
F=''.join(w[0] for w in WORDS)+PART   # one parallel leaf for each compound or particle
STEP=len(F)+2
G={'N':[1,2,3],'C':list(range(4,10)),'B':list(range(10,16)),'blank':[0]}
REF=['C','B','blank']
START=time.monotonic()

def sha(p):
    with open(p,'rb') as h: return hashlib.file_digest(h,'sha256').hexdigest()
def pins(when):
    result={p:sha(p) for p in [*PIN,*OTH]}
    for p,h in result.items(): print(when,p.parent.name+'/'+p.name,'sha256',h)
    assert all(result[p]==h for p,h in PIN.items())
    return result

def log(*msg): print('elapsed %.2fs'%(time.monotonic()-START),*msg,flush=True)
def pct(x): return f'{float(x):.3%}'
def pp(x): return f'{100*float(x):+.3f}'
def pp2(x): return f'{100*float(x):+.2f}'
def line(x): return ' '.join(map(pct,x))
def shifts(x): return ' '.join(map(pp,x))
def group(key): return G[key] if key in G else [M.index(key)]

def categories(m):
    o=''.join(c for c in m.vocab if c not in H+P+T+L+'＊')
    assert all('\u3400'<=c<='\u9fff' for c in T+L+o)
    assert sorted(m.encode(H+P+T+L+o))==[j for j in range(VOCAB) if j!=1]
    assert set('月天'+PART+PRON)<=set(o) and set(w[0] for w in WORDS[2:6])<=set(L)
    assert len(set(F))==len(F) and len(set(V))==NUM and len(set(M))==16
    allchars=V+S+N+B+C+H+P+T+L+PART+PRON+'的'+''.join(WORDS)
    assert 1 not in m.encode(allchars) and m.decode(m.encode(allchars))==allchars
    sets=dict(zip(LABEL,[H,P,T,L,o])); sets.update({'。':'。','HP':H+P,'pron':PRON,'T+月天':T+'月天',
                  'L-no名聲':L.replace('名','').replace('聲',''),'L+月天':L+'月天','名聲':'名聲','時':'時'})
    names=list(sets)+WORDS+['strictT','noun4','particleH','H+particleH']
    mask=torch.zeros(VOCAB,len(sets),dtype=D)
    for j,chars in enumerate(sets.values()): mask[m.encode(chars),j]=1
    print('PASS alphabet. S',S,'N',N,'C',C,'B',B,'blank ∅','verbs',V,'id 1 blocked. ⏎ newline, ␣ space.')
    print('H',vis(H),'P',vis(P),'T',T,'L',L,'O',o)
    print('exact pairs',*WORDS,'particles',PART,'pronouns',PRON,'strictT=時候+歲月, noun4=名字+聲音+眼淚+花兒')
    return mask,names

# Same operations as daughter.py, with a fork after each prefix XSm and again after each 的.
# Rows: shared prefix; for each verb, V, 的, then 15 siblings. Only ancestors/self visible.
class Layout:
    def __init__(self,m,n):
        self.n=n; par=list(range(-1,n-1)); ids=[]
        for v in V:
            par.extend([n-1,len(par)]+[len(par)+1]*len(F)); ids+=m.encode(v+'的'+F)
        self.tail=torch.tensor(ids); paths=[]
        for i,p in enumerate(par): paths.append(([i] if p<0 else paths[p]+[i]))
        self.pos=torch.tensor([len(row)-1 for row in paths]); self.par=torch.tensor(par)
        assert int(self.pos.max())<128
        allow=torch.zeros(len(par),len(par),dtype=torch.bool)
        for i,row in enumerate(paths): allow[i,row]=True
        self.bias=[m.W[f'position.{j}'][self.pos[:,None],self.pos[None,:]].masked_fill(~allow,-torch.inf) for j in range(3)]

    def run(self,m,base):
        w=m.W; b=base.shape[0]; ids=torch.cat((base,self.tail.expand(b,-1)),1)
        def scores(x,name,j):
            q=x@w[name+'.q'].T; k=x@w[name+'.k'].T
            first=k[:,self.par,:64]; first[:,0]=0
            keys=torch.cat((first,k[:,:,64:]),2)
            return q@keys.transpose(1,2)/math.sqrt(128)+self.bias[j]
        x=m.embed[ids]
        for l in range(2):
            h=rms_norm(x); add=0
            for j in range(2):
                name=f'layers.{l}.heads.{j}'
                a=scores(h,name,j).softmax(-1)
                add=add+(a@(h@w[name+'.v'].T))@w[name+'.o'].T
            x=x+add
            act=(rms_norm(x)@w[f'layers.{l}.first'].T).relu()
            x=x+act@w[f'layers.{l}.second'].T
        x=rms_norm(x); out=slice(self.n-1,None)
        y=x[:,out]@m.unembed.T+w['bias'][self.pos[out]]
        ptr=scores(x,'pointer',2)[:,out]
        z=torch.cat((y,ptr),-1).softmax(-1)
        raw=z[:,:,:VOCAB].scatter_add(2,ids[:,None,:].expand(-1,y.size(1),-1),z[:,:,VOCAB:])
        assert (raw.sum(-1)-1).abs().max()<1e-11
        lp=raw.log(); lp[:,:,1]=-torch.inf; y[:,:,1]=-torch.inf
        result=torch.stack((lp.softmax(-1),y.softmax(-1),(lp/.85).softmax(-1)))
        assert (result.sum(-1)-1).abs().max()<1e-11 and not result[...,1].any()
        return result

def live_check(m,base,r,offset):
    # Fully separate unbranched CPU calls. Compare every output at each position of a sampled path.
    plan=[]
    for i in range(len(base)):
        j=(offset+i)%NUM; f=(offset+i)%len(F)
        plan.append([j,f]);
    suffix=torch.tensor([m.encode(V[j]+'的'+F[f]) for j,f in plan]); ids=torch.cat((base,suffix),1)
    ref=m.forward(ids)[:,-4:]; ref[:,:,1]=-torch.inf
    real=m._scores
    def no_ptr(x,name,j):
        z=real(x,name,j)
        return torch.full_like(z,-torch.inf) if name=='pointer' else z
    m._scores=no_ptr
    try: alt=m.forward(ids)[:,-4:]; alt[:,:,1]=-torch.inf
    finally: del m._scores
    target=torch.stack([ref.softmax(-1),alt.softmax(-1),(ref/.85).softmax(-1)])
    observed=torch.stack([r[:,i,[0,1+j*STEP,2+j*STEP,3+j*STEP+f]] for i,(j,f) in enumerate(plan)],1)
    delta=(target-observed).abs().amax((1,2,3))
    assert delta.max()<1e-9, delta
    return delta

def metrics(m,r,mask):
    # mode, batch, verb, [V probability, entry, five pre-的 bins, post-的 q_k ...]
    b=r.size(1); z=r[:,:,1:].reshape(3,b,NUM,STEP,VOCAB)
    vprob=r[:,:,0,m.encode(V)]; a=z[:,:,:,0]; q=z[:,:,:,1]; leaf=z[:,:,:,2:]
    e=a[...,m.id['的']]
    pairs=q[...,m.encode(F[:len(WORDS)])]*leaf[...,torch.arange(len(WORDS)),m.encode(''.join(w[1] for w in WORDS))]
    particle=(q[...,m.encode(PART)]*leaf[...,len(WORDS):,:][...,m.encode(H)].sum(-1)).sum(-1)
    sums=torch.stack((pairs[...,:2].sum(-1),pairs[...,2:6].sum(-1),particle,particle+q[...,m.encode(H)].sum(-1)),-1)
    vals=torch.cat((vprob[...,None],e[...,None],a@mask[:,:5],q@mask,pairs,sums),-1)
    assert (vals[...,2:7].sum(-1)-1).abs().max()<1e-11 and (vals[...,7:12].sum(-1)-1).abs().max()<1e-11
    assert torch.isfinite(vals).all() and vals.min()>=0 and vals.max()<=1+1e-11
    return vals,a,q,e[...,None]*q

def collect(m,xs,mask,names):
    data=torch.full((3,SIZE,2,16,NUM,len(names)+7),float('nan'),dtype=D)
    total=torch.zeros((3,3,16,NUM,VOCAB),dtype=D) # mode, afterV/supplied/joint, insert, V, token
    dists=torch.zeros((3,15,15,NUM,VOCAB),dtype=D)
    ip,jp=map(torch.tensor,zip(*it.combinations(range(15),2)))
    layouts={}; batches=[]; blanks=defaultdict(list)
    for i,x in enumerate(xs):
        for s,y in enumerate(S):
            batches.append([(i,s,k,m.encode(x+y+M[k])) for k in range(1,16)])
            blanks[len(x)].append((i,s,0,m.encode(x+y)))
    for raw in blanks.values(): batches.extend(raw[l:l+15] for l in range(0,len(raw),15))
    worst=torch.zeros(3,dtype=D); nref=0; nb=0
    for t,rows in enumerate(batches):
        i,s,k,base=map(torch.tensor,zip(*rows)); length=base.size(1)
        if length not in layouts: layouts[length]=Layout(m,length)
        lay=layouts[length]; r=lay.run(m,base)
        if t%61==0 or t in (0,1,len(batches)-1,SIZE*2,SIZE*2+1) or length in (13,62):
            worst=torch.maximum(worst,live_check(m,base,r,t)); nref+=len(rows)*4
            if not k[0]: nb+=len(rows)*4
        vals,a,q,j=metrics(m,r,mask); data[:,i,s,k]=vals
        h=torch.stack([a,q,j],1)
        if k[0]:
            assert k.tolist()==list(range(1,16))
            total[:,:,1:]+=h
            dists[:,ip,jp]+=.5*(a[:,ip]-a[:,jp]).abs()
        else: total[:,:,0]+=h.sum(2)
        if (t+1)%180==0: log('batches',t+1,'of',len(batches))
    assert data.isfinite().all() and nref>0 and nb>0
    total/=SIZE*2; dists/=SIZE*2
    assert (total[:,0,:,:,m.id['的']]-data[...,1].mean((1,2))).abs().max()<1e-10
    assert (total[:,2].sum(-1)-data[...,1].mean((1,2))).abs().max()<1e-10
    print('PASS tree forward vs unbranched readouts per mode',nref,'including blank',nb,'max error stock off cool',*[f'{x:.3g}' for x in worst])
    print('PASS fully crossed X S m V',SIZE,len(S),len(M),len(V),'=',SIZE*2*16*NUM,'prompts, 3 readouts. Each branch depth',STEP-2,'alternative leaf spellings.')
    return data,total,dists

def save(data,names):
    cols=['Pverb','entry']+['pre'+x for x in LABEL]+['q'+name for name in names]
    print('cells.tsv.gz: probabilities, j=entry*q per row; full=Pverb*j. Columns',*cols)
    with gzip.open('cells.tsv.gz','wt',encoding='utf8',compresslevel=1,newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n'); w.writerow(['mode','X','S','slot','V',*cols])
        for j,mode in enumerate(MODE):
            for i in range(SIZE):
                rows=data[j,i].flatten(0,2).tolist()
                w.writerows([mode,i,s,vis(a),v,*z] for (s,a,v),z in zip(it.product(S,M,V),rows))

def tally_tv(m,dists,total):
    print('\nSigned TV separation components: mean between − half sum of within means. Character distances before averaging. Ties against 的.')
    ranks={}
    def label(i): return vis(m.vocab[i])
    for a,mode in enumerate(MODE):
        for ref in ['C','B']:
            aa=range(3); bb=[j-1 for j in G[ref]]
            def parts(pairs):
                i,j=zip(*pairs); return dists[a,list(i),list(j)].mean(0)
            z=parts(it.product(aa,bb))-.5*(parts(it.combinations(aa,2))+parts(it.combinations(bb,2)))
            for k,v in enumerate(V):
                h=z[k]; t=h[m.id['的']]; rank=int((h>=t).sum()); ranks[mode,ref,v]=rank
                print('TV',mode,ref,v,'total=%+.6f'%h.sum(),'的 rank',rank,'term=%+.6f'%t,'largest',
                      *[f'{label(i)}:{h[i]:+.6f}' for i in h.argsort(descending=True)[:5].tolist()])
    for a,mode in enumerate(MODE):
        for k,v in enumerate(V):
            for tag in ['N',*N,*REF]:
                h=total[a,:,group(tag),k].mean(1)
                print('leaders',mode,v,tag,'supplied',*[label(i)+':'+pct(h[1,i]) for i in h[1].argsort(descending=True)[:8].tolist()])
            for ref in REF:
                h=total[a,:,G['N'],k].mean(1)-total[a,:,G[ref],k].mean(1)
                for z,kind in [(h[2],'J'),(h[1],'Q')]:
                    print('contrib',mode,v,ref,kind,'pp','by magnitude',*[label(i)+':'+pp(z[i]) for i in z.abs().argsort(descending=True)[:10].tolist()])
                    other=[i for i in z.abs().argsort(descending=True).tolist() if audit.cls(m.vocab[i])=='O' and i!=1][:5]
                    print('residual O',mode,v,ref,kind,'pp',*[label(i)+':'+pp(z[i]) for i in other])
    return ranks

# Statistics are vectors of matched background-level cells; treatments never independently resampled.
def resampler():
    gen=torch.Generator().manual_seed(17227)
    ix=torch.randint(SIZE//2,(R,SIZE),generator=gen); ix[:,SIZE//2:]+=SIZE//2
    w=torch.zeros(R,SIZE,dtype=D); w.scatter_add_(1,ix,torch.ones_like(w))
    assert (w[:,:SIZE//2].sum(1)==SIZE//2).all() and (w[:,SIZE//2:].sum(1)==SIZE//2).all()
    return w/SIZE

def summary(x):
    # mean, 0.5 and 99.5 percentile, all remaining dimensions preserved
    assert x.size(0)==SIZE
    y=BOOT@x.reshape(SIZE,-1)
    interval=torch.quantile(y,torch.tensor([.005,.995],dtype=D),dim=0)
    return torch.cat((x.mean(0).reshape(1,-1),interval),0).T.reshape(*x.shape[1:],3)

def ci(t): return f'{pp(t[0])} [{pp(t[1])}, {pp(t[2])}]'
def equivalent(t): return bool(((t[...,1]>-.03)&(t[...,2]<.03)).all())

def aggregate(a):
    # a [X,S,m,V,column], average over insert only here. Keep joint within m before reducing.
    e=a[...,1:2]; q=a[...,7:]; j=e*q; pv=a[...,0:1]
    return dict(pv=pv.mean(2),e=e.mean(2),pre=a[...,2:7].mean(2),q=q.mean(2),j=j.mean(2),
                full=(pv*j).mean(2),ve=(pv*e).mean(2))

def contrast(u,r):
    out={k:u[k]-r[k] for k in u}
    out['entryPart']=.5*(out['j']+u['e']*r['q']-r['e']*u['q'])
    out['followPart']=.5*(out['j']-u['e']*r['q']+r['e']*u['q'])
    assert (out['entryPart']+out['followPart']-out['j']).abs().max()<1e-12
    assert (out['j'][...,:5].sum(-1,keepdim=True)-out['e']).abs().max()<1e-12
    assert (out['entryPart'][...,:5].sum(-1,keepdim=True)-out['e']).abs().max()<1e-12
    return {k:w.mean(1) for k,w in out.items()}

def destinations(d):
    # [X,V,1] and [X,V,5]. For each k compare with all other bins, one third of Δe, and 1/2 of Δj_k.
    e=d['e']; j=d['j'][...,:5]; part=d['entryPart'][...,:5]
    mat=j.unsqueeze(-1)-j.unsqueeze(-2)
    # Build only ten unique differences and re-use the upper endpoint for the reverse direction.
    pairs=list(it.combinations(range(5),2))
    delta=torch.stack([mat[...,i,k] for i,k in pairs],-1)
    scores=summary(torch.cat([e,j-e/3,part-.5*j,delta],-1))
    above=scores[...,1:6,1]>0
    for z,(i,k) in enumerate(pairs):
        above[...,i]&=scores[...,11+z,1]>0; above[...,k]&=scores[...,11+z,2]<0
    return scores,above,scores[...,6:11,1]>0

def controls():
    # Planted arithmetic examples, never presented as model outcomes.
    a=torch.zeros((SIZE,2,1,1,12),dtype=D); a[...,1]=.04; a[...,7:]=torch.tensor([.1,.05,.15,.55,.15],dtype=D)
    b=a.clone(); b[...,1]=.09
    c=a.clone(); c[...,7]+=.05; c[...,10]-=.05
    g=aggregate(a)
    for name,t in [('equal',a),('entry',b),('continuation',c)]:
        d=contrast(aggregate(t),g); raw,win,route=destinations(d)
        ok=bool(raw[0,0,1]>0 and win[0,3] and route[0,3]); eq=equivalent(summary(d['q']))
        assert ok==(name=='entry') and eq==(name!='continuation')
        assert (d['entryPart'] if name=='continuation' else d['followPart']).abs().max()<1e-12
        print('PASS arithmetic plant',name,'L rule',ok,'equivalence',eq)

def unrelated(data):
    trios=list(it.combinations(range(4,16),3)); passed=torch.ones(len(trios),dtype=torch.bool)
    for z,mode in enumerate(MODE[:2]):
        h=data[z,:,:,:,0,1].mean(1)
        contrast_mat=torch.zeros((16,len(trios)),dtype=D)
        for i,tr in enumerate(trios):
            rest=[k for k in G['C'] if k not in tr]
            contrast_mat[list(tr),i]=1/3; contrast_mat[rest,i]=-1/len(rest)
        t=summary(h@contrast_mat); passed &= t[:,1]>.02
        print('control-only trios',mode,'vs residual C lower>.02',int((t[:,1]>.02).sum()),'of',len(trios),'largest',ci(t[t[:,0].argmax()]))
    print('unrelated trios clearing entry on both',f'{int(passed.sum())}/{len(trios)}',*[''.join(M[j] for j in trios[k]) for k in passed.nonzero().flatten().tolist()])

def detail(mode,cols,names):
    print('\nARMS',mode,'percent. V slot P(V|XSm) P(的|XSmV) P(V的|XSm) | j H P T L O | supplied q H P T L O | immediate after V without added 的 H P T L O')
    print('extensions order',' '.join(names[5:]))
    for tag,h in cols.items():
        z={k:u.mean((0,1)) for k,u in h.items()}
        for i,v in enumerate(V):
            print('arm',mode,v,tag,pct(z['pv'][i]),pct(z['e'][i]),pct(z['ve'][i]),'|',line(z['j'][i,:5]),'|',line(z['q'][i,:5]),'|',line(z['pre'][i]))
            if tag in ['N',*REF,*N]:
                for mark in ['j','q']: print('extra',mode,v,tag,mark,line(z[mark][i,5:]))
                print('attained',mode,v,tag,'J/e',line(z['j'][i,:5]/z['e'][i]),'P(V的k|XSm)',line(z['full'][i,:5]))
                for s in range(2):
                    print('subj',mode,S[s],v,tag,'e J Q',pct(h['e'][:,s,i].mean()),line(h['j'][:,s,i,:5].mean(0)),line(h['q'][:,s,i,:5].mean(0)))
        if tag in ['N',*REF,*N]:
            print('other8',mode,tag,'e J Q',pct(z['e'][1:].mean()),line(z['j'][1:,:5].mean(0)),line(z['q'][1:,:5].mean(0)))
    h=cols['N']; hard=summary(h['q'][...,0].mean(1)-.5)
    for i,v in enumerate(V): print('absolute H vs majority',mode,v,'N qH minus .50 pp',ci(hard[i]),'majority',bool(hard[i,1]>0))

def evaluate(data,ranks,names):
    print('\nBOOT 5000 draws seed 17227, paired whole X within realized strata, 99% percentile marginal intervals. All contrasts below in percentage points (pp), not fractions.')
    controls(); unrelated(data)
    gate1=(ranks['stock','C','想']==1 and ranks['stock','B','想']!=1)
    gate3=True; lift={}; lead={}; qualified={}; isolated={}
    for a,mode in enumerate(MODE):
        z=data[a]
        cols={k:aggregate(z[:,:,group(k)]) for k in ['N',*REF,*M[1:]]}
        detail(mode,cols,names)
        print('\nCOMPARISONS N minus ref; also individual markers. All signed amounts are pp. Δe, ΔJ, ΔQ, entryPart, followPart, Δpre and Δfull.')
        for ref in REF:
            h=cols['N']; r=cols[ref]; d=contrast(h,r)
            # Independent check on the two-way expansion, without factoring any marker averages in this contrast.
            ex=torch.zeros_like(d['entryPart'])
            for u,v in it.product(N,group(ref)):
                A=cols[u]; Y=cols[M[v] or 'blank']
                ex+=((A['e']-Y['e'])*(A['q']+Y['q'])*.5).mean(1)/(3*len(group(ref)))
            assert (ex-d['entryPart']).abs().max()<1e-12
            dd={k:t.mean(0) for k,t in d.items()}
            scores,win,route=destinations(d)
            eci=scores[:,0]; lift[mode,ref]=eci[:,1]
            lead[mode,ref]=win & (eci[:,1:2]>0)
            qualified[mode,ref]=win & route & (eci[:,1:2]>.005)
            qci=summary(d['q'][...,:5]); jci=summary(d['j'][...,:5]); pci=summary(d['pre'])
            qok=equivalent(qci[0]); dest=bool(lead[mode,ref][0,3] and route[0,3])
            if a<2 and ref in ['C','B']: gate3=gate3 and qok
            if a<2 and ref=='C': gate1=gate1 and bool(eci[0,1]>.02)
            print('G2-G3 local',mode,ref,'L_destination_with_entry',dest,'Q all within ±.03',qok)
            lead[mode,ref,'G2']=dest
            for k,v in enumerate(V):
                key=(mode,v,ref)
                ratio=h['e'][...,k,0].mean()/r['e'][...,k,0].mean()
                print('Δe',*key,ci(eci[k]),'ratio=%.4f'%ratio,'Qwithin',equivalent(qci[k]),'preWithin',equivalent(pci[k]),
                      'destinations',','.join(LABEL[i] for i in range(5) if lead[mode,ref][k,i]) or 'none',
                      'entry-over-half',','.join(LABEL[i] for i in range(5) if route[k,i]) or 'none')
                for label,bounds in [('J',jci),('Q',qci),('pre',pci)]: print('Δ'+label,*key,*[f'{c}={ci(bounds[k,t])}' for t,c in enumerate(LABEL)])
                print('parts',*key,'entry',shifts(dd['entryPart'][k,:5]),'follow',shifts(dd['followPart'][k,:5]),'Δfull',shifts(dd['full'][k,:5]))
                print('decision margins',*key,'L−Δe/3',ci(scores[k,4]),'entryL−ΔjL/2',ci(scores[k,9]))
                if eci[k,1]>.005:
                    print('gain fractions',*key,*[c+'='+pct(dd['j'][k,l]/dd['e'][k]) for l,c in enumerate(LABEL)])
                if jci[k,3,1]>.001: print('entry share of L',*key,pct(dd['entryPart'][k,3]/dd['j'][k,3]))
                for col in ('j','q'): print('Δextra',*key,col,shifts(dd[col][k,5:]))
            for col in ['entryPart','followPart','q','j','full']:
                b=summary(d[col][:,0]); print('details',mode,'想',ref,col,*[f'{word}={ci(b[t])}' for t,word in enumerate(names)])
            interaction=torch.cat([d['e'],d['j'][...,3:4]],-1)
            intervals=summary(interaction[:,0:1]-torch.cat((interaction[:,1:],interaction[:,1:].mean(1,keepdim=True)),1))
            isolated[mode,ref]=bool((intervals[:-1,:,1]>.005).all())
            for k,v in enumerate([*V[1:],'other8']):
                print('interaction',mode,ref,'想 minus',v,'entry',ci(intervals[k,0]),'J_L',ci(intervals[k,1]))
            for mark in N:
                one=contrast(cols[mark],r)
                for k,v in enumerate(V):
                    print('individual',mode,v,mark,'vs',ref,'e J Q',pp(one['e'][:,k].mean()),shifts(one['j'][:,k,:5].mean(0)),shifts(one['q'][:,k,:5].mean(0)))
                print('individual interval',mode,'想',mark,ref,'Δe',ci(summary(one['e'][:,0,0])),
                      'J_L',ci(summary(one['j'][:,0,3])),'Q_L',ci(summary(one['q'][:,0,3])))
        log('analyses done',mode)
    gate2=all(lead[mode,'C','G2'] for mode in MODE[:2]); gate4=False
    print('\nTRANSFER other verbs: require same verb to pass both readouts; counts are not probabilities.')
    for ref in REF:
        def which(z): return ''.join(v for v,yes in zip(V[1:],z) if yes) or 'none'
        entry=(lift['stock',ref][1:]>.005)&(lift['off',ref][1:]>.005)
        print('both',ref,'entry>.005',f'{int(entry.sum())}/8',which(entry))
        for i,c in enumerate(LABEL):
            z=entry & lead['stock',ref][1:,i] & lead['off',ref][1:,i]
            q=qualified['stock',ref][1:,i] & qualified['off',ref][1:,i]
            print('both',ref,c,'plurality and >third',f'{int(z.sum())}/8',which(z),'including entry part >half',f'{int(q.sum())}/8',which(q))
            if c=='L':
                print('strict isolation',ref,isolated['stock',ref] and isolated['off',ref] and not q.any().item())
                if ref=='C': gate4=bool(q.sum()>=5)
    gates=[gate1,gate2,gate3,gate4]; n=sum(gates); verdict='SUPPORTED' if n==4 else 'PARTIALLY SUPPORTED' if n else 'REFUTED'
    print('G1 lead (stock rank 1 C not B; Δe>.02 both), G2 L, G3 supplied Q within ±3 pp, G4 L transfer ≥5/8')
    print('D172 REGISTERED',gates,f'{n}/4',verdict)
    print('PASS row sums, category partition, joint sums and paired product decomposition including explicit cross-products.')

@torch.inference_mode()
def main():
    global BOOT
    print('D172 不想的 | EIM-1 |',datetime.now().astimezone().isoformat())
    before=pins('START'); m=load(threads=1)
    print('torch',torch.__version__,'threads',torch.get_num_threads(),'device',m.embed.device,'nice',os.nice(0),'dtype',m.embed.dtype)
    assert torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==D
    assert m.c['width']==128 and m.c['layers']==m.c['heads']==2 and m.id['＊']==1 and m.id['~']==0 and len(m.vocab)==384
    mask,names=categories(m); xs,poems=audit.source(m,poem); log('backgrounds ready')
    audit.audit(poems); del poems; audit.elicited(m,xs); log('audits complete')
    print('stock = T=1 mixture; off = T=1 vocabulary only; cool = T=0.85 mixture, id 1 blocked throughout')
    data,total,dists=collect(m,xs,mask,names); log('model scoring complete')
    save(data,names); log('cells saved')
    ranks=tally_tv(m,dists,total); BOOT=resampler(); evaluate(data,ranks,names)
    Path('poem.txt').write_text(poem(m,20261227))
    print('separate ritual poem 20261227, 80 draws at 0.85')
    for path in ['panel.jsonl','audit.tsv','after.tsv','elicited.jsonl','cells.tsv.gz','poem.txt']: print('output',path,sha(path))
    assert pins('END')==before
    log('PASS pinned inputs and weights unchanged; complete')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8',buffering=1) as f, redirect_stdout(f): main()
