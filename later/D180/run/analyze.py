"""D180. Run in this directory with the campaign dpy analyze.py wrapper.
Full-page raw scores use daughter.py itself. Incremental generation adapted from
D115's cache design; no old samples or score tables are used.
"""
import sys
sys.dont_write_bytecode = True
import os, math, time, json, hashlib, gzip, traceback
from datetime import datetime
from pathlib import Path
from collections import defaultdict
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd()
sys.path.insert(0, str(HERE.parents[1] / 'tools'))
from common import load, WDIR, Daughter
from daughter import rms_norm

STOCK = Path(WDIR)/'model.safetensors'
SHA = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
PLAN = '8d9445e389b6e289125cad30b5ec7e39d6ea6303950e92101d4f2910fc23caef'
N, START, T, V, BATCH, BLOCK = 800, 180115001, 80, 384, 32, 16
BOOT, BS, TOL = 4000, 18027115, 1e-9
DT = torch.float64
TEMPS = (.85, .50)
BT = (0,1)
T0 = time.monotonic()
out = open('output.txt', 'w', encoding='utf-8', buffering=1)
errors = defaultdict(float)
control = {}

def log(*v,show=False):
    print(*v,file=out,flush=True)
    if show: print(*v,flush=True)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now(): return datetime.now().astimezone().isoformat(timespec='seconds')
def elapsed(): return f'{time.monotonic()-T0:.1f}s'

def gate(cond,msg):
    if not cond: raise RuntimeError(msg)

def close(key, x):
    err=float(x.abs().max())
    gate(err < TOL,f'{key}: max error {err}')
    errors[key] = max(errors[key],err)

def pin(stage):
    w,plan,code=map(sha,(STOCK, 'PREREG.md', __file__))
    log(stage,now(),'weights sha256',w,'PREREG sha256',plan,'analyze sha256',code,show=True)
    gate(w==SHA and plan==PLAN, 'wrong weights or plan')
    return code

class NoSlots(Daughter):
    def _scores(self,x,name,index):
        if name=='pointer':
            b,n,_=x.shape
            return x.new_full((b,n,n), -torch.inf)
        return super()._scores(x,name,index)

def variants(model):
    args={'config':model.c,'vocab':model.vocab}
    result={'base':(NoSlots(model.W,args),model)}
    for cut,keys in [('D',('descriptors',)),('C',('bias',)),('S',('input.word','output.word'))]:
        w={name:x.clone() for name,x in model.W.items()}
        for name in keys: w[name].zero_()
        pair=NoSlots(w,args),Daughter(w,args)
        for v in pair:
            gate(set(keys)=={k for k,x in model.W.items() if not torch.equal(v.W[k],x)},'cut target')
            gate(all(v.W[k].data_ptr()!=x.data_ptr() for k,x in model.W.items()),'stock alias')
            gate(all(not v.W[k].count_nonzero() for k in keys),'cut incomplete')
        log('isolated memory cut',cut,*keys)
        result[cut]=pair
    return result

def draw_weights(lp,temp):
    # New tensor: blocking the unknown must never modify the intact raw read.
    x=lp/temp
    x[...,1]=-torch.inf
    return x.softmax(-1)

def streams(first,n):
    return [torch.Generator().manual_seed(first+i) for i in range(n)]

def sample(q,rng):
    return torch.cat([torch.multinomial(row,1,generator=g) for row,g in zip(q.unbind(0),rng)])

def write(model,w,h,first):
    """Incremental writer; delayed key half stored one step in advance."""
    W=model.W; dim=model.c['width']; half=dim//2
    ids=torch.zeros((BATCH,T+1),dtype=torch.long)
    logs=torch.empty((BATCH,T,V),dtype=DT)
    rng=streams(first,BATCH); K={}; A={}
    def slot(u,name,p,t):
        if t==0:
            K[name]=u.new_zeros((BATCH,T+1,dim))
            if p!=2: A[name]=u.new_empty((BATCH,T,dim))
        k=F.linear(u,W[name+'.k']); q=F.linear(u,W[name+'.q'])
        bank=K[name]; bank[:,t,half:]=k[:,half:]; bank[:,t+1,:half]=k[:,:half]
        score=(q.unsqueeze(1)@bank[:,:t+1].transpose(1,2)).squeeze(1)/math.sqrt(dim)
        score=score+W[f'position.{p}'][t,:t+1]
        if p==2: return score
        av=A[name]; av[:,t]=F.linear(u,W[name+'.v'])
        return F.linear((score.softmax(-1).unsqueeze(1)@av[:,:t+1]).squeeze(1),W[name+'.o'])
    for t in range(T):
        x=model.embed[ids[:,t]]
        for l in BT:
            name=f'layers.{l}.'; u=rms_norm(x)
            x=x+(slot(u,name+'heads.0',0,t)+slot(u,name+'heads.1',1,t))
            x=x+F.linear(F.linear(rms_norm(x),W[name+'first']).relu(),W[name+'second'])
        u=rms_norm(x); logits=F.linear(u,model.unembed)+W['bias'][t]
        if w:
            joint=torch.cat((logits,slot(u,'pointer',2,t)),dim=1).softmax(-1)
            p=joint[:,:V].clone().scatter_add_(1,ids[:,:t+1],joint[:,V:])
        else:
            p=logits.softmax(-1)
        logs[:,t]=p.log()
        ids[:,t+1]=sample(draw_weights(logs[:,t],TEMPS[h]),rng)
    gate(not ids[:,0].any() and not (ids==1).any(),'prompt or mask')
    return ids,logs

# Candidate columns: indicator shares (fractions), signed raw deletion costs
# (nats), and paired R0 -> R1 winner changes for identical prefix and target.
BASE = [k+str(r) for r in BT for k in ('D','C','S','none','tie','hD','hC','hS')] + ['CD','DC']
FUN = ['scD','CD','DC','net','scGap','D0','D1']
PARTS = ['mass','within','first','massAt0','withinAt1','firstAt1','massAt1','withinAt0','firstAt0']
QCOLS = BASE+['repeat']+[f'{a}.{b}' for a in FUN for b in ('rep','new','a','b')]
SCOLS = [f'{a}.{b}' for a in FUN for b in PARTS]
COLS = {(t,q):QCOLS for t in BT for q in BT}
COLS.update({(t,'split'):SCOLS for t in BT}); COLS['emit','-']=BASE+['repeat']

def decisions(d,c,s):
    # D115 ordering, including the nonpositive maximum case first.
    dic=(d>0)&((d-torch.maximum(c,s))>TOL)
    cen=(c>0)&((c-torch.maximum(d,s))>TOL)
    own=(s>0)&((s-torch.maximum(d,c))>TOL)
    none=(d<=0)&(c<=0)&(s<=0)
    tie=~(dic|cen|own|none)
    return [dic,cen,own,none,tie,d,c,s]

def raw(models,x,seen,trace):
    reads={}
    for name,pair in models.items():
        scores=[]
        for r,m in enumerate(pair):
            cache={}
            lp=m.forward(x,cache=cache)
            close('rawMass',lp.exp().sum(-1)-1)
            if r==0:
                gate(not cache['copy'].count_nonzero(),'off copy slot')
            else:
                copied=torch.zeros_like(lp).scatter_add_(2,x[:,None,:].expand(-1,T,-1),cache['copy'])
                gate(torch.equal(copied>0,seen),'on copy support differs from prefix')
                # Joint = copy plus the renormalized vocabulary times the remaining mass.
                close('rawMixture',lp.exp()-copied-(1-cache['copy'].sum(-1,keepdim=True))*scores[0].exp())
            if trace:
                for n in (1,7,43,79):
                    close('prefixVsPage',lp[:2,n-1]-m.forward(x[:2,:n])[:,-1])
            scores.append(lp)
        reads[name]=scores
    z=[]
    for r in BT:
        hurt=[reads['base'][r]-reads[k][r] for k in 'DCS']
        planes=decisions(*hurt)
        z.extend(planes)
    z.extend([z[1]&z[8],z[0]&z[9]])
    cube=torch.stack(z,-1)
    for off in (0,8): close('partition',cube[...,off:off+5].sum(-1)-1)
    return reads['base'],cube

def funcs(x):
    # x (...,len(BASE)), possibly after conditional averaging
    d0,c0,d1,c1,cd,dc=[x[...,j] for j in (0,1,8,9,16,17)]
    return torch.stack([d1-d0,cd,dc,cd-dc,d1-c1-d0+c0,d0,d1],-1)

def decompose(v0,v1):
    # a,b are conditional means PER PREFIX; r,s are actual sums of weights
    # over repeats and firsts. Use both explicitly for numerical stability.
    f0,r0,s0,a0,b0=v0; f1,r1,s1,a1,b1=v1
    dr=r1-r0; da=a1-a0; db=b1-b0
    m0=dr*(a0-b0); m1=dr*(a1-b1)
    w0=r0*da; w1=r1*da; u0=s0*db; u1=s1*db
    close('splitMassFirst',m0+w1+u1-(f1-f0))
    close('splitMassLast',m1+w0+u0-(f1-f0))
    parts=[(m0+m1)/2,(w0+w1)/2,(u0+u1)/2,m0,w1,u1,m1,w0,u0]
    close('splitMidpoint',sum(parts[:3])-(f1-f0))
    close('firstConditional',db)
    close('scDvsSeparate',parts[0][...,0]-parts[0][...,6]+parts[0][...,5])
    return torch.stack(parts,dim=-1).flatten(-2)

def block_stats(models,ids,writer_lp,w,h,first,trace):
    x=ids[:,:-1]; y=ids[:,1:]; size=len(x)
    marks=torch.zeros((size,T,V),dtype=torch.int32).scatter_(2,x.unsqueeze(-1),1)
    seen=marks.cumsum(1,dtype=torch.int32)>0
    lps,cube=raw(models,x,seen,trace)
    close('incrementalVsForward',writer_lp-lps[w])
    actual=cube.gather(2,y[...,None,None].expand(-1,-1,1,len(BASE))).squeeze(2)
    actual=torch.cat([actual,seen.gather(2,y[...,None])],-1)
    rows={('emit','-'):actual.mean(1)}
    for t,temp in enumerate(TEMPS):
        # Intact lp from each setting is the ONLY source of weights. All readouts
        # (R0,R1 and transitions) are columns multiplied by the same probabilities.
        qp=[]; groups=[]
        for q in BT:
            probs=draw_weights(lps[q],temp)
            close('drawMass',probs.sum(-1)-1)
            gate(not probs[...,1].count_nonzero(),'masked candidate got weight')
            if trace:
                alt=lps[q][:2].exp().pow(1/temp); alt[...,1]=0; alt=alt/alt.sum(-1,keepdim=True)
                close('powerVsSoftmax',probs[:2]-alt)
            if t==h and w==q:
                rng=streams(first,size)
                check=torch.stack([sample(probs[:,j],rng) for j in range(T)],dim=1)
                gate(torch.equal(check,y),'causal seed replay')
            rep=probs*seen; new=probs*(~seen)
            qp.extend([rep,new]); groups.append((rep.sum(-1,keepdim=True),new.sum(-1,keepdim=True)))
        weights=torch.stack(qp,dim=2)
        products=weights@cube
        # Check cancellation of all first-candidate conditional weights, not only outcomes.
        gate(all((z>0).all() for g in groups for z in g),'empty conditional support')
        close('firstWeightConditional',qp[1]/groups[0][1]-qp[3]/groups[1][1])
        close('massMonotoneViolation',(groups[0][0]-groups[1][0]).clamp_min(0))
        cells=[]
        for q in BT:
            rep=products[:,:,2*q]; new=products[:,:,2*q+1]; means=rep+new
            r,s=groups[q]
            fr=funcs(rep); fn=funcs(new); a=fr/r; b=fn/s
            f=funcs(means)
            close('byStatus',fr+fn-f)
            close('statusRecompose',r*a+s*b-f)
            cells.append((f,r,s,a,b))
            values=torch.cat([means,r,torch.stack([fr,fn,a,b],dim=-1).flatten(-2)],dim=-1)
            if (t,q) not in control: control[t,q]=values[0,0].clone()
            close('identicalPrompt',values[:,0]-control[t,q])
            rows[t,q]=values.mean(1)
        rows[t,'split']=decompose(*cells).mean(1)
    gate(set(rows)==set(COLS),'missing rows')
    return rows

def panel(models):
    results={}; pages=[]
    for w in (1,0):
        for h in BT:
            stats=defaultdict(list); reference=models['base'][w]
            for skip in range(0,N,BATCH):
                first=START+skip
                ids,lp=write(models['base'][1],w,h,first)
                if skip==0:
                    for i in (0,1):
                        gate(reference.generate('~',T,TEMPS[h],first+i)==reference.decode(ids[i].tolist()),'generate check')
                for i,row in enumerate(ids.tolist()):
                    text=reference.decode(row)
                    gate(reference.encode(text)==row,'roundtrip')
                    pages.append(json.dumps([first+i,w,h,text],ensure_ascii=False)+'\n')
                for a in range(0,BATCH,BLOCK):
                    rows=block_stats(models,ids[a:a+BLOCK],lp[a:a+BLOCK],w,h,first+a,first+a==START)
                    for key,v in rows.items(): stats[key].append(v)
                if (skip+BATCH)%320==0: print('progress W',w,'h',h,'N',skip+BATCH,elapsed(),flush=True)
            for key,cols in COLS.items():
                v=torch.cat(stats[key]); gate(v.shape==(N,len(cols)) and torch.isfinite(v).all(),'shape')
                for j,name in enumerate(cols): results[w,h,*key,name]=v[:,j].clone()
            log(f'W{w} h{h} generate 2/2 exact, full causal seed replay {N*T}/{N*T}, N={N} complete',elapsed(),show=True)
    payload=''.join(pages).encode()
    Path('pages.jsonl.gz').write_bytes(gzip.compress(payload,mtime=0))
    log('pages.jsonl.gz [seed,W,h,text]',len(pages),'uncompressed sha256',hashlib.sha256(payload).hexdigest())
    return results

def save(results):
    keys=list(results)
    values=torch.stack(list(results.values()),dim=-1)
    header=['seed']+[':'.join(map(str,key)) for key in keys]
    gate(len(set(header))==len(header),'duplicate columns')
    with open('seeds.tsv.gz','wb') as rawfile, gzip.GzipFile(fileobj=rawfile,mode='wb',mtime=0) as file:
        file.write(('\t'.join(header)+'\n').encode())
        for i,row in enumerate(values.tolist()):
            file.write((str(START+i)+'\t'+'\t'.join(map(repr,row))+'\n').encode())
    log('seeds.tsv.gz W:h:t:Q:metric; emit:- for observed, t:split for decomposition. Stored unscaled fractions, nats. Rows/fields',*values.shape,'sha256',sha('seeds.tsv.gz'))
    gen=torch.Generator().manual_seed(BS)
    samples=torch.randint(N,(BOOT,N),generator=gen)
    counts=torch.zeros((BOOT,N),dtype=DT).scatter_add_(1,samples,torch.ones_like(samples,dtype=DT))
    close('resampleSize',counts.sum(1)-N)
    # Index zero is the measured mean; remaining rows all use the same resamples.
    allmeans=torch.cat([values.mean(0,keepdim=True),counts@values/N],0)
    return {k:allmeans[:,i] for i,k in enumerate(keys)}

# All report arithmetic is paired, performed before computing intervals. Convert
# fractions to percentage points at display time. H,B,A always cold minus warm,
# score on minus off, nominate on minus off, respectively.
def val(bank,w,h,t,q,key):
    get=lambda k: bank[w,h,t,q,k]
    if key in ('scD','scC','scS','schD','schC','schS'):
        return get(key[2:]+'1')-get(key[2:]+'0')
    if key=='scGap': return get('D1')-get('C1')-get('D0')+get('C0')
    if key=='net': return get('CD')-get('DC')
    if key=='other': return get('D1')-get('D0')-get('CD')+get('DC')
    if key in ('gap0','gap1'): return get('D'+key[-1])-get('C'+key[-1])
    return get(key)

def hist(bank,w,t,q,key): return val(bank,w,1,t,q,key)-val(bank,w,0,t,q,key)
def amp(bank,w,t,key): return hist(bank,w,t,1,key)-hist(bank,w,t,0,key)
def factor(k): return 1 if k.startswith(('h','sch')) else 100

def bounds(x):
    lo,hi=torch.quantile(x[1:],x.new_tensor([.025,.975])).tolist()
    return float(x[0]),lo,hi

def ci(x,s=100):
    m,lo,hi=bounds(x*s)
    return f'{m:+.4f} [{lo:+.4f}, {hi:+.4f}]'

def pair(a,b,s=100):
    return f'{float(a[0])*s:.4f} -> {float(b[0])*s:.4f}'

def lo(x): return bounds(100*x)[1]
def describe(x):
    _,l,u=bounds(100*x)
    if l>3: return 'positive-material'
    if u< -3: return 'negative-material'
    if l> -3 and u<3: return 'inside +/-3'
    return 'uncertain vs +/-3'

def report(data,bank):
    log('\nD180 RESULTS. W writer, h history (0=0.85 warm,1=0.50 cold); t next draw; Q nominator; R scorer. Switches 1 copy, 0 vocabulary only.')
    log('Win shares, repeat mass and transitions in %, differences pp. hD/hC/hS and sch* costs in nats. gap=D-C. CD=C->D on R0->R1; DC=reverse, net=CD-DC. other=scD-net.')
    log('H=cold-warm at fixed t; sc=R1-R0; B=H(scD); A=B(Q1)-B(Q0). Flows are unconditional. W contrasts W1-W0. Intervals marginal 95% percentile, paired seeds, resamples',BOOT,'seed',BS)
    log('Normal planning MDE pp at 80% power two-sided 5%, SD 20 pp, N',N,'=',f'{(1.96+.84)*20/math.sqrt(N):.4f}')
    for w in (1,0):
        for t in (1,0):
            lab=f'W{w} t={TEMPS[t]:.2f}'
            for q in (1,0):
                tag=f'{lab} Q{q}'
                def v(h,k): return val(bank,w,h,t,q,k)
                def H(k): return hist(bank,w,t,q,k)
                log('\nCELLS',tag,'warm h -> cold h; paired H [limits]')
                for k in BASE+['net','other','repeat','gap0','gap1','scD','scC','scS','scGap','schD','schC','schS']:
                    log('cell',tag,k,pair(v(0,k),v(1,k),factor(k)),'H',ci(H(k),factor(k)))
                log('contrast',tag,'B',ci(H('scD')),describe(H('scD')),'net',ci(H('net')),'net-B/2',ci(H('net')-H('scD')/2),'CD',ci(H('CD')),'DC',ci(H('DC')))
                for h in BT:
                    log('levels',tag,'h'+str(h), 'C0-D0',ci(-v(h,'gap0')),'C0-S0',ci(v(h,'C0')-v(h,'S0')),'D1-C1',ci(v(h,'gap1')),'D1-S1',ci(v(h,'D1')-v(h,'S1')),'scD',ci(v(h,'scD')),'CD',ci(v(h,'CD')),'DC',ci(v(h,'DC')),'net',ci(v(h,'net')))
                close('HVsB',H('scD')-H('D1')+H('D0'))
                close('flowAccounting',H('scD')-H('net')-H('other'))
                for k in FUN:
                    close('statusVsH',H(k+'.rep')+H(k+'.new')-H(k))
                    log('status',tag,k,'contribution repeat',pair(v(0,k+'.rep'),v(1,k+'.rep')),'H',ci(H(k+'.rep')),'first',pair(v(0,k+'.new'),v(1,k+'.new')),'H',ci(H(k+'.new')),'conditional means per prefix repeat',pair(v(0,k+'.a'),v(1,k+'.a')),'first',pair(v(0,k+'.b'),v(1,k+'.b')))
            log('\nNOMINATION EFFECT Q1-Q0 on H',lab)
            def A(k): return amp(bank,w,t,k)
            for k in ['repeat','D0','D1','C0','C1','scD','scC','scS','scGap','CD','DC','net','other','schD','schC','schS']:
                log('amplify',lab,k,ci(A(k),factor(k)))
            for k in FUN:
                def split(h,key): return bank[w,h,t,'split',k+'.'+key]
                def d(key): return split(1,key)-split(0,key)
                for h in BT:
                    total=val(bank,w,h,t,1,k)-val(bank,w,h,t,0,k)
                    close('perHistorySplit',total-sum(split(h,key) for key in PARTS[:3]))
                    log('prefix-split',lab,k,'h'+str(h),'total',ci(total),*[key+' '+ci(split(h,key)) for key in PARTS[:3]])
                for start in (0,3,6): close('amplificationSplit',A(k)-sum(d(key) for key in PARTS[start:start+3]))
                log('history-split',lab,k,'total',ci(A(k)),*[key+' '+ci(d(key)) for key in PARTS[:3]],'within-mass',ci(d('within')-d('mass')))
                log('order-check',lab,k,*[key+' '+ci(d(key)) for key in PARTS[3:]])
            for k in ['scD','net','scGap','D1','D0']:
                for q in (1,0):
                    x=hist(data,w,t,q,k)*100
                    log('precision',lab,'Q'+str(q),k,'SD %.4f SE %.4f'%(x.std(),x.std()/math.sqrt(N)))
                x=amp(data,w,t,k)*100
                log('precision',lab,'Q1-Q0',k,'SD %.4f SE %.4f'%(x.std(),x.std()/math.sqrt(N)))
    log('\nWRITER AND NOMINATION INTERACTIONS')
    for k in ('D1','D0','scD','scGap','net','schD','schC'):
        s=factor(k)
        for t in (1,0):
            def wd(q): return hist(bank,1,t,q,k)-hist(bank,0,t,q,k)
            log('W1-W0 on H',k,f't={TEMPS[t]:.2f}','Q1',ci(wd(1),s),'Q0',ci(wd(0),s),'Q1-Q0',ci(wd(1)-wd(0),s))
        for w in (1,0):
            def td(q): return hist(bank,w,1,q,k)-hist(bank,w,0,q,k)
            log('tCold-tWarm on H',k,'W'+str(w),'Q1',ci(td(1),s),'Q0',ci(td(0),s),'Q1-Q0',ci(td(1)-td(0),s))
    log('\nOBSERVED DIAGONAL: realized draws, and expected given W=Q and t=h. Changes here include BOTH cooling history AND next draw. R=W native, other R rescores identical realized targets.')
    for w in (0,1):
        for k in BASE+['gap0','gap1','repeat','scD','net','other','scGap','schD','schC','schS']:
            s=factor(k)
            a,b=[val(bank,w,h,'emit','-',k) for h in BT]
            e,f=[val(bank,w,h,h,w,k) for h in BT]
            log('diagonal W'+str(w),k,'actual',pair(a,b,s),'change',ci(b-a,s),'expected',pair(e,f,s),'change',ci(f-e,s),'residual change',ci(b-a-f+e,s))
        for h in BT:
            def obs(k): return val(bank,w,h,'emit','-',k)
            log('realized leads W'+str(w),'h'+str(h),'C0-D0',ci(-obs('gap0')),'C0-S0',ci(obs('C0')-obs('S0')),'D1-C1',ci(obs('gap1')),'D1-S1',ci(obs('D1')-obs('S1')),'scD',ci(obs('scD')),'net',ci(obs('net')))
    log('\nD180 DECISIONS; both writers required. t=0.50, lower limits, material bar +3 pp.')
    passes=[]; controls=[]
    for w in (1,0):
        b=hist(bank,w,1,0,'scD'); ref=hist(bank,w,1,1,'scD'); a=ref-b
        fd=hist(bank,w,1,0,'net')
        def cold(k): return val(bank,w,1,1,0,k)
        def change(key): return bank[w,1,1,'split','scD.'+key]-bank[w,0,1,'split','scD.'+key]
        mass=change('mass'); within=change('within')
        leads=[-cold('gap0'),cold('C0')-cold('S0'),cold('gap1'),cold('D1')-cold('S1')]
        rank=all(lo(v)>0 for v in leads); flow=lo(fd)>0 and lo(fd-b/2)>0
        checks=[lo(b)>3,rank and flow,lo(a)>3,lo(within)>0 and lo(within-mass)>0 and lo(a)>0]
        controls.append(lo(ref)>3); passes.append(checks)
        log('W'+str(w),'positive-control B(Q1)',ci(ref),controls[-1],'B(Q0)',ci(b),describe(b),'rank',rank,'flow',flow,'F history',ci(fd),'F-B/2',ci(fd-b/2),show=True)
        log('W'+str(w),'A',ci(a),describe(a),'mass',ci(mass),'within',ci(within),'within-mass',ci(within-mass),'P1 P2 P3 P4',checks,show=True)
    votes=[all(pair) for pair in zip(*passes)]; n=sum(votes)
    result='SUPPORTED' if n==4 else 'REFUTED' if n==0 else 'PARTIALLY SUPPORTED'
    log('positive-control',all(controls),'votes',votes,show=True)
    return f'D180 {result} {n}/4'+('' if all(controls) else ' NON-REPRODUCTION FLAG')

@torch.inference_mode()
def main():
    code=pin('start')
    log('D180 follow-up to D115. Stock source sha256',sha(Path(WDIR).parents[1]/'daughter.py'),'config',sha(Path(WDIR)/'config.json'))
    m=load(threads=1)
    gate(m.embed.dtype==DT and m.embed.device.type=='cpu' and torch.get_num_threads()==1 and os.nice(0)>=15,'compute settings')
    gate((m.c['layers'],m.c['heads'],m.c['vocab'])==(2,2,V) and m.c['period']>=T and m.id['~']==0 and m.id['＊']==1,'config')
    log('torch',torch.__version__,'threads',torch.get_num_threads(),'nice',os.nice(0),'device',m.embed.device,'dtype',m.embed.dtype)
    log('N',N,'paired seeds',START,'to',START+N-1,'~ plus',T,'characters,',V,'candidates, h and t: warm 0.85 cold 0.50, mask id 1. Per arm',T*N,'total',4*T*N,'histories',4*N)
    data=panel(variants(m)); log('Model panel complete',elapsed(),show=True)
    bank=save(data)
    verdict=report(data,bank)
    log('\nACCOUNTING maximum absolute errors (<1e-9 unscaled)')
    for k,v in sorted(errors.items()): log(k,'%.9g'%v)
    log('No id 1 emitted; support/mask checks passed; generate direct',4*2,'of',4*2,'causal seed replay',4*T*N,'of',4*T*N,'all steps; accounting PASS')
    poem=m.generate('~',T,.85,20261227)
    Path('poem.txt').write_text(poem+'\n',encoding='utf8')
    log('Separate ritual: stock ~ warm 0.85 seed 20261227',json.dumps(poem,ensure_ascii=False))
    ref=load(threads=1)
    gate(all(torch.equal(v,ref.W[k]) for k,v in m.W.items()) and torch.equal(m.embed,ref.embed) and torch.equal(m.unembed,ref.unembed),'stock changed')
    log('stock tensor equality PASS',len(ref.W),'of',len(ref.W),'plus embed/unembed')
    gate(pin('end')==code,'script changed')
    log('PASS',verdict,elapsed(),show=True)

if __name__=='__main__':
    try: main()
    except BaseException:
        traceback.print_exc(file=out)
        log('INTERRUPTED',now(),sha(STOCK),sha('PREREG.md'),show=True)
        raise
