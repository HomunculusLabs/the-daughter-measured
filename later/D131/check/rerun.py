"""Rebuild D131 independently. No execution/import of D131 files.
Run in 20261227-burn-D131-v with campaign dpy rerun.py. CPU double.
"""
import sys
sys.dont_write_bytecode = True
import csv, gzip, hashlib, json, math, random, os, time
from collections import defaultdict,Counter
from pathlib import Path
from itertools import product, permutations, groupby
from operator import itemgetter
from contextlib import redirect_stdout
import torch as t
sys.path.insert(0,str(Path.cwd().parents[1]))
from tools.common import load, WDIR

t.set_num_interop_threads(1)
t.set_default_dtype(t.float64)
base=Path('../20261227-burn-D131')
wt=Path(WDIR)/'model.safetensors'
old=base.joinpath('output.txt').read_text()
start=time.monotonic()
def dig(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tsv(k):
    with (base/(k+'.tsv')).open() as f:return list(csv.DictReader(f,delimiter='\t'))
def stamp(*q):print('%.1fs'%(time.monotonic()-start),*q,flush=True)
def norm(x):return x/(1e-6+x.square().sum(-1,keepdim=True)/128).sqrt()
err=defaultdict(float);ncheck=Counter()
def same(what,a,b,tol=1e-8):
    d=t.as_tensor(a)-t.as_tensor(b); e=float(d.abs().amax()); assert e<=tol,(what,d.shape,e,t.where(d.abs()==e))
    err[what]=max(e,err[what]);ncheck[what]+=d.numel()
X='我你妳吾汝君';TG='愛疼給';CT='月來唱';C=TG+CT
corpora=[('D83',Path('../20261225-burn-D83/stock.jsonl'),83000001,2048),('D53',Path('../20261225-wave7-D53/poems.jsonl.gz'),53000001,290000),('D26-repl',Path('../20261225-burn-D26-repl/fresh.jsonl.gz'),1726030001,20000)]
def readstock(i):
    nm,p,first,n=corpora[i];h=dig(p);assert 'GATE start '+nm+' sha256 '+h in old
    valid=set(m.vocab)-{'＊'}
    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:
        for j,line in enumerate(f):
            z=json.loads(line); assert len(z)==81 and z[0]=='~' and valid.issuperset(z)
            if j in (0,n//2,n-1,n//3):assert m.generate('~',80,temperature=.85,seed=first+j)==z
            yield first+j,z
    assert j+1==n; stamp(nm,'stock pin',h,'records',n,'generate 4/4')

def frame_selection():
    # Plain index scan, no regex; treating room for a reply as mandatory.
    pool=defaultdict(list); byword=defaultdict(list)
    for seed,p in readstock(1):
        for j,c in enumerate(p[:-2]):
            if c not in X:continue
            b=int(p[j+1]=='也'); q=p[j+1+b]
            if q not in C or j+2+b>=len(p):continue
            pool[b,q].append((seed,p[:j],c))
            if q in TG:byword[b,c].append((seed,p[:j],q))
            break
    sel={};taken=set();rng=random.Random(13127)
    for b,c in product((0,1),C):
        allr=pool[b,c]; a=rng.sample(allr,min(160,len(allr)));sel['native',b,c]=a
        taken.update(r[0] for r in a)
        def hist(r):
            cnt=Counter(v[2] for v in r);return ' '.join(f'{k}:{cnt[k]}' for k in X)
        s=f'NATIVE census {"也"*b}{c} {len(allr)} {hist(allr)} sample {len(a)} {hist(a)}'
        assert s in old;print(s)
    supp=[]
    for b,x in product((0,1),X):
        supp.extend((seed,p,x,b,c) for seed,p,c in [r for r in byword[b,x] if r[0] not in taken][:64])
    assert len({x[0] for x in supp})==len(supp) and not {x[0] for x in supp}&taken
    extras=defaultdict(list)
    for j,(seed,text) in enumerate(readstock(2)):
        if j<256:
            extras['planted'].append((seed,text[:1+(37*j+13)%78],'-')); continue
        sign=sum(reg[ch] for ch in text[:17] if ch not in X)
        if sign:
            k='old' if sign==1 or sign>0 else 'modern'
            if len(extras[k])<64:extras[k].append((seed,text[:17],'-'))
        if not set(X)&set(text[:13]) and len(extras['clean'])<64:extras['clean'].append((seed,text[:13],'-'))
    for k,rows in extras.items():
        assert len(rows)==(256 if k=='planted' else 64)
        for b,c in product((0,1),C if k=='planted' else TG):sel[k,b,c]=rows
    frames=tsv('frames');blocks=defaultdict(list);jobs=[]
    for r in frames:blocks[r['source'],int(r['bridge']),r['cue']].append(r)
    assert set(sel)==set(blocks)
    for (src,b,c),rows in sel.items():
        ref=blocks[src,b,c];assert len(ref)==len(rows)
        for i,(seed,p,x) in enumerate(rows):
            r=ref[i]; assert (int(r['seed']),json.loads(r['history_json']),r['original'],int(r['subject_index']))==(seed,p,x,len(p))
            jobs.append((i<48 and src in ('planted','native'),len(p)+b,p,x,b,c,r))
    native=tsv('native');assert len(native)==len(supp)
    for (seed,p,x,b,c),r in zip(supp,native):
        assert (int(r['seed']),int(r['position']),r['original'],int(r['bridge']),r['cue'])==(seed,len(p),x,b,c)
        jobs.append((False,len(p)+b,p,x,b,c,r))
    stamp('Selections MATCH: native selected',len(taken),'all frame-suffixes',len(frames),'unused spelling-stratified',len(supp),'cues',dict(Counter(x[-1] for x in supp)),'汝 across 也',sum(x[2]=='汝' and x[3] for x in supp))
    return jobs

def control_design():
    global reg,pan,other
    reg={ch:int(desc[85,j]>.3)-int(desc[84,j]>.3) for ch,j in m.id.items()}
    count={ch:round(math.exp(float(w['bias'][0,j]-w['bias'].min())))-1 for ch,j in m.id.items()}
    assert sum(count.values())==57330 and (w['bias']==w['bias'][0]).all()
    for ch in X:
        i=m.id[ch];assert (desc[2,i]>.3)==(ch in '我吾') and (desc[3,i]>.3)==(ch in '你妳汝君') and reg[ch]==(-1 if ch in X[:3] else 1)
    legal=[ch for ch in m.vocab if '一'<=ch<='\u9fff' and reg[ch] and ch not in X+C+'也' and max(desc[k,m.id[ch]] for k in (2,3,4,5,73,74))<=.3]
    rng=random.Random(13139);panels=[]
    for j in range(39):
        chosen=[]
        for x in X:
            cand=[c for c in legal if reg[c]==reg[x] and c not in chosen]
            cand.sort(key=lambda c:abs(math.log1p(count[c])-math.log1p(count[x])))
            chosen.append(cand[rng.randrange(4)])
        line=f'control-panel {j} {"".join(chosen)} counts '+ ' '.join(str(count[c]) for c in chosen)
        assert line in old and line in (base/'stop1.log').read_text();panels.append(''.join(chosen))
    other=''.join(sorted(set(''.join(panels))))
    pan=t.tensor([[other.index(ch) for ch in s] for s in panels])
    print('Role/register bits OK; register-matched panel set',len(set(panels)),'pool',len(legal),'used',other,len(other),'max pool census',max(map(count.get,legal)),'我',count['我'],'你',count['你'])

# Vectorized transformer. Batch by exact sequence length. Precompute layer-zero
# vocab-to-vocab half scores. The edge bank below never subtracts an intact
# write: it explicitly omits the designated position and inserts its donor.
heads=[['layers.%d.heads.%d.'%(l,h) for h in range(2)] for l in range(2)]
def projection(x,name):return x@w[name].T
def ff(x,l):
    root='layers.%d.'%l
    return x+projection(projection(norm(x),root+'first').clamp_min(0),root+'second')
def split_att(a,b,n):
    # a is query token sequence; b is normalized KV sequence
    q0,q1=projection(a,n+'q').chunk(2,-1); k0,k1=projection(b,n+'k').chunk(2,-1)
    z=q1@k1.mT;z[...,1:]+=q0@k0[:,:-1].mT
    return z/math.sqrt(128)
def prep():
    global E,U,z0,pre,vo,outbits
    E=w['descriptors'].T@w['input.meaning'].T+w['input.word'].T
    U=w['descriptors'].T@w['output.meaning'].T+w['output.word'].T
    same('stock embed',E,m.embed);same('stock unembed',U,m.unembed)
    z0=norm(E);pre={};vo={}
    for n in heads[0]:
        pre[n]=[(q@k.T)/math.sqrt(128) for q,k in zip(projection(z0,n+'q').chunk(2,-1),projection(z0,n+'k').chunk(2,-1))]
        vo[n]=projection(projection(z0,n+'v'),n+'o')
    outbits=[]
    for region in ('role','sound','rest','own'):
        mask=t.tensor([bit==region for bit in groups])
        block=desc.T[:,mask]@w['output.meaning'][:,mask].T if region!='own' else w['output.word'].T
        outbits.append(block[m.encode(X)])

def entire(ids,slot=None,finish=True):
    N,L=ids.shape;ar=t.arange(N);mask=t.ones((L,L),dtype=t.bool).triu(1)
    x=E[ids].clone();openrow=E[ids[:,-1]].clone();alpha=None
    for j,n in enumerate(heads[0]):
        k0,k1=pre[n]; z=k1[ids[:,:,None],ids[:,None,:]]
        z[:,:,1:]+=k0[ids[:,:,None],ids[:,None,:-1]]
        z+=w[f'position.{j}'][:L,:L];a=z.masked_fill_(mask,-t.inf).softmax(-1)
        v=vo[n][ids];x+=a@v
        if slot is not None:
            if not j:
                alpha=a[ar,-1,slot].clone();a[ar,-1,slot]=0
            openrow+=(a[:, -1:, :]@v).squeeze(1)
    x=ff(x,0);h=norm(x);draft={'prior':h[:,:-1],'removed':openrow,'weight':alpha}
    for j,n in enumerate(heads[1]):
        z=split_att(h,h,n)+w[f'position.{j}'][:L,:L];a=z.masked_fill_(mask,-t.inf).softmax(-1)
        x+=projection(a@projection(h,n+'v'),n+'o')
    y=norm(ff(x,1)); draft['final']=y[:,-1]
    if finish:
        logit=y[:,-1]@U.T+w['bias'][L-1]
        ptr=split_att(y[:,-1:],y,'pointer.').squeeze(1)+w['position.2'][L-1,:L]
        # Mixture log odds via unnormalized token masses, not copy subtraction.
        raw=logit.exp().scatter_add(1,ids,ptr.exp());draft['mix']=raw.log()-raw.sum(1,keepdim=True).log()
        draft['vocab']=logit.softmax(-1)
    return draft

def stock_check(ids,computed):
    ch={};lp=m.forward(ids,ch)[:,-1]; p=lp.exp().scatter_add(1,ids,-ch['copy'][:,-1]);p/=p.sum(-1,keepdim=True)
    same('vocab-vs-stock',computed['vocab'],p,1e-11);same('pointer-vs-stock',computed['mix'],lp,1e-10)

def anchor():
    samples=[]
    for _,text in readstock(0):
        for j in range(len(text)-2):
            if text[j] in '我你' and text[j+1]=='愛':samples.append(text[:j]);break
    assert len(samples)==631
    for tail in ['愛','也愛']:
        estimates=[]
        for _,g in groupby(sorted(samples,key=len),key=len):
            ids=t.tensor([m.encode(s+c+tail) for s in g for c in '我你']);q=entire(ids);stock_check(ids,q)
            pr=q['vocab'][:,m.encode('我你')].reshape(-1,2,2);odds=pr[:,:,1].log()-pr[:,:,0].log()
            estimates.append(t.stack([pr[:,0,1]-pr[:,1,1],odds[:,0]-odds[:,1]],1))
        a,b=t.cat(estimates).mean(0);s=f'D83 anchor {tail} P(你) gap {a:.6f} margin {b:.6f}'
        assert s in old and f'{a:.6f}' in (corpora[0][1].parent/'output.txt').read_text(); print(s,'n',len(samples))

# Explicit coalition substitutions in the donor's descriptor *before* projection.
# Order is role, sound, remaining tags, word. No source game coefficients used.
groups=['role' if j in (2,3) else 'sound' if j>=96 else 'rest' for j in range(128)]
parts=['role','sound','rest','own'];rs=['你妳','汝君','我吾']
contrast=[''.join(pair) for pair in product('我吾','你妳汝君')]
allpairs=contrast+rs
cells=[(p,q) for p,q in product(contrast,repeat=2) if not set(p)&set(q)]
def within(p):return reg[p[0]]==reg[p[1]]
def buildbank():
    global variant,coords,strict,perm,prons,repeatOffset
    prons=m.encode(X);strict=[i for i,(p,q) in enumerate(cells) if within(p) and within(q)]
    assert len(strict)==8 and len(cells)==24
    perm=t.zeros(16,4)
    for order in permutations(range(4)):
        mask=0
        for k in order:
            perm[mask,k]-=1;mask|=1<<k;perm[mask,k]+=1
    perm/=math.factorial(4)
    vs=[];coords=[]
    for p in allpairs:
        a,b=m.encode(p);vectors=[]
        if p in contrast:
            for v in range(16):
                take=t.tensor([bool(v & (1<<parts.index(k))) for k in groups]);d=t.where(take,desc[:,a],desc[:,b])
                vectors.append(norm(w['input.meaning']@d+w['input.word'][:,a if v&8 else b]))
            gain=(1e-6+E[[a,b]].square().mean(1)).rsqrt().mean()
            vectors.append(z0[b]+gain*(w['input.meaning'][:,2:4]@(desc[2:4,a]-desc[2:4,b])))
        else:vectors=[z0[b],z0[a]]
        for r in p:vs.extend(vectors);coords.extend([X.index(r)]*len(vectors))
    repeatOffset=len(contrast)*2*17
    variant=t.stack(vs);coords=t.tensor(coords)

def branch(bank,sham):
    # Recompute the last position as a set of mutually invisible parallel tokens.
    # Each branch sees exactly the unchanged past and itself with the old half-key.
    B=bank['removed'].shape[0]//6; L=bank['prior'].size(1);n=heads[0][0]
    donor=variant;rc=coords
    if sham:
        donor=t.cat([donor,z0[m.encode(other)].repeat(6,1)])
        rc=t.cat([rc,t.arange(6).repeat_interleave(len(other))])
    delta=projection(projection(donor,n+'v'),n+'o')
    finish=t.empty(B,len(rc),128)
    for r in range(6):
        mask=rc==r
        prev=bank['prior'][r::6];x=bank['removed'][r::6,None]+bank['weight'][r::6,None,None]*delta[mask]
        x=ff(x,0);step=norm(x)
        for j,n in enumerate(heads[1]):
            q=projection(step,n+'q');k=projection(prev,n+'k');prior=t.cat([t.nn.functional.pad(k[:,:-1,:64],(0,0,1,0)),k[:,:,64:]],-1)
            samepos=(q[:,:,:64]*k[:, -1:, :64]).sum(-1)+(q[:,:,64:]*projection(step,n+'k')[:,:,64:]).sum(-1)
            z=t.cat([q@prior.mT,samepos.unsqueeze(-1)],-1)/math.sqrt(128)
            att=(z+w[f'position.{j}'][L,:L+1]).softmax(-1)
            val=(att[:,:,:-1]@projection(prev,n+'v')+att[:,:,-1:]*projection(step,n+'v'))
            x+=projection(val,n+'o')
        finish[:,mask]=norm(ff(x,1))
    return finish

def control_scores(rows,bank,out,ids):
    # Compute the mean second-minus-first output vector in each register,
    # difference of first and mean second subject states in the opposite one.
    B=len(rows); n=len(other);pseudos=ids[::6].repeat_interleave(n,0)
    pos=t.tensor([len(r[2]) for r in rows]).repeat_interleave(n)
    pseudos[t.arange(n*B),pos]=t.tensor(m.encode(other)).repeat(B)
    states=entire(pseudos,finish=False)['final'].reshape(B,n,-1)
    orig=bank['final'].reshape(B,6,-1);donors=out[:,len(coords):].reshape(B,6,n,-1)
    nu=U[m.encode(other)][pan];pu=U[prons]
    vals=defaultdict(list)
    for i in (0,3):
        o=3-i; np=pan[:,i:i+3]
        sp=orig[:,i]-orig[:,i+1:i+3].mean(1);sn=states[:,np[:,0]]-states[:,np[:,1:]].mean(2)
        op=pu[o+1:o+3].mean(0)-pu[o];on=nu[:,o+1:o+3].mean(1)-nu[:,o]
        vals['NP'].append(sn@op);vals['PN'].append(sp@on.T);vals['NN'].append((sn*on).sum(-1))
        diffs=[]
        for k in [1,2]:
            rec=donors[:,[i,i+k]].mean(1)
            diffs.append((rec[:,np[:,0]]-rec[:,np[:,k]])@op)
        vals['NPvalue'].append(t.stack(diffs).mean(0))
    return {k:t.stack(v).mean(0) for k,v in vals.items()}

cellTab=defaultdict(list);controlTab=defaultdict(list);checks=Counter();exacts=defaultdict(list)

def contrast_scores(pr,gam,rep):
    # Return complete table of F-S logit-vector shifts (actual text and edge).
    d=t.stack([pr[:,X.index(a)]-pr[:,X.index(b)] for a,b in allpairs],1)
    q=gam[:,:,:,15]-gam[:,:,:,0]; qr=rep[:,:,:,1]-rep[:,:,:,0]
    return d,t.cat([q,qr],1).mean(2),q

def evaluate(batch,probe):
    sham=batch[0][0]; B=len(batch)
    ids=t.tensor([m.encode(p+x+'也'*b+c) for _,_,p,_,b,c,_ in batch for x in X]); su=t.tensor([len(r[2]) for r in batch]).repeat_interleave(6)
    bank=entire(ids,su)
    if probe:stock_check(ids,bank)
    out=branch(bank,sham); raw=bank['final'].view(B,6,-1)
    g=out[:,:repeatOffset].reshape(B,len(contrast),2,17,-1)
    rr=out[:,repeatOffset:len(coords)].reshape(B,len(rs),2,2,-1)
    for i,(a,b) in enumerate(contrast):
        same('F endpoint',g[:,i,0,15],raw[:,X.index(a)]);same('S endpoint',g[:,i,1,0],raw[:,X.index(b)])
    whole,vonly,recipient=contrast_scores(raw,g,rr)
    ledgers=[t.stack([d@block.T for block in outbits],-1) for d in (whole,vonly)]
    acts=[a@U[prons].T for a in (whole,vonly)]
    z=bank['mix'][:,prons].view(B,6,6);mix=t.stack([z[:,X.index(a)]-z[:,X.index(b)] for a,b in allpairs],1);acts.append(mix)
    p=bank['vocab'][:,prons].view(B,6,6);gscore=g@U[prons].T
    h=[];summary={};exactmat=[];nats=defaultdict(list);role_nat=defaultdict(list)
    for pair,ans in cells:
        i=contrast.index(pair);f,s=map(X.index,ans);a,b=map(X.index,pair)
        dh,dv,dm=[q[:,i,s]-q[:,i,f] for q in acts]
        vgame=gscore[:,i,:,:,s]-gscore[:,i,:,:,f];ym=vgame.mean(1)
        phi=ym[:,:16]@perm;mass=(p[:,a,s]+p[:,a,f]+p[:,b,s]+p[:,b,f])/2
        same('Shapley efficiency',phi.sum(-1),dv)
        leg=[z[:,i,s]-z[:,i,f] for z in ledgers]
        row=t.column_stack([dh,dv,dm,mass,phi,ym[:,1]-ym[:,0],ym[:,15]-ym[:,14],ym[:,14]-ym[:,0],ym[:,16]-ym[:,0],vgame[:,:,15]-vgame[:,:,0],*leg]);h.append(row)
        if within(pair) and within(ans):
            for j,x in enumerate(pair):
                nats[x].append(vgame[:,j,15]-vgame[:,j,0]); role_nat[x].append(vgame[:,j,15]-vgame[:,j,14] if j==0 else vgame[:,j,1]-vgame[:,j,0])
    grid=t.stack(h,1);sel=grid[:,strict];avg=sel.mean(1)
    labels=['H','V','mix','mass',*parts,'roleAlone','roleLast','noRole','fixedGain','recipientF','recipientS',*['out_'+a for a in parts],*['vout_'+a for a in parts]]
    assert len(labels)==avg.size(1)
    for j,k in enumerate(labels):
        summary[k]=avg[:,j]
        if j<8:
            summary[k+'_MC']=sel[:,:4,j].mean(1); summary[k+'_CM']=sel[:,4:,j].mean(1)
            if j<4:summary[k+'_CM-MC']=summary[k+'_CM']-summary[k+'_MC']
    for key,mat,repkey in zip(['E','EV','E_mix'],acts,['R','RV','Rmix']):
        exact=[]
        for j,pair in enumerate(allpairs):
            f,s=map(X.index,pair); d=mat[:,j,s]-mat[:,j,f]
            if pair in rs:summary[repkey+pair]=d/2
            elif within(pair):exact.append(d)
        summary[key]=t.stack(exact).mean(0)
    summary['all24']=grid[:,:,0].mean(1);summary['all24V']=grid[:,:,1].mean(1)
    summary['attention']=bank['weight'].view(B,6).mean(1)
    for k,a,b,mult in [('E-H','E','H',1),('EV-V','EV','V',1),('V-.5H','V','H',.5),('restRoutes','H','V',1),('role-.5V','role','V',.5)]:summary[k]=summary[a]-mult*summary[b]
    if sham: ctr=control_scores(batch,bank,out,ids)
    nv={k:t.stack(v).mean(0) for k,v in nats.items()};rv={k:t.stack(v).mean(0) for k,v in role_nat.items()}
    keys=list(summary);ref=[];indices=[]
    for i,(_,_,text,x,b,c,r) in enumerate(batch):
        if 'fullV' in r:
            same('supplement',t.stack([nv[x][i],rv[x][i]]),[float(r['fullV']),float(r['roleOnly'])],6e-11);checks['supplement']+=1;continue
        if x!='-':same('actual recipient',nv[x][i],float(r['actual']));checks['actual']+=1
        else:assert r['actual']==''
        assert set(keys)==set(list(r)[7:-1]);ref.append([float(r[k]) for k in keys]);indices.append(i)
        key=r['source'],b,c;cellTab[key].append(grid[i,:,:8].clone());checks['frames']+=1
        if sham:
            for k,v in ctr.items():controlTab[(*key,k)].append(v[i].clone())
    if ref:same('frames all other fields',t.column_stack(list(summary.values()))[indices],ref)

def ledgers():
    cm={k:t.stack(v).mean(0) for k,v in cellTab.items()};seen=set()
    for r in tsv('cells'):
        src,b,cs=r['source'],int(r['bridge']),r['cue']; pair=r['F/S'];a,q=r['s/f'].split('/');idx=cells.index((pair,q+a));assert int(r['strict'])==int(idx in strict)
        key=src,b,cs,idx;assert key not in seen;seen.add(key)
        v=t.stack([cm[src,b,c][idx] for c in cs]).mean(0);same('cells all fields',v,[float(r[k]) for k in ('H','V','mixture','mass',*parts)],5.1e-10)
    assert len(seen)==(len(cm)+len({(s,b,TG if c in TG else CT) for s,b,c in cm}))*len(cells)
    print('cells rows',len(seen))
    control={k:t.stack(a).mean(0) for k,a in controlTab.items()};assert all(len(v)==48 for v in controlTab.values());seen=set()
    for r in tsv('benchmarks'):
        s,b,cs,k,j=r['source'],int(r['bridge']),r['cue'],r['family'],int(r['panel']);key=s,b,cs,k,j
        assert key not in seen and 0<=j<39;seen.add(key)
        score=t.stack([control[s,b,c,k][j] for c in cs]).mean();same('benchmark control',score,float(r['control']),5.1e-11)
    assert len(seen)==(len(control)+len({(s,b,TG if c in TG else CT,k) for s,b,c,k in control}))*39
    print('benchmark rows',len(seen))
    for src,b in product(('native','planted'),(0,1)):
        a=t.stack([cm[src,b,c] for c in TG]).mean(0);mns=a[strict].mean(0)
        print('All regenerated',src,b,'H V pointer mass role sound rest own',' '.join(f'{x:+.5f}' for x in mns),'positive H,V',*(int((a[:,j]>0).sum()) for j in range(2)))
        for c in TG+CT:print('  ',c,'H V',*(f'{x:+.5f}' for x in cm[src,b,c][strict,:2].mean(0)))
        print('  specific 吾汝→你/我 after 愛',f'{cm[src,b,"愛"][cells.index(("吾汝","我你")),0]:+.5f}')

@t.inference_mode()
def run():
    global m,w,desc
    assert Path.cwd().name=='20261227-burn-D131-v'
    initial={p:dig(p) for p in base.iterdir() if p.is_file()};before=dig(wt);assert before=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    print('D131-v verifier protocol',dig(Path('PREREG.md')),'script',dig(Path('rerun.py')),'weights start',before)
    try:m=load(threads=1)
    except Exception as e:print('blocked:',e);raise
    w=m.W;desc=w['descriptors'];stamp('torch',t.__version__,'device',m.embed.device,'dtype',m.embed.dtype,'threads',t.get_num_threads(),'nice',os.nice(0))
    assert t.get_num_threads()==1 and os.nice(0)>=15 and m.embed.device.type=='cpu' and m.embed.dtype==t.float64
    assert (base/'poem.txt').read_text()==m.generate('~',80,temperature=.85,seed=20261227)+'\n';print('poem stock 20261227 MATCH')
    control_design();prep();buildbank();anchor();jobs=frame_selection();n=0
    for (sham,L),rows in groupby(sorted(jobs,key=itemgetter(0,1)),key=itemgetter(0,1)):
        rows=list(rows);step=10 if sham else 24
        for offset in range(0,len(rows),step):
            v=rows[offset:offset+step];evaluate(v,offset==0);n+=len(v)
            if n%500<len(v):stamp('processed',n,'of',len(jobs))
    ledgers();print('Rows',dict(checks));
    for k,v in err.items():print(k,'elements',ncheck[k],'max abs',f'{v:.9g}')
    assert initial=={p:dig(p) for p in base.iterdir() if p.is_file()} and dig(wt)==before
    stamp('Independent replay PASS. D131 files unchanged by digest:',len(initial),'weights end',dig(wt))
if __name__=='__main__':
    with open('replay.txt','w',buffering=1) as f,redirect_stdout(f):run()
    print('Replay complete')
