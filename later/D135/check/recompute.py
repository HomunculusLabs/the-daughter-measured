"""D135-v. Run via campaign dpy from this directory. No import/execution of worker code.
Regenerate trials, read out via the real stock model and score two interventions by
moving key vectors in the pointer only. Independently compose bilinear forms.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from collections import defaultdict, Counter
from itertools import product
import random, gzip, csv, hashlib, json, os, math, copy, time, re
import torch
here=Path(__file__).resolve().parent
assert Path.cwd()==here and here.name=='20261227-burn-D135-v'
sys.path.insert(0,str(here.parents[1]/'tools'))
from common import load, WDIR
src=here.parent/'20261227-burn-D135'
fixed=here.parent/'20261225-burn-D73'/'confirm-stock.txt'
natural=here.parent/'20261225-burn-D77'/'pages.jsonl.gz'
weights=Path(WDIR)/'model.safetensors'
sha='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
reg='d8896e931de42340d63c530ab80371f9f900ae5c568aa9790525085d548664f3'
report=(src/'output.txt').read_text()
F=torch.float64
torch.set_default_dtype(F)

def digest(f): return hashlib.sha256(f.read_bytes()).hexdigest()
def emit(*a):
    print(*a,flush=True)
    print(*a,file=log,flush=True)

def literal(x):
    assert x in report,x
    emit(x)

def preflight():
    emit('Verifier D135-v',time.strftime('%Y-%m-%d %H:%M:%S %z'), 'PREREG.md',digest(here/'PREREG.md'))
    assert digest(weights)==sha and digest(src/'PREREG.md')==reg
    for f in [weights,src/'PREREG.md',fixed,natural]:
        assert report.count(digest(f))==2
        emit('Hash both ends', f.name, digest(f))
    for f in [src/'analyze.py',src/'poem.txt',src/'fixed.tsv.gz',src/'natural.tsv.gz']:
        assert digest(f) in report
        emit('Hash in worker log',f.name,digest(f))
    assert digest(fixed) in (fixed.parent/'output.txt').read_text()
    assert digest(natural) in (natural.parent/'generation.txt').read_text()
    assert digest(natural.parent/'simulate.py') in (natural.parent/'generation.txt').read_text()
    times=[(src/p).stat().st_mtime_ns for p in ['PREREG.md','analyze.py','fixed.tsv.gz','natural.tsv.gz','output.txt','brief.md']]
    emit('Worker mtime ns: prereg, analysis, fixed, natural, output, brief',times)
    assert times==sorted(times)
    emit('Input/target fingerprints:')
    for f in sorted(src.iterdir()):emit(f.name,digest(f))
    assert report.endswith('DONE\n')
    return {p:digest(p) for p in src.iterdir()}

unshow=str.maketrans({'⏎':'\n','␠':' '})
show=str.maketrans({'\n':'⏎',' ':'␠'})
def sources(m):
    a={730259000+i:s.translate(unshow) for i,s in enumerate(fixed.read_text().splitlines())}
    b={}
    with gzip.open(natural,'rt') as fp:
        for item in map(json.loads,fp):
            if item['arm']=='stock':
                assert item['seed'] not in b
                b[item['seed']]=item['text']
    for tag,bank,first,n in [('D73',a,730259000,1536),('D77',b,7700000,2048)]:
        assert list(bank)==list(range(first,first+n))
        for seed,s in bank.items():
            assert len(s)==81 and s[0]=='~' and 1 not in m.encode(s) and m.decode(m.encode(s))==s
            if seed<first+4: assert m.generate('~',80,temperature=0.85,seed=seed)==s
        # Replay the seeded races for *all* steps in one teacher-forced stock pass per block.
        # A zero-error trajectory agrees by induction, because target t is masked from input t-1.
        mismatch=0
        for batch in range(first,first+n,32):
            data=torch.tensor([m.encode(bank[r]) for r in range(batch,batch+32)])
            lp=m.forward(data[:,:-1]);lp[:,:,1]=-math.inf
            races=torch.empty_like(lp)
            for i in range(32): races[i].exponential_(generator=torch.Generator().manual_seed(batch+i))
            nxt=((lp/0.85).softmax(2)/races).argmax(2)
            mismatch+=int((nxt!=data[:,1:]).sum())
        emit(tag, 'bare ~ stock 80 draws temperature 0.85', first, 'to', first+n-1,'poems',n,'generate replay 4/4; all seeded teacher-forced draw mismatches',mismatch,'of',n*80)
        assert mismatch==0
    assert not (a.keys()&b.keys() or set(a.values())&set(b.values()))
    s=m.generate('~',80,temperature=0.85,seed=20261227)
    assert s==(src/'poem.txt').read_text()
    emit('poem.txt exact stock 20261227',s.translate(show))
    return a,b

def han(w): return 0x4e00<=ord(w)<=0x9fff
# Ledger identity (seed, kind, t, j, k, prefix) keyed independently of file order.
def fixed_design(pages,m):
    out=[]; cnt=Counter(); sort=m.id.__getitem__
    for i,(seed,s) in enumerate(pages.items()):
        options={}
        for cue in set(s):
            if not han(cue):continue
            follows={s[j+1] for j,c in enumerate(s[:-1]) if c==cue and han(s[j+1])}-{cue}
            if len(follows)>1:options[cue]=sorted(follows,key=sort)
        if not options:cnt['no_triple']+=1;continue
        draw=random.Random(1350000+i)
        a=draw.choice(sorted(options,key=sort)); x,y=draw.sample(options[a],2)
        filler=s.translate(str.maketrans('','',a+x+y))[:44]
        if len(filler)<44:cnt['short']+=1;continue
        cnt['sources']+=1
        for j,k in product([8,24],[36,44]):
            for typ,old,new in [('F+',x,y),('F-',y,x),('XX',x,x),('YY',y,y)]:
                if typ in ('XX','YY') and (j,k)!=(8,36):continue
                p=filler[:j-1]+a+old+filler[j-1:k-3]+a+new+filler[k-3:]+a
                assert p[0]=='~' and len(p)==49 and p.count(a)==3
                assert p[j]==old and p[k]==new and p.count(old)==1+int(old==new)
                out.append((seed,typ,48,j,k,p))
                if (j,k)==(8,36) and old!=new and p[46]!=p[47]:
                    alt=p[:46]+p[46:48][::-1]+a
                    out.append((seed,'Q'+typ[-1],48,j,k,alt))
    literal('fixed filtering: sources {sources} no_triple {no_triple} short {short}'.format(**cnt))
    return out

def natural_design(pages):
    out=[];cnt=Counter()
    for seed,s in pages.items():
        rows=[]
        for a in set(s[:80]):
            ix=[j for j,cue in enumerate(s[:80]) if cue==a]
            if len(ix)<3:continue
            cnt['third']+=1
            t=ix[2]; j,k=ix[0]+1,ix[1]+1
            p=s[:t+1]; x,y=p[j],p[k]
            if x==a or y==a:cnt['self']+=1;continue
            if x==y:cnt['same']+=1;continue
            label='NS' if not all(han(w) for w in a+x+y) else ('N1' if p.count(x)+p.count(y)==2 else 'NH')
            cnt[label]+=1
            rows.append((seed,label,t,j,k,p))
        out.extend(sorted(rows,key=lambda z:z[2]))
    emit('Unedited distinct candidate selection',dict(cnt))
    for key,value in cnt.items(): assert (repr(key)+': '+str(value)) in report
    return out

fields='logPv_o logPv_n bias_diff C_o C_n D_o D_n P_o P_n logCopyOdds swapC_logOdds swapD_logOdds'.split()
def ledger(panel,plan):
    name=panel+'.tsv.gz'; receipt={}
    with gzip.open(src/name,'rt',encoding='utf8') as stream:
        it=csv.reader(stream,delimiter='\t')
        assert next(it)==['seed','kind','t','j','k','A','Xold','Ynew',*fields,'prefix']
        for r in it:
            assert len(r)==21
            t,j,k=map(int,r[2:5]); text=r[-1].translate(unshow)
            ident=(int(r[0]),r[1],t,j,k,text)
            assert ident not in receipt and len(text)==t+1 and text[t]==text[j-1]==text[k-1]
            assert ''.join(r[5:8]).translate(unshow)==text[t]+text[j]+text[k]
            receipt[ident]=list(map(float,r[8:-1]))
    assert len(receipt)==len(plan) and set(receipt)==set(plan)
    literal('receipt '+name+' rows '+str(len(plan))+' sha256 '+digest(src/name))
    emit(panel,'matched trial identities, prefixes, A/X/Y, zero duplicates',Counter(x[1] for x in plan))
    filevals=torch.tensor([receipt[x] for x in plan]);assert torch.isfinite(filevals).all()
    return filevals

errors=defaultdict(float)
def near(label,x,y):
    worst=(x-y).abs().max().item()
    assert math.isfinite(worst) and worst<1e-9,(label,worst)
    errors[label]=max(worst,errors[label])

def score(panel,plan,bank,m):
    # One row per model input for fixed, several disjoint query positions per natural poem.
    bundles=defaultdict(list)
    for slot,row in enumerate(plan):bundles[slot if panel=='fixed' else row[0]].append(slot)
    bundle=list(bundles.values())
    res=torch.empty((len(plan),len(fields)))
    W=m.W; q=W['pointer.q']; k=W['pointer.k']; width=m.c['width']; half=width//2
    assert (width,half)==(128,64)
    dmap=q[:half].T@k[:half]/math.sqrt(width)
    cmap=q[half:].T@k[half:]/math.sqrt(width)
    off=copy.copy(m);off.W=dict(W);off.W['position.2']=torch.full_like(W['position.2'],-math.inf)
    oldkeys={}; matched=0; same_n=0
    for start in range(0,len(bundle),32):
        batch=bundle[start:start+32]
        ids=torch.tensor([m.encode(plan[b[0]][-1] if panel=='fixed' else bank[plan[b[0]][0]][:80]) for b in batch])
        allrows=[i for b in batch for i in b]
        bi=torch.tensor([b for b,slots in enumerate(batch) for _ in slots]); ti,j,kpos=torch.tensor([plan[i][2:5] for i in allrows]).T
        assert len(set(zip(bi.tolist(),ti.tolist())))==len(allrows)
        old=ids[bi,j];new=ids[bi,kpos];same=old==new
        assert torch.equal(ids[bi,j-1],ids[bi,ti]) and torch.equal(ids[bi,kpos-1],ids[bi,ti])
        snapshot=ids.clone()
        base=copy.copy(m); states=[]
        def grab(x,name,index):
            if name=='pointer':states.append(x)
            return m._scores(x,name,index)
        base._scores=grab
        cache={}; orig=base.forward(ids,cache); assert len(states)==1
        H=states[0]; target=H[bi,ti]
        # Bilinear forms are computed once per trial from the saved stock state.
        def evals(projector,lag):
            read=target@projector
            return [(read*H[bi,slot-lag]).sum(-1) for slot in (j,kpos)]
        co,cn=evals(cmap,0);do,dn=evals(dmap,1)
        po,pn=[W['position.2'][ti,slot] for slot in (j,kpos)]
        bias=W['bias'][ti,old]-W['bias'][ti,new]
        # Genuine pointer-off pass uses -inf on just the pointer's position table.
        lexical=off.forward(ids)[bi,ti];row=torch.arange(len(ti));vo=lexical[row,old]; vn=lexical[row,new]
        near('off_vs_logits',lexical,torch.log_softmax(target@m.unembed.T+W['bias'][ti],-1))
        if same.any():
            same_n+=int(same.sum());near('same_V',vo[same],vn[same])
            for lag,M in [(0,cmap),(1,dmap)]:
                h=m.embed[ids[bi[same],j[same]-lag]]; u=m.embed[ids[bi[same],kpos[same]-lag]]
                near('same_bare',((target[same]@M)*(h-u)).sum(-1),0.)
        if panel=='fixed':
            for n,i in enumerate(allrows):
                seed,kind,t,jj,kk,p=plan[i]
                if jj!=8 or kk!=36 or kind[0] not in 'FQ':continue
                # Causal history through k, even beyond the four states used, must be identical.
                address=(seed,kind[-1]); past=H[n,:kk+1]
                if kind[0]=='F': oldkeys[address]=past.clone()
                else:
                    near('suffix_history_through_k',past,oldkeys.pop(address)); matched+=1
            oldkeys={a:h for a,h in oldkeys.items() if a[0]==plan[allrows[-1]][0]}
        def read(cache,lp):
            cp=cache['copy'][bi,ti]
            parent=lexical.exp()*(1-cp.sum(1,keepdim=True))
            merged=parent.scatter_add(1,ids[bi],cp)
            near('merged_probability',lp[bi,ti].exp(),merged)
            assert not (cp[torch.arange(ids.shape[1])[None,:]>ti[:,None]]!=0).any()
            ab=cp[row,j];bc=cp[row,kpos]; assert bool(((ab>0)&(bc>0)).all())
            if same.any():
                cond=torch.stack([ab[same],bc[same]],1); cond=cond/cond.sum(1,keepdim=True)
                words=torch.stack([old[same],new[same]],1)
                pay=torch.zeros(len(words),m.c['vocab']).scatter_add(1,words,cond)
                near('same_id_paid',pay.gather(1,words),1.)
            return torch.log(ab/bc)
        raw=read(cache,orig)
        near('stock_cached_vs_bilinear',raw,(co-cn)+(do-dn)+po-pn)
        # Move either entire key subvector between addresses for the selected query. No delta trick.
        arms=[]
        for which in ['C','D']:
            fork=copy.copy(m)
            def swap(x,name,index):
                logits=m._scores(x,name,index)
                if name!='pointer':return logits
                near('untouched_state',x,H)
                keys=x@k.T; query=x[bi,ti]@q.T
                for dest,other in [(j,kpos),(kpos,j)]:
                    slotD=other if which=='D' else dest
                    slotC=other if which=='C' else dest
                    address=torch.cat([keys[bi,slotD-1,:half],keys[bi,slotC,half:]],1)
                    logits[bi,ti,dest]=(query*address).sum(1)/math.sqrt(width)+W['position.2'][ti,dest]
                return logits
            fork._scores=swap
            cc={}; edited=fork.forward(ids,cc); newgap=read(cc,edited)
            near('swap_'+which+'_vs_algebra',newgap,raw-2*((co-cn) if which=='C' else (do-dn)))
            assert torch.equal(snapshot,ids)
            arms.append(newgap)
        res[allrows]=torch.stack([vo,vn,bias,co,cn,do,dn,po,pn,raw,*arms],1)
    emit(panel,'fresh stock/off/key-exchange C/key-exchange D rerun rows each',len(res),'width/half',width,half,'query checks',matched,'same-ID rows',same_n)
    assert torch.isfinite(res).all()
    return res

@torch.inference_mode()
def run():
    start=time.monotonic(); init=preflight()
    try:m=load(threads=1)
    except Exception as e:emit('blocked:',str(e));raise
    emit('torch',torch.__version__,'device',m.embed.device,'threads',torch.get_num_threads(),'nice',os.nice(0))
    assert torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==F
    f,n=sources(m); worst=0
    for name,bank,plan in [('fixed',f,fixed_design(f,m)),('natural',n,natural_design(n))]:
        filevals=ledger(name,plan)
        computed=score(name,plan,bank,m)
        for i,label in enumerate(fields): near(name+'_'+label,computed[:,i],filevals[:,i])
        vo,vn,b,co,cn,do,dn,po,pn,raw,sc,sd=filevals.T
        resid=(raw-((co-cn)+(do-dn)+(po-pn))).abs().max().item()
        worst=max(worst,resid)
        emit('D135 ledger reconstruction',name,'max abs',resid)
        # Fresh calculations only; no values from the ledger enter the downstream stats.
        torch.save((plan,computed),here/(name+'.pt'))
        emit(name,'computed table digest',digest(here/(name+'.pt')))
    literal('max_abs cache_logodds %.9g'%worst)
    for key in sorted(errors):emit('verifier max_abs',key,'%.12g'%errors[key])
    assert digest(weights)==sha and {p:digest(p) for p in src.iterdir()}==init
    emit('Unchanged worker files; weights after',digest(weights))
    emit('Recomputation PASS; elapsed %.2f s'%(time.monotonic()-start))

if __name__=='__main__':
    with (here/'replay.txt').open('w',encoding='utf8') as log:run()
