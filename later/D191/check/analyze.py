"""D191-v. Run with the burn's dpy from this directory. No D191 executable imports.
Use stock forward as the instrument. Difference its pre-MLP state with and
without the second head. Re-score the full candidate keys for both donors.
"""
import sys
sys.dont_write_bytecode=True
import csv, gzip, hashlib, json, math, os, random, re, time, types
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path.cwd().parents[1]/'tools'))
from common import load, WDIR, ROOT, torch as t
from torch.nn.functional import linear, normalize

t.set_num_threads(1)
t.set_default_dtype(t.float64)
t.set_grad_enabled(False)
start=time.monotonic()
run=Path('../20261227-burn-D191'); older=Path('../20261227-burn-D122')
lex=older/'lexicon.tsv'; raw=Path('../20261225-burn-D75-v/bare.json'); corpus=Path('../20261225-wave7-D53/poems.jsonl.gz')
weight=Path(WDIR)/'model.safetensors'
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
refs=(run/'output.txt').read_text(); history=[''.join(x) for x in product('TN',repeat=2)]
probes='我你愛月'; seen=Counter(); errs=defaultdict(float)

def digest(f):
    with f.open('rb') as r: return hashlib.file_digest(r,'sha256').hexdigest()

def snapshot():
    return {str(p):digest(p) for p in [weight,Path(WDIR)/'config.json',Path(ROOT)/'daughter.py',lex,raw,corpus,Path('PREREG.md'),Path('analyze.py'),*sorted(run.iterdir())] if p.is_file()}

def err(tag,a,b):
    v=float((a-b).abs().max()); assert v<1e-10,(tag,v)
    errs[tag]=max(errs[tag],v)

def fixed_data():
    # Establish that all lexical material is sourced from the claimed non-overlapping blocks.
    pages=json.loads(raw.read_text()); assert digest(raw) in (older/'output.txt').read_text()
    assert digest(lex) in (older/'output.txt').read_text()
    short=[];long=[]
    with lex.open() as f:
        for i,row in enumerate(csv.DictReader(f,delimiter='\t')):
            first=int(row['first_seed']); assert first==7501025+i*4 and int(row['id'])==i
            block=''.join(pages[first-7500001:first-7500001+4]); phrase=[row[k] for k in 'ABCDE']
            assert len({s[-1] for s in phrase})==5 and set(map(len,phrase))=={5}
            pool=''.join(re.findall('[一-鿿]',block)); pad=row['pad']; fill=row['inactive1']+row['inactive2']
            for s in phrase:
                assert s in pool; pool=pool.replace(s,'!',1)
            assert not (Counter(pad+fill)-Counter(pool))
            c,d,e=phrase[2:]; pre=fill+c
            for arr,firstline,lastline in [(short,pad+pre,e),(long,pre,pad+e)]:
                text='~'+firstline+'。~'+d+'。~'+lastline+'。'
                assert len(text)==42 and text.count(e)==1
                arr.append((i,first,'-',firstline,d,lastline))
    assert len(short)==len(long)==256
    for i in (1024,2047): assert stock.generate('~',80,temperature=.85,seed=7500001+i)==pages[i]
    print('D122 lexicon D75-v provenance and no-repeat designs checked; fixed sources 7501025..7502048. Stock endpoints replayed.')
    return short,long

def matched_data():
    # Parse lines directly, not via the source regex.
    strata=defaultdict(lambda:[[] for _ in history]); eligible=Counter(); examples={}
    with gzip.open(corpus,'rt') as f:
        for seed,row in enumerate(f,53000001):
            s=json.loads(row); assert len(s)==81 and s.startswith('~')
            pieces=s[1:].split('。',3)
            if len(pieces)!=4: continue
            a,b,c=pieces[:3]
            if not b or not c or {b[0],c[0]}-{'~','\n'}: continue
            marks=(b[0]+c[0]).replace('~','T').replace('\n','N'); lines=a,b[1:],c[1:]
            if not all(z and all('一'<=ch<='鿿' for ch in z) for z in lines): continue
            strata[tuple(map(len,lines))][history.index(marks)].append((seed,marks,*lines)); eligible[marks]+=1
            if seed in (53180257,53065526): examples[seed]=s
    assert seed==53290000
    rng=random.Random(191122); sets=[]
    for layout in sorted(strata):
        buckets=strata[layout]
        for bucket in buckets: rng.shuffle(bucket)
        for j in range(min(map(len,buckets))): sets.append(tuple(lst[j] for lst in buckets))
    chosen=rng.sample(sets,256); frames=[(idx,*frame) for idx,group in enumerate(chosen) for frame in group]
    assert len({r[1] for r in frames})==1024
    assert all(len({tuple(map(len,r[2:])) for r in q})==1 for q in chosen)
    for seed,s in examples.items(): assert stock.generate('~',80,temperature=.85,seed=seed)==s
    assert len(examples)==2
    print('D53 290000 seeds 53000001..53290000 temperature 0.85 ~ 80 draws; illustrations fully replayed; eligible',dict(eligible),'layouts',len(strata),'available quartets',len(sets),'selected',len(chosen),'pages',len(frames),'distinct retained layouts',len({tuple(map(len,r[3:])) for r in frames}))
    return frames

# Keep the stock function body, with an observing wrapper around rms_norm in private globals.
# The 4th call gives the pre-MLP residual of interest. The 5th gives normalized outputs.
def observe(model,ids):
    fn=model.forward.__func__; env=fn.__globals__.copy(); old=env['rms_norm']; traces=[]; cache={}
    def wrapped(z):
        y=old(z); traces.append((z,y)); return y
    env['rms_norm']=wrapped
    ll=types.FunctionType(fn.__code__,env)(model,ids,cache)
    assert len(traces)==5
    return traces[3][0],traces[4][1],cache['copy'],ll

def length(x): return t.linalg.vector_norm(x,dim=-1)
def unit(x): return normalize(x,dim=-1)
def score(q,k): return (q*k).sum(-1)/math.sqrt(128)
def rms(x): return x*t.rsqrt(1.e-6+(x*x).sum(-1,keepdim=True)/128)
def shifted(z):
    inside=linear(rms(z),W['layers.1.first']).clamp_min(0)
    return linear(rms(z+linear(inside,W['layers.1.second'])),W['pointer.k'][:64])

def trace(ids,idx,full=False):
    # history-major order, not the worker's page-major order
    n=ids.size(0)//4; batch=t.arange(n*4); u,v,r=idx
    on,states,copy,lp=observe(stock,ids)
    off,nostates,nocopy,nolp=observe(muted,ids)
    ixs=t.stack([u,v],1); follower=ixs+1
    def cube(x): return x.reshape(4,n,*x.shape[1:])
    def take(z): return cube(z[batch[:,None],ixs])
    base=take(off); write=take(on)-base
    err('first stop sham: write',write[:,:,0],write[:1,:,0]); err('first stop sham: base',base[:,:,0],base[:1,:,0])
    err('Y-only: write',write[::2,:,1],write[1::2,:,1]); err('Y-only: base',base[::2,:,1],base[1::2,:,1])
    q=cube(linear(states[batch,r],W['pointer.q'])); q0=cube(linear(states[batch,u],W['pointer.q']))
    err('Q_first',q0,q0[:1])
    # Build two donor shifted halves separately in each recipient history (including both Y).
    mid=base[:,:,1]; signal=write[:,:,1]; donors=signal.reshape(2,2,n,128).repeat(1,2,1,1)
    patched=shifted(mid[None]+donors)
    delta=patched[1]-patched[0]
    err('Y-only: delta K',delta[::2],delta[1::2])
    result=SimpleNamespace(q=q,q0=q0,base=mid,write=signal,patched=patched,dk=delta)
    if not full: return result
    def slots(state,cp,logs,kind):
        qt=linear(state[batch,r],W['pointer.q'])
        k=t.cat([linear(state[batch[:,None],ixs],W['pointer.k'][:64]),linear(state[batch[:,None],follower],W['pointer.k'][64:])],-1)
        pos=W['position.2'][r[:,None],follower]
        actual=cp[batch[:,None],r[:,None],follower]
        # Also invert the softmax normalizer via one vocabulary class with copy removed.
        logits=linear(state[batch,r],stock.unembed)+W['bias'][r]
        norm=t.logsumexp(logits,1)-t.log1p(-cp[batch,r].sum(1))
        scores=score(qt[:,None],k)+pos
        err(kind+' raw from cache',scores,actual.log()+norm[:,None]); err(kind+' pair',scores.softmax(-1),actual/actual.sum(-1,keepdim=True))
        prob=t.exp(logits-norm[:,None]).scatter_add(1,ids,cp[batch,r]); err(kind+' full logP',prob.log(),logs[batch,r])
        return cube(k),cube(pos),cube(scores)
    k,pos,s=slots(states,copy,lp,'stock'); k0,_,_=slots(nostates,nocopy,nolp,'zero')
    err('unchanged slot 1',k[:,:,0,:64],k[:1,:,0,:64]); err('original K2',k[:,:,1,:64],t.cat((patched[0,:2],patched[1,2:]),0))
    err('sham s1',score(q[:,:,:64],shifted(base[:,:,0]+write.flip(0)[:,:,0])-k[:,:,0,:64]),0.)
    dz=write.flip(0)[:,:,0]-write[:,:,0]
    err('sham s2',score(q[:,:,:64],shifted(mid+signal+dz)-k[:,:,1,:64]),0.)
    err('off K',shifted(base),k0[...,:64]); err('positions',pos,pos[:1])
    result.k=k; result.pos=pos; result.s=s; result.k0=k0; result.lp=lp
    seen['stock & zero crossed']+=n*4
    return result

def candidates(p):
    # score both full keys with both donor writes for each Q and each recipient.
    altered=p.k.expand(2,*p.k.shape).clone(); altered[:,:,:,1,:64]=p.patched
    trial=score(p.q[None,:,None,:,None],altered[:,None])+p.pos[None,None]
    err('isolated raw Δs1',trial[0,...,0],trial[1,...,0])
    ds=trial[1,...,1]-trial[0,...,1]; gap=trial[...,1]-trial[...,0]
    err('Δs2 vs Δgap',ds,gap[1]-gap[0]); err('Δs2 from ΔK',ds,score(p.q[:,None,:,:64],p.dk[None]))
    err('Y invariant at fixed Q',ds[:,::2],ds[:,1::2]); avg=ds.mean(1)
    meanq=p.q[:,:,:64].mean(0); pooled=avg.mean(0)
    d=dict(pool=pooled,first=score(p.q0[0,:,:64],p.dk.mean(0)),agree=avg[[0,3]].mean(0),conflict=avg[[1,2]].mean(0),QXdiff=avg[2:].mean(0)-avg[:2].mean(0),QYdiff=avg[1::2].mean(0)-avg[::2].mean(0))
    d['conflict-agree']=d['conflict']-d['agree']; d['q_length']=length(p.q[:,:,:64]).mean(0)
    offscore=score(p.q[:,:,None],p.k0)+p.pos
    d['anchor_share']=p.s[2].softmax(1)[:,0]; d['anchor_gain']=d['anchor_share']-offscore[2].softmax(1)[:,0]
    for i,o in enumerate(history):
        st=p.s[i]; a,b=gap[:,i,i]; a0=st[:,1]-st[:,0]
        err('own score',a0,(a,b)[i//2]); tt,nn=a.sigmoid(),b.sigmoid()
        offgap=offscore[i,:,1]-offscore[i,:,0]
        # restoration measures only the shifted half at slot 2, not the unshifted competitor.
        zerok=p.k[i,:,1].clone(); zerok[:,:64]=p.k0[i,:,1,:64]
        z=score(p.q[i],zerok)+p.pos[i,:,1]-st[:,0]
        x=dict(D=avg[i],baseT=ds[i,0],baseN=ds[i,2],negative=avg[i]<0,both_negative=(ds[i]<0).all(0),own=b-a,restore=a0-z,restore_other=(b if i<2 else a)-z,S1=st[:,0],S2=st[:,1],gap=a0,P2=st.softmax(1)[:,1],PT=tt,PN=nn,dP=nn-tt,lost=(a>0)&(b<0),won=(a<0)&(b>0),sens=(a>0)&(a-1<0),ties=(a==0)|(b==0))
        d.update({key+o:val.double() for key,val in x.items()})
        for r,rec in enumerate(history): d['patch_'+o+'_'+rec]=gap[1,i,r].sigmoid()-gap[0,i,r].sigmoid()
    for i,y in enumerate('TN'):
        j=i+2; cold,hot=p.k[i],p.k[j]; dq=p.q[j]-p.q[i]; m=(p.q[j]+p.q[i])/2
        true=p.s[j]-p.s[i]; qeffect=score(dq[:,None],(cold+hot)/2); keffect=score(m[:,None],hot-cold)
        err('whole score decomposition',qeffect+keffect,true)
        shift=score(m[:,:64],hot[:,1,:64]-cold[:,1,:64]); wr=(avg[i]+avg[j])/2
        basechange=score(m[:,:64],p.patched[:,j].mean(0)-p.patched[:,i].mean(0))
        err('whole shifted decomposition',shift,wr+basechange)
        x=dict(ds1=true[:,0],ds2=true[:,1],dgap=true[:,1]-true[:,0],dP2=p.s[j].softmax(1)[:,1]-p.s[i].softmax(1)[:,1],q1=qeffect[:,0],q2=qeffect[:,1],k1=keffect[:,0],k2=keffect[:,1],shift2=shift,write2=wr,base2=basechange,current2=keffect[:,1]-shift,qgap=qeffect[:,1]-qeffect[:,0],kgap=keffect[:,1]-keffect[:,0])
        for j0,o in enumerate(history):
            z=score(p.q[j0,:,None],hot-cold); x[o+'_s1']=z[:,0]; x[o+'_s2']=z[:,1]; x[o+'_gap']=z[:,1]-z[:,0]
        d.update({y+'_'+key:val for key,val in x.items()})
    w=p.write[::2]; wk=p.patched[:,::2]; base=p.base[::2]
    wl=length(w); kl=length(wk)
    for j,label in enumerate('TN'):
        d['write_'+label+'_length']=wl[j]; d['K_'+label+'_length']=kl[j].mean(0)
    d['write_delta_length']=length(w[1]-w[0]); d['K_delta_length']=length(p.dk).mean(0)
    def measure(k): return score(meanq,(k[1]-k[0]).mean(0))
    def transform(w0): return shifted(base[None]+w0[:,None])
    d['eqW']=measure(transform(unit(w)*wl.mean(0)[:,None])); d['eqK']=measure(unit(wk)*kl.mean(0)[...,None])
    d['radialW']=sum(measure(transform(unit(w[k])*wl[...,None])) for k in range(2))/2
    d['radialK']=sum(measure(unit(wk[k])*kl[...,None]) for k in range(2))/2
    # Each random draw is a common direction across frames, not a fresh direction per item.
    h=rw[:,None]*d['write_delta_length'][None,:,None]/2
    mid=base+w.mean(0); diff=shifted(mid[:,None]+h)-shifted(mid[:,None]-h)
    wr_null=score(meanq,diff.mean(0)); k_null=(rk@meanq.T)*d['K_delta_length']/math.sqrt(128)
    return d,t.stack([wr_null,k_null])

def contrasts(ids,idx,baseline):
    d={}; row=t.arange(len(ids)); q=baseline.q[:,:,:64]; diff=baseline.dk.mean(0)
    for c in probes:
        change=ids.clone(); change[row,idx[2]]=stock.id[c]; _,out,_,_=observe(stock,change)
        qnew=linear(out[row,idx[2]],W['pointer.q'][:64]).view_as(q)
        vals={'final':score(qnew,diff),'final_eq':score(qnew,diff)*length(q)/length(qnew)}
        for key,positions in [('middle',[idx[1]]),('all',idx)]:
            variant=ids.clone()
            for col in positions: variant[row,col]=stock.id[c]
            p=trace(variant,idx); z=p.q[:,:,:64] if key=='all' else q
            vals[key]=score(z,p.dk.mean(0))
        for key,val in vals.items(): d[key+c]=val.mean(0); d['abs_'+key+c]=val.abs().mean(0)
    return d

def encode(frame,o):
    _,_,_,a,b,c=frame; x,y=o.replace('T','~').replace('N','\n')
    return '~'+a+'。'+x+b+'。'+y+c+'。'

def compute(name,frames):
    by_col=defaultdict(list); nulls=[]; size=16
    for start0 in range(0,len(frames),size):
        fs=frames[start0:start0+size]; n=len(fs)
        texts=[encode(r,o) for o in history for r in fs]; maxlen=max(map(len,texts))
        ids=t.tensor([stock.encode(x.ljust(maxlen,'我')) for x in texts]); assert not (ids==1).any()
        idx=(ids==stock.id['。']).nonzero()[:,1].reshape(n*4,3).T.unbind()
        p=trace(ids,idx,True)
        if name=='matched':
            # Reproduce every selected recipient from stock next-draw probabilities and its seed.
            for j,fr in enumerate(fs):
                i=n*history.index(fr[2])+j; gen=t.Generator().manual_seed(fr[1]); logits=p.lp[i,:int(idx[2][i])].clone(); logits[:,1]=-t.inf
                draws=[int(t.multinomial(pr,1,generator=gen)) for pr in (logits/.85).softmax(-1)]
                assert draws==stock.encode(texts[i])[1:],fr
                seen['replayed D53 prefixes']+=1; seen['replayed D53 draws']+=len(draws)
        d,rand=candidates(p); nulls.append(rand)
        if start0<256: d.update(contrasts(ids,idx,p))
        for key,val in d.items(): by_col[key].append(val)
    d={key:t.cat(parts) for key,parts in by_col.items()}
    path=run/(name+'.tsv')
    with path.open() as f:
        tab=csv.DictReader(f,delimiter='\t'); orig=list(tab); names=tab.fieldnames
    assert len(orig)==len(frames) and names[:6]==['group','source','origin','A','B','C']
    assert set(names[6:])==set(d) and len(names)==len(d)+6
    assert all(tuple(row[x] for x in names[:6])==tuple(map(str,fr)) for fr,row in zip(frames,orig))
    count=0; maxerr=0
    for k,v in d.items():
        assert all(bool(r[k])==(i<len(v)) for i,r in enumerate(orig))
        stored=t.tensor([float(r[k]) for r in orig[:len(v)]])
        e=float((v-stored).abs().max()); assert e<5.1e-12,(name,k,e)
        count+=len(v); maxerr=max(maxerr,e)
    seen['tsv numbers']+=count; seen['tsv rows']+=len(orig)
    print(name,'TSV',len(orig),'rows; all',len(d),'numerical columns;',count,'numbers; max absolute error vs 11-place table',f'{maxerr:.5g}','metadata/order/blank cells OK')
    return d,t.cat(nulls,-1).mean(-1)

def resamples(x,b):
    y=x.reshape(-1,b,*x.shape[1:]).mean(1); n=len(y)
    idx=t.randint(n,(4000,n),generator=t.Generator().manual_seed(191127))
    return y[idx].mean(1)

def interval(z): return t.quantile(z,t.tensor([.025,.975])).tolist()
def fmt(x,plus=False): return format(float(x),'+.5f' if plus else '.5f')
def ci(z,b=1,plus=True):
    l,h=interval(resamples(z,b)); return fmt(z.mean(),plus)+' ['+fmt(l,plus)+', '+fmt(h,plus)+']'

def receipt(part,scope):
    assert part in scope,part
    seen['context checked strings']+=1

def report(name,fr,d,rand):
    real=name=='matched'; b=4 if real else 1; n=len(fr); section=refs.split('===== REPORT '+name+' ')[1].split('PANEL votes')[0]
    print('D191',name,'P1 cutoff -0.05 each frozen Q; 95% paired 4000 bootstraps of',n//b,'units; RNG 191127')
    if name=='short':
        for k in ('anchor_share','anchor_gain','restoreNT'):
            a=fmt(d[k].mean()); receipt('NT anchor '+k+' '+a,refs); receipt(a,(older/'output.txt').read_text()); print('D122 NT',k,a)
        print('short X/Y lags',*[int((len(encode(fr[0],'TT'))-1)-m.end()) for m in list(re.finditer('。',encode(fr[0],'TT')))[:2]])
    for k in ['pool','first','agree','conflict','conflict-agree','QXdiff','QYdiff']:
        x=d[k]; msg='D '+k+' '+ci(x,b)+f' negative={fmt((x<0).double().mean())} SE={fmt(x.reshape(-1,b).mean(1).std()/math.sqrt(n//b))}'
        receipt(msg,section); print(msg)
    test1=interval(resamples(d['first'],b))[1]<0
    for o in history:
        x=d['D'+o]; bs=[d['base'+z+o] for z in 'TN']
        msg='frozen Q '+o+' D '+ci(x,b)+' baseT '+ci(bs[0],b)+' baseN '+ci(bs[1],b)
        receipt(msg,section); print(msg,'negative',f'{int((x<0).sum())}/{n}')
        test1 &= float(x.mean())<=-.05 and interval(resamples(x,b))[1]<0 and all(float(v.mean())<0 for v in bs)
        msg='  shifted head vs zero: own '+ci(d['restore'+o],b)+' opposite write '+ci(d['restore_other'+o],b)+' oriented own-base N-T '+ci(d['own'+o],b)
        receipt(msg,section); print(msg)
        for c in ['S1','S2','gap','P2']: receipt(c+o+'='+fmt(d[c+o].mean(),True),section)
        msg='  pair PT '+fmt(d['PT'+o].mean())+' PN '+fmt(d['PN'+o].mean())+' dP '+ci(d['dP'+o],b)+' '+' '.join(f'{k}={int(d[k+o].sum())}/{n}' for k in ('lost','won','ties','sens'))
        receipt(msg,section); print(msg)
    if real:
        originals=[]
        for j,o in enumerate(history):
            obs={k:d[k+o][j::4] for k in ['own','dP','S1','S2','gap','P2','PT','PN','restore','lost','won','sens']}
            x=obs['own']; originals.append(x); test1 &= float(x.mean())<0 and interval(resamples(x,1))[1]<0
            msg='original '+o+' n '+str(len(x))+' own Δs2 '+ci(x)+' own dP '+ci(obs['dP'])+' '+' '.join(k+'='+fmt(obs[k].mean(),True) for k in ['S1','S2','gap','P2','PT','PN','restore'])+' '+' '.join(f'{k}={int(obs[k].sum())}/{len(x)}' for k in ['lost','won','sens'])
            receipt(msg,section); print(msg)
            if o[0]=='N':
                jj=int(obs['lost'].nonzero()[0,0]); frame=fr[4*jj+j]; text=encode(frame,o).replace('\n','⏎')
                msg='Seed '+str(frame[1])+' '+text; receipt(msg,refs); print('first '+o+' loss',msg)
                msg=' '.join(k+'='+fmt(obs[k][jj]) for k in ['own','PT','PN','S1','S2','gap']); receipt(msg,refs); print(msg)
        msg='original balanced pooled own Δs2 '+ci(t.stack(originals).mean(0)); receipt(msg,section); print(msg)
    for y in 'TN':
        for keys in ['ds1 ds2 dgap dP2','q1 k1 q2 k2 qgap kgap','shift2 write2 base2 current2']:
            msg='Y='+y+' '+' '.join(k+' '+ci(d[y+'_'+k],b) for k in keys.split()); receipt(msg,section); print(msg)
        for o in history:
            for k in ['s1','s2','gap']:
                key=y+'_'+o+'_'+k; receipt(key+'='+fmt(d[key].mean(),True),section)
    pool=float(d['pool'].mean()); test2=pool<=-.05
    for key in ['eqW','eqK','radialW','radialK']:
        z=d[key]; frac=abs(float(z.mean())/pool)
        msg='norm '+key+' '+ci(z,b)+' abs_fraction '+fmt(frac); receipt(msg,section); print(msg)
        if key.startswith('eq'): test2 &= frac>=.5 and interval(resamples(z,b))[1]<0
    for k,x in zip(['write','shifted_key'],rand):
        cut=float(t.quantile(x,.05)); test2 &= pool<cut
        msg=f'random {k} 128 global length-matched directions min={x.min():+.5f} p05={cut:+.5f} median={t.quantile(x,.5):+.5f} max={x.max():+.5f} at_or_below_observed={int((x<=pool).sum())}/128'
        receipt(msg,section); print(msg)
    stop=d['pool'][:256]; print('nonstop units',len(stop)//b,'comparator',ci(stop,b)); receipt('NONSTOP stop comparator '+ci(stop,b),section)
    for mode in ['final','final_eq','middle','all']:
        rates=t.stack([d[mode+c] for c in probes],1); avg=rates.mean(1); denom=float(rates.mean(0).abs().mean())
        msg=mode+' '+' '.join(mode+c+'='+fmt(x,True) for c,x in zip(probes,rates.mean(0)))+' mean '+ci(avg,b)+' mean_abs_character_means='+fmt(denom)+' mean_abs_individual='+fmt(t.stack([d['abs_'+mode+c] for c in probes]).mean())+' stop-minus-probe '+ci(stop-avg,b)
        receipt(msg,section); print(msg)
        if mode=='final_eq':
            ratio=abs(float(stop.mean()))/denom; test3=float(stop.mean())<=-.05 and ratio>=2 and interval(resamples(stop-avg,b))[1]<0
            sims=resamples(t.cat((stop[:,None],rates),1),b); lo,hi=interval(sims[:,0].abs()/sims[:,1:].abs().mean(1))
            msg=name+' ratio '+fmt(ratio)+' ['+fmt(lo)+', '+fmt(hi)+']'; receipt(msg,refs); print('exploratory',msg)
    votes=[test1,test2,test3]; line='PANEL votes '+name+' '+' '.join('PASS' if x else 'FAIL' for x in votes); receipt(line,refs); print(line, 'descriptive' if name=='long' else 'scored')
    return votes

def main():
    global stock,muted,W,rw,rk
    inputs=snapshot(); assert inputs[str(weight)]==expected
    print('D191-v independent code; checksums before'); print('\n'.join(k+' '+v for k,v in inputs.items()))
    for p in (weight,Path(WDIR)/'config.json',Path(ROOT)/'daughter.py',lex,corpus,run/'PREREG.md',run/'analyze.py'):
        for s in ('start','end'): receipt(s+' '+p.name+' sha256 '+inputs[str(p)],refs)
    for name in ('short.tsv','matched.tsv','long.tsv','diagnostics.py','poem.txt'): receipt(inputs[str(run/name)],refs)
    initial=refs.split('\nDIAGNOSTICS 2026-12-27')[0]; digest0=hashlib.sha256(initial.encode()).hexdigest(); receipt(digest0,refs); receipt(digest0,(run/'DIAGNOSTICS.md').read_text()); print('primary digest before diagnostics',digest0)
    stock=load(threads=1); muted=load(threads=1); W=stock.W; h='layers.1.heads.1.o'
    assert stock.embed.device.type=='cpu' and t.get_num_threads()==1 and W[h].dtype==t.float64
    muted.W[h]=t.zeros_like(W[h]); print('D191 L1H1 paired on/off residual differencing, CPU',t.__version__,'threads',t.get_num_threads(),'nice',os.nice(0))
    gen=t.Generator().manual_seed(191027); rw=unit(t.randn(128,128,generator=gen)); rk=unit(t.randn(128,64,generator=gen))
    fixed,long=fixed_data(); matched=matched_data()
    votes={}
    for name,fs in [('short',fixed),('long',long),('matched',matched)]:
        print('starting',name,'at seconds',round(time.monotonic()-start,1),file=sys.stderr,flush=True)
        stats,random_means=compute(name,fs); votes[name]=report(name,fs,stats,random_means); sys.stdout.flush()
    print('Model/control checks (max errors):'); print('\n'.join(label+' '+format(val,'.5g') for label,val in sorted(errs.items())))
    print('Summary:',dict(seen)); print('P1 P2 P3 short AND matched', [all(x) for x in zip(votes['short'],votes['matched'])]); assert all(votes['short']+votes['matched'])
    assert seen['stock & zero crossed']==6144 and seen['replayed D53 prefixes']==1024
    print('D191 SUPPORTED 3/3; conflict-only rejected by both agreement histories, cutoff sign and size hold in scored panels. Ratio cutoff is a point rule.')
    poem=stock.generate('~',80,temperature=.85,seed=20261227); assert poem==(run/'poem.txt').read_text(); receipt(poem.replace('\n','⏎'),refs)
    print('Stock poem seed 20261227 reproduced with 80 draws at temperature 0.85, sha256',digest(run/'poem.txt'))
    after=snapshot(); assert after==inputs; print('All input and D191 files unchanged, model end sha256',after[str(weight)])
    print('All independent numerical checks passed, elapsed',round(time.monotonic()-start,3))

if __name__=='__main__':
    with Path('output.txt').open('w',buffering=1) as out, redirect_stdout(out): main()
