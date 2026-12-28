"""D149-v. Independent stock, batched whole-page proof of every stored decoding step.
Run only via campaign dpy. Does not import any code from the run under review.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import os,hashlib,json,math,itertools,contextlib,time
sys.path.insert(0, str(Path.cwd().parents[1]/'tools'))
from common import load, WDIR, torch as t
src=Path('../20261227-burn-D149'); weight=Path(WDIR)/'model.safetensors'
target='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
log=(src/'output.txt').read_text()
seps='。？，！\n~'
wd=t.float64
start=time.monotonic()
def check_hash():
    h=hashlib.sha256(weight.read_bytes()).hexdigest(); print('model.safetensors sha256',h,flush=True); assert h==target

def records(name):
    return [json.loads(line) for line in (src/(name+'.jsonl')).read_text().splitlines()]

def chunks(z,n):
    for j in range(0,len(z),n): yield z[j:j+n]

def batch(pages):
    L=max(map(len,pages)); y=t.tensor([m.encode(x.ljust(L,'~')) for x in pages]); assert not (y==1).any(); return y

def samplep(lp):
    y=lp/.85; y[...,1]=-t.inf; return y.softmax(-1)

def race(shape,gen): return t.empty(shape,dtype=wd).exponential_(generator=gen)

def eligible(s,g):
    if set(s)&set('嗎呀呢誰？') or s[-1] in seps+' ': return False
    w=s.translate(str.maketrans({k:'|' for k in seps})).split('|')[-1].replace(' ','')
    if not 2<=len(w)<=9: return False
    if g=='A': return '我' not in w and ('你' in w or '妳' in w)
    return not any(x in w for x in '你妳我汝君')

def support():
    # Reproduce the generating races for every token on every stored page and check all earlier eligible positions.
    gen=t.Generator().manual_seed(1492701)
    seen=set(); attempts=verified=0; err=0.; prior=[]
    for g in 'AN':
        pages={r['stream']:r for r in prefixes if r['group']==g}; assert len(pages)==2048
        for b in range(0,max(pages)+1,128):
            attempts+=128
            noises=t.stack([race((128,V),gen) for _ in range(36)],1)
            ids=[i for i in range(128) if b+i in pages]; rows=[pages[b+i] for i in ids]; ss=[r['page'] for r in rows]
            if not ss: continue
            x=batch([s+z for s in ss for z in '嗎呀']); p=samplep(m.forward(x))
            # No conditioning on the sampled future: use only causally available token positions.
            l=t.tensor(list(map(len,ss)))
            i=t.arange(len(ss))*2
            pair=p[i,l-1][:,[M,Y]]
            marks=p[t.arange(2*len(ss)),l.repeat_interleave(2)][:,m.encode('。？')].reshape(-1,4)
            err=max(err,(t.cat([pair,marks],1)-t.tensor([r['probs'] for r in rows],dtype=wd)).abs().max().item())
            assert (pair.min(1).values>=.002).all() and (pair.max(1).values<=20*pair.min(1).values).all() and (marks[:,::2]>=.01).all()
            for u,s in enumerate(ss):
                assert s not in seen and s.startswith('~') and 8<=len(s)<=36 and eligible(s,g)
                seen.add(s); plen=len(s)-1
                draws=(p[2*u,:plen]/noises[ids[u],:plen]).argmax(-1)
                assert m.decode(draws.tolist())==s[1:]; verified+=plen
                for k in range(8,len(s)):
                    if eligible(s[:k],g):
                        a=p[2*u,k-1,[M,Y]]
                        if a.min()>=.002 and a.max()<=20*a.min(): prior.append(s[:k])
        print('stream blocks',g,'last included stream',max(pages),'selected',len(pages),flush=True)
    for pp in chunks(prior,32):
        p=samplep(m.forward(batch([s+c for s in pp for c in '嗎呀'])))
        prob=p[t.arange(len(pp)*2),t.tensor(list(map(len,pp))).repeat_interleave(2),m.id['。']].reshape(-1,2)
        assert (prob.min(1).values<.01).all()
    assert err<1e-10 and len(seen)==len(prefixes)==4096
    print('PASS 1492701: selected pages',len(seen),'from allocated streams',attempts,'verified sampled tokens',verified,'earlier particle-supported candidates',len(prior),'max support deviation',err,flush=True)

# Tap stock forward before scatter; do not change any score or hidden state in the model.
stepped={}
def tap(x,name,index):
    y=original_score(x,name,index)
    if name=='pointer': stepped.update(h=x,s=y)
    return y

def diagnostic():
    # Rebuild the *whole* alternate key and update its joint mass via the original odds.
    for kind in ('cue','sham'):
        result=[]
        for rr in chunks(prefixes,24):
            strings=[]; slots=[]; donors=[]
            for r in rr:
                s=r['page']; unique=[]
                for index in reversed(range(len(s))):
                    ch=s[index]
                    if ch in seps+' ' or ch in [z for z,_ in unique]: continue
                    assert '\u4e00'<=ch<='\u9fff'
                    unique.append((ch,index))
                cues=unique[:2] if kind=='cue' else unique[2:4]
                if len(cues)!=2: continue
                for ch,_ in cues:
                    for read in '嗎呀':
                        strings.append(s+read+'。'+ch); slots.append(len(s)); donors.append(unique[1][1])
            if not strings: continue
            cache={}; m.forward(batch(strings),cache)
            j=t.tensor(slots); i=t.arange(len(j)); u=j+2
            h=stepped['h']; orig=stepped['s'][i,u,j]; old=cache['copy'][i,u,j]
            newlead=h[i,t.tensor(donors)]@W['pointer.k'][:H].T
            rest=h[i,j]@W['pointer.k'][H:].T
            q=h[i,u]@W['pointer.q'].T
            new=(q*t.cat((newlead,rest),1)).sum(1)/math.sqrt(D)+W['position.2'][u,j]
            alt=(old.logit()+new-orig).sigmoid()
            result.append(t.stack([orig,new,old,alt],1).reshape(-1,2,2,4).mean(2))
        arr=t.cat(result)
        print('FORCED',kind,'pages',len(arr)); assert f'FORCED {kind} {len(arr)} pages' in log
        for ix,feature in [(0,'logit'),(2,'joint_mass')]:
            u,v=arr[:,:,ix:ix+2].mean(0).tolist()
            z=arr[:,0,ix]-arr[:,1,ix]-arr[:,0,ix+1]+arr[:,1,ix+1]
            a=float(z.mean()); b=1.96*float(z.std())/math.sqrt(len(arr))
            term=(f'{feature} query1 orig {u[0]:.6f} donor {u[1]:.6f} change {u[0]-u[1]:+.6f}; query2 orig {v[0]:.6f} donor {v[1]:.6f} change {v[0]-v[1]:+.6f}; original_minus_donor DiD {a:+.6f} [{a-b:+.6f}, {a+b:+.6f}]')
            print(term,flush=True); assert term in log

arms=['MM','MY','YM','YY','MF','YF','MZ','YZ','MH','MD','YH','YD','MMk','MYk','YMk','YYk']

def proof(group,races,sign,j,aa):
    # For each unique stored trajectory feed the stem, read particle, fixed sign and all
    # but the final draw into stock. Deduplicate equal histories. Future/padding masked by stock.
    # Check *all* argmaxes on every trajectory against its seed; by induction, this proves
    # the same free trajectory without simulating new jobs for each possible divergence.
    table={}; index=[]; levels=[]; goals=[]; tags=[]; runs=[]
    for b,r in enumerate(group):
        assert j==len(r['page'])
        for rep,values in enumerate(r['tails']):
            for k,a in enumerate(aa):
                text=values[k]; seq=r['page']+('嗎' if a.startswith('M') else '呀')+sign+text[:-1]
                n=len(text); num=table.setdefault(seq,len(table))
                index.extend([num]*n); levels.extend(range(n)); tags.extend([k]*n); runs.extend([3*b+rep]*n); goals.extend(m.encode(text))
    ids=batch(list(table)); cache={}; m.forward(ids,cache)
    u=t.tensor(index); loc=t.tensor(levels); arm=t.tensor(tags); r=t.tensor(runs); outcome=t.tensor(goals); pos=loc+j+1
    hit=ids[u,pos]==ids[u,j-1]; source=ids[u,j]; returned=source.clone()
    h=stepped['h']; scores=stepped['s'][u,pos].clone(); now=h[u,pos]
    # Independently reconstruct unnormalised symbol weights by summing exponentials
    # (not normalised pointer probabilities and not logit subtraction).
    vocab=(now@m.unembed.T+W['bias'][pos]).exp()
    for k,name in enumerate(aa):
        which=arm==k; action=name[1]
        if action=='F': scores[which]=-t.inf
        elif action=='Z': scores[which,j]=-t.inf
        elif action=='H': returned[which]=t.where(hit[which],M,Y)
        elif action=='D': returned[which]=t.where(hit[which],Y,M)
        else: returned[which]=M if action=='M' else Y
    cut=arm>=12
    if cut.any():
        query=now[cut]@W['pointer.q'][H:].T; key=h[u[cut],j]@W['pointer.k'][H:].T
        scores[cut,j]=W['position.2'][pos[cut],j]+(key*query).sum(1)/math.sqrt(D)
    labels=ids[u].clone(); labels[:,j]=returned
    agg=vocab.scatter_add(1,labels,scores.exp()); agg[:,1]=0.
    chosen=((agg.log()/.85)-races[r,loc].log()).argmax(-1)
    assert t.equal(chosen,outcome),('failed exact trajectory',sign,j,group[0]['stream'],(chosen!=outcome).sum().item())
    # Rebuild the archived stock diagonal copy-mass records directly from stock.
    d=(arm==0)|(arm==3); cp=cache['copy'][u[d],pos[d],j]; hit=hit[d].double(); b=r[d]//3
    idx=b*2+(arm[d]==3).long()
    obs=t.zeros(len(group)*2,4,dtype=wd).index_add_(0,idx,t.stack([t.ones_like(hit),hit,cp,cp*hit],1)).reshape(-1,2,4)
    e=(t.tensor([row['diag'] for row in group],dtype=wd)-obs).abs().max().item()
    assert e<1e-10,e
    return len(outcome),len(table),obs.sum((0,1)),e

def trajectories(sign):
    period=sign=='。'; aa=arms if period else arms[:6]; gen=t.Generator().manual_seed(1492702 if period else 1492703)
    rows=records('tails-period' if period else 'tails-question')
    expected=sorted([p for p in prefixes if period or min(p['probs'][3],p['probs'][5])>=.01],key=lambda row:len(row['page']))
    assert [{k:v for k,v in r.items() if k not in ('tails','diag')} for r in rows]==expected
    nb=0; n=0; nc=0; emax=0; diag=t.zeros(4,dtype=wd); orig=0; orig_n=0
    for j,bylen in itertools.groupby(rows,key=lambda r:len(r['page'])):
        for group in chunks(list(bylen),6):
            noises=race((3*len(group),16,V),gen)
            if nb%max(1,(len(rows)//6)//13)==0:
                orig+=sum(map(len,group[-1]['tails'][-1])); orig_n+=len(aa)
            count,nseq,e,err=proof(group,noises,sign,j,aa); emax=max(emax,err); diag+=e; n+=count; nc+=nseq
            nb+=1
            if nb%150==0: print('replay',sign,'batch',nb,'verified draws',n,'elapsed',round(time.monotonic()-start,1),flush=True)
    print('ALL TRAJECTORIES PASS',sign,'seed',1492702 if period else 1492703,'pages',len(rows),'policies',aa,'continuations',3*len(rows)*len(aa),'stock histories',nc,'draws',n,'diag max_abs',emax)
    receipt=f'GATE stock full-page paired replay {sign} arms checked {orig_n} draws matched {orig} PASS'
    print('original subsample verified:',receipt,flush=True); assert receipt in log
    a,b,c,d=diag.tolist(); s=f'opportunities pool both steps {a:.0f} matched {b:.0f} ({100*b/a:.3f}%) raw slot joint mass sum {c:.5f} matched {d:.5f} ({100*d/c:.3f}%)'
    print(sign,s,flush=True)
    if period: assert s in log

if __name__=='__main__':
    with open('model.txt','w',buffering=1) as out, contextlib.redirect_stdout(out), t.inference_mode():
        check_hash()
        try:
            try: m=load(threads=1)
            except Exception as err: print('blocked:',repr(err)); raise
            print('torch',t.__version__,'threads',t.get_num_threads(),'nice',os.nice(0),'device',m.embed.device,'dtype',m.embed.dtype)
            assert t.get_num_threads()==1 and os.nice(0)>=15 and m.embed.device.type=='cpu' and m.embed.dtype==wd
            V=len(m.vocab); W=m.W; D=m.c['width']; H=D//2; M,Y=m.encode('嗎呀')
            poem=m.generate('~',80,.85,seed=20261227); assert poem==(src/'poem.txt').read_text() and repr(poem) in log
            print('poem seed=20261227 PASS',repr(poem))
            prefixes=records('prefixes'); support()
            original_score=m._scores; m._scores=tap
            diagnostic(); trajectories('。'); trajectories('？'); print('verification complete')
        finally: check_hash()
    print('model.txt complete')
