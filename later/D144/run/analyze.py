"""D144, 2026-12-27. From the run dir: dispatcher/dpy analyze.py
No serialized models or dictionaries. See PREREG.md. All output files are local.
"""
import sys, os, types, hashlib, time, json, traceback, random, math, gzip
from pathlib import Path
from collections import defaultdict
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
assert Path.cwd()==HERE and HERE.name=='20261227-burn-D144'
os.environ['TMPDIR']=str(HERE)
START=time.monotonic()
OLD=HERE.with_name('20261225-burn-D94')
PSHA='5c38c69b53aef60dc419057db49ef20eeb3562bb4d7a3dafa47680b2beced1b7'
SRC='2da8ae1c9778c417517c3729d999c6bb1f6cae01e8d5d50205acbfd57c51a24a'
def sha(b): return hashlib.sha256(b).hexdigest()
def digest(p): return sha(Path(p).read_bytes())
assert not any(p.is_symlink() for p in HERE.iterdir())
assert digest('PREREG.md')==PSHA and digest(OLD/'analyze.py')==SRC
# D94's cwd guard, path setup and open('output.txt') now refer ONLY to this run.
# No __main__, no output in D94. Reuse exact reader, blocks, update loop and pursuit.
d=types.ModuleType('pinned_d94'); sys.modules[d.__name__]=d
d.__file__=__file__
exec(compile((OLD/'analyze.py').read_bytes(),'<pinned D94>','exec'),d.__dict__)
t=d.t; F64=t.float64; log=d.say
P=2048; L=80; SEED=144270000; K=640; BOOT=2000
SIGNS='~ \n。'; LABELS=['Tilde','White']; FITS=['A','B']
CONTROLS=['ReLU','RandA','RandB']; BANKS=FITS+CONTROLS
FIXED={'A':[71,131], 'B':[217,54]}

def stamp(msg): log(f'[{time.monotonic()-START:.1f}s]',msg)
def entry(*parts): log(*parts,quiet=True)
def vals(row): return ','.join(f'{float(x):.5f}' for x in row)
def bits(x): return sha(bytes(x.contiguous().clone().untyped_storage()))
def frozen_sum(dictionaries):
    return {name:[bits(u) for u in pair] for name,pair in dictionaries.items()}
def f5(x): return f'{float(x):.5f}'
def frac(n,m): return f5(n/m) if m else 'NA'
def cols(a): return d.centered(a)
def ishan(ch): return '\u4e00'<=ch<='\u9fff'

def anchor():
    global m, signs
    log('D144 Which 我 opens the line? 2026-12-27. Frozen D94 final-state codes vs actual ReLUs and frozen state codes. CPU only.')
    log('PREREG.md sha256',digest('PREREG.md'),'analyze.py sha256',digest(__file__),'D94 source sha256',SRC)
    log('weights start sha256',digest(d.WEIGHTS)); assert digest(d.WEIGHTS)==d.WSHA
    try: m=d.m=d.load(threads=1)
    except Exception as exc: log('blocked:',repr(exc)); raise
    assert t.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==F64
    log('torch',t.__version__,'nice',os.nice(0),'CPU threads',t.get_num_threads(),'vocab',len(m.vocab),'width',m.c['width'],'layers',m.c['layers'],'atoms=256 max support=6')
    d.TAGS=(m.W['descriptors'][:96].T>.3).double()
    signs=t.tensor([m.id[c] for c in SIGNS]); assert 1 not in signs and len(set(signs.tolist()))==4
    log('Separator order ~ space newline 。 ids',signs.tolist())
    d.code_gate(); rows=d.pages(); d.forward_gates(rows)
    assert len(set(map(tuple,rows.tolist())))==len(rows)
    A,B,T=[d.block(q) for q in rows.split(d.P)]
    stamp('replaying fit A/B on old poems only')
    ma,da,za=d.learn(A,9401); mb,db,_=d.learn(B,9402)
    D={'A':(ma,da),'B':(mb,db),'RandA':(ma,d.draw(A.x-ma,9401)),'RandB':(mb,d.draw(B.x-mb,9402))}
    del B
    za=za[:,FIXED['A']]; ba=d.encode(A.x-mb,db)
    partners=(cols(za).T@cols(ba)).argmax(1).tolist()
    assert partners==FIXED['B']; del ba,A
    den=(T.x.double()-ma.double()).square().sum()
    old={'ReLU':T.a}
    for name,(mean,basis) in D.items():
        z=old[name]=d.encode(T.x-mean,basis)
        fve=1-(T.x.double()-(mean+z@basis).double()).square().sum()/den
        log('old T check',name,'FVE='+f5(fve))
        if name!='RandB': assert f5(fve)=={'A':'0.92783','B':'0.92971','RandA':'0.82584'}[name]
    r=(cols(old['A'][:,FIXED['A']])*cols(old['B'][:,FIXED['B']])).sum(0)
    assert vals(r)=='0.98497,0.92823'
    for i,a in enumerate(FIXED['A']):
        idx=old['A'][:,a].topk(100).indices
        counts=(T.rows[:,:-1].flatten()[idx,None]==signs).sum(0).tolist()
        assert (T.c[idx]==m.id['我']).all() and counts==[[100,0,0,0],[0,92,8,0]][i]
        log(f'ANCHOR old selected peaks NOT recall A{a} B{partners[i]} r={r[i]:.5f} top100 我=100 previous ~ space newline 。 =',counts)
    log('D94 REPLAY PASS. Calibration = old T interior only, original prompts excluded.')
    return rows,D,old

def panel(rows):
    cur=rows[:,2:].flatten(); prev=rows[:,1:-1].flatten()
    cnt=t.stack([v.bincount(minlength=384) for v in (cur,cur[prev==signs[0]],cur[(prev==signs[1])|(prev==signs[2])])],1)
    x=cnt.double().log1p(); goal=x[m.encode('我你')].mean(0)
    dist=(x-goal).square().sum(1)
    eligible=[i for i,c in enumerate(m.vocab) if ishan(c) and not d.TAGS[i,5]]
    other=sorted(eligible,key=lambda i:(float(dist[i]),i))[:4]
    chars='我你吾妳'+m.decode(other)
    assert len(set(chars))==8 and m.decode(m.encode(chars))==chars and 1 not in m.encode(chars)
    log('PANEL old A+B interior counts current, ~, whitespace; rank by squared log-count distance to midpoint:',chars)
    for ch in chars:
        i=m.id[ch]; log(ch, cnt[i].tolist(), 'squaredDistance='+f5(dist[i]),'pronounTag='+str(int(d.TAGS[i,5])))
    return chars

def labels(rows,ch):
    c=rows[:,2:]==m.id[ch]; v=rows[:,1:-1]
    return t.stack((c&(v==signs[0]),c&((v==signs[1])|(v==signs[2]))),-1)

def calibrate(x,truth,fixed=None,conditional=False):
    """Exhaustive search at distinct positive cutoffs. Reuse ordering for both events.
    Evaluate at the END of each tie block. Tuple tie-break: larger cutoff, smaller id.
    """
    assert x.shape[0]==truth.shape[0] and x.shape[1]==256 and (x>=0).all()
    selected=(truth.any(1)) if conditional else None
    y=truth if selected is None else truth[selected]; p=y.sum(0)
    assert (p>0).all() and not y.all(1).any()
    best=[(-math.inf,0.,0)]*2
    candidates=fixed if fixed is not None else range(256)
    for j in candidates:
        a=x[:,j] if selected is None else x[selected,j]
        use=t.where(a>0)[0]
        if not len(use): continue
        sort,ix=a[use].sort(descending=True)
        end=t.where(t.cat((sort[1:]!=sort[:-1],t.tensor([True]))))[0]
        # All support in positives-only sort; tied values included as a whole.
        tp=y[use[ix]].long().cumsum(0)[end].double(); n=(end+1).double()[:,None]
        obj=tp/p-(n-tp)/(len(y)-p) if conditional else (2*tp)/(p+n)
        for direction in range(2):
            if fixed is not None and j!=fixed[direction]: continue
            k=int(obj[:,direction].argmax()); trial=(float(obj[k,direction]),float(sort[end[k]]),-j)
            if trial>best[direction]: best[direction]=trial
    picks=[]
    for i,(score,cut,nj) in enumerate(best):
        assert cut>0 and math.isfinite(score)
        v=x[:,-nj] if selected is None else x[selected,-nj]
        hit=v>=cut; nt=int(hit.sum()); tp=int((hit&y[:,i]).sum()); nn=int(p[i])
        check=tp/nn-(nt-tp)/(len(y)-nn) if conditional else 2*tp/(nn+nt)
        assert abs(score-check)<1e-9 and nt>0
        picks.append(dict(id=-nj,cut=cut,score=score,truth=nn,calls=nt,tp=tp))
    return picks

def lock(rows,D,old):
    chars=panel(rows[:2*d.P]); cal=rows[2*d.P:]
    Y={ch:labels(cal,ch).reshape(-1,2) for ch in '我你'}
    for ch,y in Y.items(): log('Old calibration',ch,len(y),'positives ~,white',y.sum(0).tolist())
    specs={}
    for bank in BANKS:
        a=old.pop(bank).view(d.P,L,256)[:,1:].reshape(-1,256)
        for mode in (['joint','you'] if bank in FITS else ['joint','sep']):
            name=bank if mode=='joint' else bank+'-'+mode
            ch='你' if mode=='you' else '我'
            pair=calibrate(a,Y[ch],FIXED.get(name),conditional=(mode=='sep'))
            specs[name]=dict(bank=bank,ch=ch,mode=mode,pair=pair)
            for direction,det in zip(LABELS,pair):
                uid=d.neuron(det['id']) if bank=='ReLU' else str(det['id'])
                log(f"LOCK {name:11s} {direction:6s} target={ch} unit={uid} >= {det['cut']:.10g} old{'J' if mode=='sep' else 'F1'}={det['score']:.5f} tp/calls={det['tp']}/{det['calls']} truth={det['truth']}")
            log('LOCK',name,'sameUnit',pair[0]['id']==pair[1]['id'])
    packed=dict(chars=chars,specs=specs,meansAndBases=frozen_sum(D),prereg=PSHA,source=SRC,calibration='D94 T positions 2..80')
    content=json.dumps(packed,ensure_ascii=False,sort_keys=True,indent=2)+'\n'
    path=Path('freeze.json')
    if path.exists(): assert path.read_text()==content
    else: path.write_text(content)
    log('FROZEN before generating any fresh poems: freeze.json sha256',digest(path), 'means and bases',packed['meansAndBases'])
    return chars,specs,digest(path)

def generate(seeds):
    """Incremental float64 stock sampler. Cache shifted keys/values like D70.
    Independent original torch.multinomial stream per poem, including temperature.
    """
    W=m.W; b=len(seeds); page=t.zeros(b,L+1,dtype=t.long)
    gs=[d.gen(s) for s in seeds]
    kv={}
    def attend(h,name,i,j):
        q=h@W[name+'.q'].T; k=h@W[name+'.k'].T
        if j==0:
            kv[name]=(t.zeros(b,L+1,128,dtype=F64),t.empty(b,L,128,dtype=F64))
        key,value=kv[name]
        key[:,j+1,:64]=k[:,:64]; key[:,j,64:]=k[:,64:]
        scores=t.bmm(key[:,:j+1],q[:,:,None]).squeeze(2)/(128**0.5)+W[f'position.{i}'][j,:j+1]
        if name=='pointer': return scores
        value[:,j]=h@W[name+'.v'].T
        return t.bmm(scores.softmax(-1)[:,None,:],value[:,:j+1]).squeeze(1)@W[name+'.o'].T
    for j in range(L):
        x=m.embed[page[:,j]]
        for layer in range(2):
            h=d.rms_norm(x); base=f'layers.{layer}'
            x=x+(attend(h,base+'.heads.0',0,j)+attend(h,base+'.heads.1',1,j))
            x=x+(d.rms_norm(x)@W[base+'.first'].T).relu()@W[base+'.second'].T
        x=d.rms_norm(x)
        s=attend(x,'pointer',2,j); logits=x@m.unembed.T+W['bias'][j]
        both=t.cat((logits,s),-1).softmax(-1)
        lp=(both[:,:384]+t.zeros_like(logits).scatter_add_(1,page[:,:j+1],both[:,384:])).log()
        lp[:,1]=-t.inf
        page[:,j+1]=t.cat([t.multinomial(p,1,generator=g) for g,p in zip(gs,(lp/.85).softmax(-1))])
    return page

def read_selected(x,relu,D,specs):
    # Only retain the locked columns. No threshold sweep on test.
    ret={}
    for bank in BANKS:
        if bank=='ReLU': z=relu
        else:
            mu,basis=D[bank]; z=d.encode(x-mu,basis)
        for name,spec in specs.items():
            if spec['bank']==bank:
                ret[name]=z[:,[e['id'] for e in spec['pair']]].clone()
    return t.stack([ret[k] for k in specs],1)

def stock(old,D,specs):
    stamp(f'GENERATE fresh seeds={SEED}..{SEED+P-1} stock pointer on n={P} prompt=~ length=80 temperature=0.85')
    pages=t.cat([generate(range(SEED+i,SEED+min(i+64,P))) for i in range(0,P,64)])
    prior=set(map(tuple,old.tolist())); test=set(map(tuple,pages.tolist()))
    assert len(test)==P and not (test&prior) and pages.shape==(P,81)
    assert (pages[:,0]==m.id['~']).all() and not (pages==1).any()
    for i in (0,511,1024,P-1):
        assert m.decode(pages[i])==m.generate('~',L,temperature=.85,seed=SEED+i)
    log('stock direct generate=4/4 distinct',len(test),'old/new identical poems',len(test&prior),'fresh id sha256',bits(pages))
    stamp('stock replay draws and reading natural states')
    out=[]; mismatches=0
    for i,r in enumerate(pages.split(16)):
        lp=m.forward(r)[:,:-1]; lp[:,:,1]=-t.inf
        for j,q in enumerate((lp/.85).softmax(-1)):
            g=d.gen(SEED+16*i+j)
            ss=t.cat([t.multinomial(p,1,generator=g) for p in q])
            mismatches+=int((ss!=r[j,1:]).sum())
        x,u=d.extract(r)
        z=read_selected(x[:,1:].flatten(0,1).float(),u[:,1:].flatten(0,1).float(),D,specs)
        out.append(z.view(len(r),L,len(specs),2))
    log(f'STOCK all-draw replay mismatches={mismatches}/{P*L} natural interior positions={P*(L-1)} t=2..80; prompt-following t=1 positions={P} kept separate')
    assert mismatches==0
    return pages,t.cat(out)

def forced(rows,chars,D,specs):
    rng=random.Random(14401); ss=[]; texts=[m.decode(row) for row in rows]
    for i,s in enumerate(texts):
        want_han=len(ss)%2
        ok=[j for j in range(12,71) if (ishan(s[j]) if want_han else s[j]=='。')]
        if ok: ss.append((i,rng.choice(ok)))
        if len(ss)==K: break
    assert len(ss)==len(set(i for i,j in ss))==K
    assert all((texts[i][j]=='。' if k%2==0 else ishan(texts[i][j])) for k,(i,j) in enumerate(ss))
    prefixes=[texts[i][:j+1] for i,j in ss]
    pairs=t.tensor([[m.id[s],m.id[ch]] for ch in chars for s in SIGNS])
    n=len(pairs); x=t.empty(K,n,128); u=t.empty(K,n,256)
    assert n==len(chars)*4
    maxgap=0.; gates=0
    stamp(f'FORCE prefixes={K} arms={len(chars)}x4, states={K*n}; unique prefixes={len(set(prefixes))} strata 。={K//2},Han={K//2}')
    # Exactly the same prefix tensor across all arms. No padding, no later tokens.
    for k,(i,j) in enumerate(ss):
        data=t.cat((rows[i,:j+1].expand(n,-1),pairs),1)
        assert (data[:,:-2]==rows[i,:j+1]).all() and (data[:,-2:]==pairs).all()
        h,a=d.extract(data); x[k]=h[:,-1]; u[k]=a[:,-1]
        if k in (0,1,K-2,K-1):
            for l,(c,s) in enumerate((c,s) for c in chars for s in SIGNS):
                ref=t.tensor([m.encode(prefixes[k]+s+c)])
                cache={}; lp=m.forward(ref,cache)
                xr,ar=d.extract(ref)
                delta=max(float((xr[0,-1]-h[l,-1]).abs().max()),float((ar[0,-1]-a[l,-1]).abs().max()),
                          float((d.logp(h[l:l+1],ref)-lp).abs().max()),float((t.cat([cache[f'layers.{j}.mlp'] for j in range(2)],-1)[0,-1]-a[l,-1]).abs().max()))
                maxgap=max(maxgap,delta); gates+=1
        if (k+1)%160==0: stamp(f'forced pages read={k+1}/{K}')
    log('Forced direct prefix/state, ReLU, stock readout gates',gates,'max gap',maxgap)
    assert maxgap<1e-8
    code=read_selected(x.flatten(0,1),u.flatten(0,1),D,specs).view(K,len(chars),4,len(specs),2)
    with open('prefixes.tsv','w') as f:
        print('number\tseed\tlast_retained_index\tstratum\tprefix_sha256',file=f)
        for k,(i,j) in enumerate(ss): print(k,SEED+i,j,'Han' if k%2 else '。',sha(prefixes[k].encode()),sep='\t',file=f)
    return code

def bootstrap(n,seed,strata=False):
    v=t.randint(n//2 if strata else n,(BOOT,n),generator=d.gen(seed))
    if strata: v=2*v+t.arange(n)%2
    w=t.zeros(BOOT,n,dtype=F64).scatter_add_(1,v,t.ones_like(v,dtype=F64))
    assert (w.sum(1)==n).all()
    if strata: assert (w[:,::2].sum(1)==n//2).all()
    return w

def ci(bs):
    assert t.isfinite(bs).all()
    return t.quantile(bs.double(),t.tensor([.025,.975],dtype=F64),dim=0)
def interval(bs):
    q=ci(bs); return f'[{q[0]:.5f}, {q[1]:.5f}]'
def est(x,bs): return f'{x:.5f} {interval(bs)}'
def ratio(x,y): return x/y.clamp_min(1)
def cutoff(spec): return t.tensor([a['cut'] for a in spec['pair']])

def coverage(pages,nat,specs,chars):
    log('H NATURAL event calls over the entire interior. P=precision R=recall. First character always separate. Fractions 0..1. Counts raw.')
    w=bootstrap(P,14402); scores={}; good=True
    c=pages[:,2:]; p=pages[:,1:-1]
    for b,(name,spec) in enumerate(specs.items()):
        primary=name in FITS; ch=spec['ch']; target=labels(pages,ch)
        raw=nat[:,1:,b,:]; pred=raw>=cutoff(spec); nonzero=raw>0
        total=target.sum(1); calls=pred.sum(1); tp=(target&pred).sum(1)
        sums=t.cat((total,calls,tp),1).double()
        actual=sums.sum(0); bs=w@sums
        assert ((tp<=total)&(tp<=calls)).all()
        def metrics(counts):
            n,a,z=counts.chunk(3,-1)
            return ratio(z,a),ratio(z,n),ratio(2*z,n+a)
        pr,re,f=metrics(actual); bp,br,bf=metrics(bs)
        if primary:
            good&=bool((total.sum(0)>=100).all() and (pr>=.70).all() and (re>=.70).all() and (ci(bp)[0]>.50).all() and (ci(br)[0]>.50).all())
        old=target.sum((0,1)); assert (old>0).all()
        for h,tag in enumerate(LABELS):
            a=int(actual[h]); n=int(actual[2+h]); z=int(actual[4+h]); nz=int(nonzero[:,:,h].sum()); zn=int((target[:,:,h]&nonzero[:,:,h]).sum())
            assert z==int((pred[:,:,h]&target[:,:,h]).sum()) and z<=zn
            log(f'H {name:11s} {tag}→{ch} true={a} called={n} tp={z} miss={a-z} fp={n-z} P={est(pr[h],bp[:,h])} R={est(re[h],br[:,h])} F1={est(f[h],bf[:,h])} nonzero P={frac(zn,nz)} R={frac(zn,a)} hits={zn}/{nz}')
        scores[name]=(f.mean(),bf.mean(1))
        log('H macroF1',name,est(*scores[name]))
        for char in chars:
            subset=c==m.id[char]
            pieces=[(p==s)&subset for s in signs]; pieces.append(subset&~t.stack(pieces).any(0))
            assert sum(int(mask.sum()) for mask in pieces)==int(subset.sum())
            for k,mask in enumerate(pieces):
                n=int(mask.sum()); z=pred[mask].sum(0); nz=nonzero[mask].sum(0)
                key=['tilde','space','newline','stop','else'][k]
                msg=f'CELL {name:11s} {char} prev={key:7s} n={n} T={int(z[0])}/{n} ({frac(int(z[0]),n)}) W={int(z[1])}/{n} ({frac(int(z[1]),n)}) nonzero={int(nz[0])},{int(nz[1])}'
                if char==ch and n and k<=2:
                    pair=t.stack([mask.sum(1),(mask&pred[:,:,int(k>0)]).sum(1)],1)
                    cnt,hits=(w@pair.double()).T
                    if (cnt>0).all(): msg+=' intendedR_CI='+interval(hits/cnt)
                entry(msg)
            # Prompt is a single causal input per target, no intervals.
            mask=pages[:,1]==m.id[char]; n=int(mask.sum()); z=nat[:,0,b][mask]
            if n:
                assert (z-z[:1]).abs().max()<1e-4
                hit=(z>=cutoff(spec)).sum(0)
                entry(f'PROMPT {name:11s} ~{char} n={n} first raw={vals(z[0])} called T={int(hit[0])}/{n} W={int(hit[1])}/{n}')
            else: entry(f'PROMPT {name:11s} ~{char} n=0')
    log('H', 'PASS' if good else 'FAIL','both fits both labels P,R>=0.70 lower>0.50 at least 100 positives')
    return scores,good

def event_stats(z,call):
    # order ~, space, newline, full-stop; units T,W
    yt=call[...,0]&~call[...,1]; yw=call[...,1]&~call[...,0]
    s=yt[...,0]&yw[...,1]; n=yt[...,0]&yw[...,2]; sw=s&n
    none=~call[...,3,:].any(-1)
    raw=t.stack([z[...,0,0]-z[...,1,0],z[...,0,0]-z[...,2,0],z[...,1,1]-z[...,0,1],z[...,2,1]-z[...,0,1]],-1)
    assert (sw<=s).all() and (sw<=n).all()
    return t.cat((raw,raw.mean(-1,keepdim=True),t.stack((sw,s,n,none),-1).double()),-1)

def controls():
    toy=t.tensor([[[[1.,0.],[0.,1.],[0.,1.],[0.,0.]]]],dtype=F64).expand(7,8,4,2).clone()
    joint=toy.clone(); joint[:,1:]=0
    cur=joint[:,:,:1].expand_as(toy)
    def swaps(x): return event_stats(x,x>0)[:,:,5]
    assert (swaps(toy)==1).all() and (swaps(cur)==0).all()
    assert (swaps(joint)[:,0]==1).all() and (swaps(joint)[:,1:]==0).all()
    assert (swaps(joint.flip(-1))==0).all()
    # Tie-handling check: tied 1s must not be counted as separable, max F1 .8.
    x=t.zeros(4,256); x[:,0]=t.tensor([1.,1.,2.,0.]); x[:,1]=t.tensor([2.,2.,0.,3.])
    y=t.tensor([[True,False],[False,True],[True,False],[False,True]])
    picks=calibrate(x,y,[0,1]); assert picks[0]['score']==.8 and picks[0]['calls']==3
    log('POWER known joint-only swaps at 我, no others; current-only and reversed never swap, separator-only swaps on all; exhaustive cutoff ties PASS.')

def exchange(Z,chars,specs):
    log('E/X FORCED. Raw and call order ~ space newline 。; Δ1..4 = T~−TS, T~−TN, WS−W~, WN−W~. D=average. Secondary Δstop=T~−T。,WS−W。,WN−W。. Strict swap requires both exclusive switches.')
    w=bootstrap(K,14403,True)/K; scores={}; E=True; X=True; Stop=True; transfer=set(chars[1:]);
    for b,(name,spec) in enumerate(specs.items()):
        z=Z[:,:,:,b,:].double(); a=z>=cutoff(spec); r=event_stats(z,a)
        avg=r.mean(0); boot=(w@r.flatten(1)).view(BOOT,len(chars),-1)
        ref=chars.index(spec['ch']); scores[name]=(avg[ref,5],boot[:,ref,5]); main=name in FITS
        if main:
            E&=bool((ci(boot[:,0,:4])[0]>0).all() and avg[0,5]>=.70 and ci(boot[:,0,5])[0]>.50)
            Stop&=bool(avg[0,8]>=.70)
        for j,ch in enumerate(chars):
            v=avg[j]; q=boot[:,j]; ra=z[:,j].mean(0); calls=a[:,j].double().mean(0)
            delta=v[4]-.5*avg[ref,4]; db=q[:,4]-.5*boot[:,ref,4]
            if main and j:
                X&=bool(v[5]<.20 and ci(db)[1]<0)
                if not bool(v[5]>=.70 and ci(q[:,5])[0]>.50 and ci(db)[0]>0): transfer.discard(ch)
            rate=frac(float(v[4]),float(avg[ref,4]))
            log(f'PAIR {name:11s} {ch} swap={int(r[:,j,5].sum())}/{K} {est(v[5],q[:,5])} S={v[6]:.5f} N={v[7]:.5f} neitherStop={v[8]:.5f} D={est(v[4],q[:,4])} ratioD={rate} halfGap={est(delta,db)}',quiet=(ch!=spec['ch']))
            entry(f'RAW  {name:11s} {ch} T={vals(ra[:,0])} W={vals(ra[:,1])} callsT={vals(calls[:,0])} callsW={vals(calls[:,1])}')
            entry(f'DIFF {name:11s} {ch} '+' '.join(f'Δ{i+1}={est(v[i],q[:,i])}' for i in range(4))+f' strictRawWins={vals((r[:,j,:4]>0).double().mean(0))} Δstop={vals([ra[0,0]-ra[3,0],ra[1,1]-ra[3,1],ra[2,1]-ra[3,1]])}')
            for g,s in enumerate(['。','Han']):
                group=r[g::2,j,:]; sub=group.mean(0)
                entry(f'STRATUM {name:11s} {ch} after={s} swap={int(group[:,5].sum())}/{len(group)} {sub[5]:.5f} D={sub[4]:.5f} Δ1..4={vals(sub[:4])} neitherStop={sub[8]:.5f}')
    log('E','PASS' if E else 'FAIL','raw lower bounds positive and both fits strict swap >=0.70 lower>0.50. Secondary neither on 。 >=0.70',Stop)
    log('X','PASS' if E and X else ('FAIL' if E else 'UNRESOLVED'), 'narrow rule. Full transfer:',(''.join(sorted(transfer)) or 'none') if E else 'not assessed')
    return scores,E,E and X

def compare(h,e):
    good=True
    for fit in FITS:
        for ctrl in CONTROLS+[c+'-sep' for c in CONTROLS]:
            for metric,stat in [('macroF1',h),('swap',e)]:
                gap=stat[fit][0]-stat[ctrl][0]; bs=stat[fit][1]-stat[ctrl][1]
                ok=bool(gap>=.05 and ci(bs)[0]>0)
                if ctrl in CONTROLS: good&=ok
                log('B' if ctrl in CONTROLS else 'Stress',fit,'minus',ctrl,metric,est(gap,bs),'bar',ok)
    log('B','PASS' if good else 'FAIL','both fits exceed each joint comparator on both metrics by >=0.05 lower>0')
    return good

def save_values(pages,nat,Z,specs,chars):
    # Small tabular audit trail, no parameters. Include all fresh positions incl. first.
    with gzip.open('natural.tsv.gz','wt',encoding='utf8') as f:
        print('seed\tt\tprev_id\tcurrent_id\t'+'\t'.join(n+'_'+x for n in specs for x in 'TW'),file=f)
        for k,(row,col) in enumerate(zip(pages.tolist(),nat.flatten(2))):
            for j,a in enumerate(col.tolist(),1):
                print(f'{SEED+k}\t{j}\t{row[j-1]}\t{row[j]}\t'+'\t'.join(format(x,'.9g') for x in a),file=f)
    with gzip.open('forced.tsv.gz','wt',encoding='utf8') as f:
        print('prefix\ttarget\tsign_id\t'+'\t'.join(n+'_'+x for n in specs for x in 'TW'),file=f)
        for i,vec in enumerate(Z.flatten(3)):
            for ch,cells in zip(chars,vec.tolist()):
                for sign,a in zip(signs.tolist(),cells): print(f'{i}\t{ch}\t{sign}\t'+'\t'.join(format(x,'.9g') for x in a),file=f)
    for path in ('natural.tsv.gz','forced.tsv.gz','prefixes.tsv'): log('tsv',path,'sha256',digest(path))

def main():
    rows,D,old=anchor(); controls()
    chars,specs,fingerprint=lock(rows,D,old)
    pages,nat=stock(rows,D,specs)
    Z=forced(pages,chars,D,specs)
    stamp('scoring locked choices; 2000 paired whole-poem resamples, percentile CI95=95%, forced stratified by prior 。/Han')
    h,H=coverage(pages,nat,specs,chars); e,E,X=exchange(Z,chars,specs)
    B=compare(h,e)
    save_values(pages,nat,Z,specs,chars)
    poem=m.generate('~',80,temperature=.85,seed=20261227)
    Path('poem.txt').write_text(poem+'\n'); log('Ritual only seed=20261227:',poem)
    locked=json.loads(Path('freeze.json').read_text())
    assert locked['specs']==specs and locked['chars']==chars and locked['meansAndBases']==frozen_sum(D)
    assert digest('freeze.json')==fingerprint and digest('PREREG.md')==PSHA and digest(OLD/'analyze.py')==SRC
    log('Frozen fits and choices, PREREG and D94 source unchanged PASS')
    log('weights end sha256',digest(d.WEIGHTS)); assert digest(d.WEIGHTS)==d.WSHA
    n=sum((E,H,X,B)); verdict='SUPPORTED' if n==4 else 'PARTIALLY SUPPORTED' if n else 'REFUTED'
    stamp(f'VERDICT D144 {verdict} {n}/4 E={E} H={H} X={X if E else "unresolved"} B={B}; weights unchanged')
if __name__=='__main__':
    try: main()
    except Exception:
        log('STOP',traceback.format_exc(),'weights sha256',digest(d.WEIGHTS)); raise
    finally: d.OUT.close()
