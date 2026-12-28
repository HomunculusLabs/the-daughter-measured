"""D174, from this directory: dispatcher/dpy analyze.py
All scores are contrasts between two old positions, not next-token differences.
"""
import sys
sys.dont_write_bytecode = True
import csv, hashlib, itertools, json, math, os, random, statistics, time, gzip
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from copy import copy
import torch
from torch.nn.functional import linear
sys.path.insert(0,str(Path('../../tools').resolve()))
from common import load, WDIR
from daughter import rms_norm as norm

WEIGHT = Path(WDIR)/'model.safetensors'
EXPECTED = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
BASE, N, EXTRA, T, B, BOOT = 2717400000,64,256,79,32,4096
DT = torch.float64
ROOT = Path.cwd()
start = time.monotonic()
comb = itertools.combinations
ERR = defaultdict(float)
N_ORACLE = N_END = 0

def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def now(): return datetime.now().astimezone().isoformat(timespec='seconds')
def progress(*s): print('elapsed %.1fs'%(time.monotonic()-start),*s,flush=True)
def log(*s):
    with open('output.txt','a',encoding='utf8') as f: print(*s,file=f)
def check(k,x):
    y = x.abs().max().item()
    assert math.isfinite(y) and y<=1e-9,(k,y)
    ERR[k] = max(ERR[k],y)
def js(a): return json.dumps(a,ensure_ascii=False,separators=(',',':'))
def fmt(x): return f'{x:.6f}'
def pct(x): return f'{100*x:.3f}%'
def lab(g): return ''.join(SHOW[i] for i in g)

def design(m):
    global SHOW, HAN, SIGNS, CNT, SIM, CLASS, TAG, BLOCKS
    SHOW = [{'\n':'⏎',' ':'␣'}.get(c,c) for c in m.vocab]
    cnt0 = m.W['bias'][0].exp()*57714/384
    CNT = (cnt0.round().long()-1).tolist()
    assert sum(CNT)==57330 and (cnt0-cnt0.round()).abs().max()<.02 and min(CNT)==0
    HAN = [i for i,c in enumerate(m.vocab) if '\u4e00'<=c<='\u9fff' and CNT[i]>0]
    SIGNS = m.encode('~。\n？！， ')
    assert len(set(SIGNS))==7 and 1 not in SIGNS
    D = m.W['descriptors'].T.contiguous()
    CLASS = [tuple(r) for r in D.tolist()]
    TAG = [v[:96] for v in CLASS]
    groups = defaultdict(list)
    for i,v in enumerate(CLASS):
        if i!=1: groups[v].append(i)
    duplicates = [g for g in groups.values() if len(g)>1]
    assert all(set(g) in [set(z) for z in duplicates] for g in (SIGNS[:5],SIGNS[5:]))
    hn = [e for g in duplicates for e in comb(g,2) if all(a in HAN for a in e)]
    assert hn
    singles = [i for i in HAN if all(i not in p for p in hn)]
    unit = D/D.norm(dim=1,keepdim=True)
    SIM = (unit@unit.T).tolist()
    assert all(math.isfinite(SIM[a][b]) for a,b in comb(HAN,2))
    med = statistics.median(SIM[a][b] for a,b in comb(HAN,2))
    maximum = {a:max(SIM[a][b] for b in singles if b!=a) for a in singles}
    bysim = lambda p:(-SIM[p[0]][p[1]],*p)
    near = sorted([(a,b) for a,b in comb(singles,2) if SIM[a][b]>=min(maximum[a],maximum[b])-1e-12],key=bysim)
    log('D17 counts: round(exp(bias)*57714/384)-1, sum',sum(CNT),'positive Han',len(HAN),'duplicate full 128-row groups except ＊',*[lab(g) for g in duplicates])
    log('exact Han edges',len(hn),*[lab(g) for g in hn],'positive non-twins',len(singles),'one-sided nearest edges',len(near),'all positive Han median cosine',fmt(med))
    def join(e,others,used):
        for f in others:
            if not set(f).isdisjoint(used) or not set(e).isdisjoint(f): continue
            opts = []
            for (a,b),(c,d) in itertools.product([e,e[::-1]],[f,f[::-1]]):
                r = max(CNT[b],CNT[d])/min(CNT[b],CNT[d])
                if r<=1.10 and max(SIM[a][d],SIM[c][b])<=med: opts.append((r,(a,b,c,d)))
            if opts: return min(opts)[1]
    blocks,used = [],set()
    for j,e in enumerate(near):
        if set(e)&used: continue
        block = join(e,near[j+1:],used)
        if block:
            blocks.append(block); used.update(block)
            if len(blocks)==36: break
    assert len(used)==4*len(blocks) and blocks
    exact = []
    for e in hn:
        h = join(e,near,set()) or join(e,sorted(comb(singles,2),key=bysim),set())
        assert h,('no count match',e)
        exact.append(h)
    signs = [tuple(SIGNS[i] for i in ix) for ix in ((0,1,2,3),(0,2,1,4),(0,3,2,4),(0,4,1,3),(1,2,3,4))]
    assert len({frozenset(e) for h in signs for e in (h[:2],h[2:])})==10
    punct = [tuple(SIGNS[5:]+SIGNS[:2])]
    BLOCKS = dict(main=blocks,exact=exact,sign=signs,punct=punct)
    log('Main nonoverlap blocks',len(blocks),'near pairs',2*len(blocks),'far pairs',2*len(blocks),'distinct cues',len(used),'min blocks 20, cap 36. Distant = cosine <= median, count ratio <=1.10 at replaced endpoint.')
    for kind,ww in [('main',blocks),('exact',exact)]:
        nn,ff,rat = [],[],[]
        for a,b,c,d in ww:
            r=max(CNT[b],CNT[d])/min(CNT[b],CNT[d]); rat.append(r)
            assert r<=1.1 and max(SIM[a][d],SIM[c][b])<=med
            assert sorted((CNT[a],CNT[b],CNT[c],CNT[d]))==sorted((CNT[a],CNT[d],CNT[c],CNT[b]))
            nn.extend([SIM[a][b],SIM[c][d]]); ff.extend([SIM[a][d],SIM[c][b]])
            if kind=='main':
                for i,j in [(a,b),(c,d)]: assert SIM[i][j]>=min(maximum[i],maximum[j])-1e-12
            else:
                log('Han twin',lab((a,b)),CNT[a],CNT[b],'matched distant',lab((a,d)),CNT[a],CNT[d],'companion',lab((c,d)),CNT[c],CNT[d])
        log(kind,'cosine min/mean/max close incl companion',*[fmt(z(nn)) for z in [min,statistics.mean,max]],'far',*[fmt(z(ff)) for z in [min,statistics.mean,max]],'count ratio mean/max',fmt(statistics.mean(rat)),fmt(max(rat)),'exact count swaps',sum(r==1 for r in rat),'of',len(ww))
    with open('blocks.tsv','w') as f:
        print('panel\tblock\tAB\tCD\tA\tB\tC\tD\tnA\tnB\tnC\tnD\tcosAB\tcosCD\tcosAD\tcosCB\tmatchRatioBD',file=f)
        for k,ww in BLOCKS.items():
            for bi,(a,b,c,d) in enumerate(ww):
                print(k,bi,lab([a,b]),lab([c,d]),a,b,c,d,CNT[a],CNT[b],CNT[c],CNT[d],SIM[a][b],SIM[c][d],SIM[a][d],SIM[c][b],max(CNT[b],CNT[d])/min(CNT[b],CNT[d]),sep='\t',file=f)
    progress('design', {k:len(v) for k,v in BLOCKS.items()})

def background(m):
    templates=[]
    rng = random.Random(174000)
    with open('templates.jsonl','w') as f:
        for i in range(EXTRA):
            if i%4==0:
                ob=list(itertools.product([1,-1],repeat=2)); rng.shuffle(ob)
            ori = ob[i%4]
            ids=m.encode(m.generate('~',T,temperature=.85,seed=BASE+i))[1:]
            assert len(ids)==T and 1 not in ids
            pos=[j for j in range(4,69) if ids[j] in HAN]
            u,v=rng.choice([(u,v) for u,v in comb(pos,2) if v-u>=6])
            l,r=u+rng.choice([-2,2]),v+rng.choice([-2,2])
            targets=[u,v][::ori[0]]+[l,r][::ori[1]]
            assert len({j-d for j in targets for d in [0,1]})==8 and max(targets[:2])<=68
            templates.append((ids,targets))
            print(js(dict(seed=BASE+i,ids=ids,targets=targets)),file=f)
            if (i+1)%64==0: progress('generated',i+1)
    for n in (N,EXTRA):
        ori=Counter((p[0]<p[1],p[2]<p[3]) for _,p in templates[:n])
        assert all(c==n//4 for c in ori.values()) and len(ori)==4
        age=[T-x for _,p in templates[:n] for x in p[:2]]
        log('Template n',n,'seeds',BASE,'to',BASE+n-1,'stock 0.85, discard prompt, 79-token background; target age',min(age),max(age),'orientation',dict(ori))
    return templates

def assign(templates,cues,n):
    # Same random numbers across blocks, conditionally exclude the entire quartet.
    pages=[]; cols=[]; remaps=[]; fallback=0
    for i,(row,p) in enumerate(templates[:n]):
        rng=random.Random(174000+1+i)
        avail = [z for z in HAN if z not in cues]
        cand = [z for z in row if z in avail]
        xyz=[]
        for j in range(3):
            if cand: x=rng.choice(cand)
            else:
                fallback+=1
                pool=[z for z in avail if z not in xyz]
                x=rng.choices(pool,weights=[CNT[z] for z in pool])[0]
            xyz.append(x); cand=[z for z in cand if z!=x]
        y,x,z=xyz
        out=row.copy()
        for a,b in zip(p,[y,y,x,z]): out[a]=b; out[a-1]=-1
        count=0
        for j,ch in enumerate(out):
            if ch not in cues: continue
            count+=1
            if ch in SIGNS:
                pool=[z for z in SIGNS if z not in cues]
                pool=[z for z in pool if CLASS[z]==CLASS[ch]] or pool
            else: pool=avail
            out[j]=rng.choices(pool,weights=[CNT[z] for z in pool])[0]
        assert set(cues).isdisjoint(out) and out.count(-1)==4 and len(set(xyz))==3
        pages.append(out); cols.append(p); remaps.append(count)
    return torch.tensor(pages),torch.tensor(cols),remaps,fallback

def orient(bg,cols,role):
    n=len(bg)
    ids=bg[:,None,:].expand(n,2,T).clone()
    occ=torch.stack((role,role[:,[1,0,2,3]]),1)
    ids.scatter_(2,cols[:,None,:].expand(n,2,4)-1,occ)
    assert (ids>=0).all() and ((ids[:,0]!=ids[:,1]).sum(1)==2).all()
    assert ((ids[...,None]==role[:,None,None,:]).sum(2)==1).all()
    at=ids.gather(2,cols[:,None,:].expand(n,2,4))
    assert (at[:,:,0]==at[:,:,1]).all() and (at[:,:,2]!=at[:,:,3]).all() and (at[:,:,:1]!=at[:,:,2:]).all()
    assert torch.equal(ids.gather(2,cols[:,None,:2].expand(n,2,2)-1),occ[:,:,:2])
    return torch.cat([ids,role[:,None,:].expand(n,2,4)],2)

def prepare(m):
    global W,E,U,G,R,L,CUT,POS,SHIFT
    W=m.W; E=m.embed; U=W['input.word'].T; G=(W['input.meaning']@W['descriptors']).T
    check('released_input',E-(U+G))
    Q=torch.linalg.qr(W['descriptors'].T,mode='reduced')[0]
    L=Q@(Q.T@E); R=E-L
    check('projected_input',E-(R+L)); check('orthogonality',Q.T@R)
    for i,j in comb(range(len(E)),2):
        if CLASS[i]==CLASS[j]: check('equal_cards_projection',L[i]-L[j])
    CUT=copy(m); CUT.W=dict(W); CUT.W['pointer.k']=W['pointer.k'].clone(); CUT.W['pointer.k'][:64]=0
    # Four alternative endings in parallel. Each sees through 78 and its own diagonal, nothing else.
    clock=torch.arange(T+4).clamp_max(T)
    allowed=(clock[None,:]<clock[:,None])|torch.eye(T+4,dtype=torch.bool)
    POS=[W[f'position.{h}'][clock[:,None],clock[None,:]].masked_fill(~allowed,-torch.inf) for h in range(2)]
    SHIFT=(clock-1).clamp_min(0)

def stock_check(m,packed,targets,stock,off,qs,own):
    global N_ORACLE
    # Compare all four endings on both histories of the first template for every role and arrangement.
    ids=packed[:2]
    inp=torch.cat([ids[:,None,:T].expand(2,4,T),ids[:,T:,None]],-1).reshape(8,T+1)
    idx=targets[:2,None,:].expand(2,4,2).reshape(8,2)
    for name,model,val in [('stock',m,stock),('off',CUT,off)]:
        cache={}; model.forward(inp,cache=cache)
        a=cache['copy'][:,-1].gather(1,idx).log().reshape(2,4,2)
        check(name+'_joint_logratio',a[:,:,0]-a[:,:,1]-val[:2])
        if name=='stock':
            x=E[inp]
            for layer in range(2):
                h=norm(x); adds=[]
                for head in range(2):
                    name=f'layers.{layer}.heads.{head}'
                    adds.append(linear(cache[name]@linear(h,W[name+'.v']),W[name+'.o']))
                x=x+(adds[0]+adds[1])+linear(cache[f'layers.{layer}.mlp'],W[f'layers.{layer}.second'])
            z=norm(x)
            check('four_independent_queries',linear(z[:,-1],W['pointer.q']).reshape(2,4,-1)-qs[:2])
            own4=linear(z[torch.arange(8)[:,None],idx],W['pointer.k'][64:]).reshape(2,4,2,64)
            check('no_future_leakage',own4-own[:2,None])
    N_ORACLE+=8

def trace(m,ids,cols,oracle):
    global N_END
    b=len(ids); packed=ids.reshape(2*b,T+4)
    idx=cols[:,:2].repeat_interleave(2,dim=0)
    row=torch.arange(2*b)[:,None]
    prev_id=packed[row,idx-1]
    def flip(z): return z.reshape(b,2,*z.shape[1:]).flip(1).reshape_as(z)
    assert torch.equal(flip(prev_id),prev_id.flip(1))
    twin=CLASS[int(prev_id[0,0])]==CLASS[int(prev_id[0,1])]
    x=E[packed]; base=x[row,idx]; writes=[]
    for l in range(2):
        h=norm(x); step=[]
        for i in range(2):
            nm=f'layers.{l}.heads.{i}'
            k=linear(h,W[nm+'.k']); q=linear(h,W[nm+'.q'])
            ksh=k[:,SHIFT,:64]; ksh[:,0]=0
            key=torch.cat((ksh,k[...,64:]),-1)
            a=((q@key.transpose(-1,-2))/math.sqrt(128)+POS[i]).softmax(-1)
            v=linear(h,W[nm+'.v']); out=linear(a@v,W[nm+'.o'])
            writes.append(out[row,idx]); step.append(out)
            if not l and not i:
                att=a[row,idx,idx-1,None]; realv=v[row,idx-1]
                attrows=a[row,idx]; vrows=v
        x=x+(step[0]+step[1]); x=x+linear(linear(norm(x),W[f'layers.{l}.first']).relu(),W[f'layers.{l}.second'])
    states=norm(x)
    query=linear(states[:,T:],W['pointer.q'])
    own=linear(states[row,idx],W['pointer.k'][64:])
    delayed=linear(states[row,idx-1],W['pointer.k'][:64])
    bias=W['position.2'][T,idx]; dp=bias[:,:1]-bias[:,1:]
    def dot(q,k): return ((k[:,:1]-k[:,1:])*q).sum(-1)/math.sqrt(128)
    def score(k): return dot(query[...,64:],k)+dp
    off=score(own); stock=off+dot(query[...,:64],delayed)
    if oracle: stock_check(m,packed,idx,stock,off,query,own)
    bare=score(linear(norm(base),W['pointer.k'][64:]))
    check('bare_equals_distance',bare-dp)
    sw=score(flip(own))
    check('key_crossover',off-sw-dot(query[...,64:],own-flip(own)))
    out=dict(stock=stock,off=off,opposite=sw,bare=bare)
    def rebuild(w0):
        y=base
        for layer,(s,t) in enumerate(((w0,writes[1]),(writes[2],writes[3]))):
            y=y+(s+t)
            y=y+linear(linear(norm(y),W[f'layers.{layer}.first']).relu(),W[f'layers.{layer}.second'])
        return linear(norm(y),W['pointer.k'][64:])
    def value(z): return linear(norm(z),W['layers.0.heads.0.v'])
    def patch(v): return score(rebuild(writes[0]+linear(att*(v-realv),W['layers.0.heads.0.o'])))
    check('identity_rebuild',rebuild(writes[0])-own)
    check('identity_value',patch(value(U[prev_id]+G[prev_id]))-off)
    for tag,word,card in [('W',U,G),('resid',R,L)]:
        out[tag]=patch(value(word[flip(prev_id)]+card[prev_id]))
        out['D' if tag=='W' else 'span']=patch(value(word[prev_id]+card[flip(prev_id)]))
    donor=value(U[flip(prev_id)]+G[flip(prev_id)])
    out['V']=patch(donor)
    check('hybrid_vs_direct_v',donor-flip(realv))
    # Independent computation of both attended sums with this one edge replaced at each target.
    alt=attrows@vrows+att*(flip(realv)-realv)
    check('sum_then_O_vs_patch',score(rebuild(linear(alt,W['layers.0.heads.0.o'])))-out['V'])
    if twin:
        check('twin_D_zero',out['D']-off); check('twin_W_is_all',out['W']-out['V'])
        check('twin_span_zero',out['span']-off); check('twin_resid_is_all',out['resid']-out['V'])
    assert all(torch.isfinite(x).all() for x in out.values())
    N_END+=b*8
    return {k:z.reshape(b,2,4) for k,z in out.items()}

def metrics(raw):
    # Each score [page,history,query]. Columns in each returned table = true pair, sham pair.
    s=torch.tensor([1.,-1.],dtype=DT)[None,:,None]
    def contrast(z):
        d=z*s
        M=(d[:,:,::2]-d[:,:,1::2])/2
        win=(d[:,:,::2]>0)&(d[:,:,1::2]<0)
        return M,win.double()
    M,win=contrast(raw['off']); revM,revwin=contrast(-raw['opposite'])
    ss,sw=contrast(raw['stock']); a,b=contrast(raw['bare'])
    check('bare_margin',a); check('bare_strict',b)
    T0=M.mean(1); K=(T0+revM.mean(1))/2
    # The query-averaged contrast dotted with the key change gives K. Equivalently cross query and key histories explicitly.
    joint=torch.stack((torch.stack((raw['off'][:,0],raw['opposite'][:,0]),1),torch.stack((raw['opposite'][:,1],raw['off'][:,1]),1)),1)
    pooled=joint.mean(1)
    check('K_identity',K-contrast(pooled)[0].mean(1))
    res=dict(stockT=ss.mean(1),stockWin=sw.mean(1),stockBoth=sw.prod(1),M0=M[:,0],M1=M[:,1],T=T0,K=K,R=T0-K,win=win.mean(1),fixedWin=(win+revwin).mean(1)/2,both=win.prod(1),bare=a.mean(1),bareWin=b.mean(1))
    for tag in ['V','W','D','resid','span']:
        adjusted,w=contrast(raw[tag]); res['transfer'+tag]=(T0-adjusted.mean(1))/2
        res['winAfter'+tag]=w.mean(1)
    for a,b in [('W','D'),('resid','span')]:
        for i,j in [(a,b),(b,a)]:
            res['phi'+i]=(res['transfer'+i]+res['transferV']-res['transfer'+j])/2
        check('shapley_sum',res['phi'+a]+res['phi'+b]-res['transferV'])
    return res

def run(m,templates):
    panels=defaultdict(list)
    with gzip.open('trials.jsonl.gz','wt',compresslevel=3) as f:
        for ki,(kind,blocks) in enumerate(BLOCKS.items()):
            n=EXTRA if kind=='exact' else N
            replacements=[]; fall=0; ys=set()
            for bi,cues in enumerate(blocks):
                bg,cols,remaps,fallback=assign(templates,cues,n)
                replacements+=remaps; fall+=fallback
                ys.update(bg[torch.arange(n),cols[:,0]].tolist())
                rnd=random.Random(174000+1000+100*ki+bi)
                reverse=[]
                for _ in range(n//8):
                    a=rnd.randrange(2); reverse.extend([a]*4+[1-a]*4)
                assert sum(reverse)==n//2
                for far in (range(2) if kind in ('main','exact') else [0]):
                    a,b,c,d=cues
                    if far: b,d=d,b
                    roles=torch.tensor([(a,b,d,c) if flag else (a,b,c,d) for flag in reverse])
                    pair_stats=[]
                    for trade in range(2):
                        occupants=roles if trade==0 else roles[:,[2,3,0,1]]
                        test=orient(bg,cols,occupants)
                        layout=Counter((int(p[int(z[0]!=(a if not trade else c))])<int(p[int(z[0]==(a if not trade else c))]),
                                        int(p[2+int(z[2]!=(c if not trade else a))])<int(p[2+int(z[2]==(c if not trade else a))])) for p,z in zip(cols.tolist(),occupants.tolist()))
                        assert len(layout)==4 and set(layout.values())=={n//4}
                        pieces=[trace(m,test[j:j+B],cols[j:j+B],j==0) for j in range(0,n,B)]
                        raw={k:torch.cat([x[k] for x in pieces]) for k in pieces[0]}
                        pair_stats.append(metrics(raw))
                        print(js(dict(kind=kind,block=bi,far=far,trade=trade,cols=cols.tolist(),prefix_plus_ABCD=test[:,0].tolist(),
                                      d={k:z.tolist() for k,z in raw.items()})),file=f)
                    for trade,edge in enumerate(((a,b),(c,d))):
                        # Own-cue sham: same two cues now serve as the unrelated pair in the other assignment.
                        here=pair_stats[trade]; there=pair_stats[1-trade]
                        v={}
                        for name in here:
                            v[name]=here[name][:,0]
                            v[name+'.sham']=there[name][:,1]
                            v[name+'.gap']=v[name]-v[name+'.sham']
                            v[name+'.pageSham']=here[name][:,1]
                        panels[kind,far].append((edge,v))
                if (bi+1)%8==0 or bi+1==len(blocks): progress(kind,bi+1,'blocks',N_END,'forced endings')
            log('Background',kind,'unique y',len(ys),'mean masked cue repeats outside task slots',fmt(statistics.mean(replacements)),'follower census fallbacks',fall)
    return panels

def table(items):
    return {k:torch.stack([r[k] for e,r in items]) for k in items[0][1]}

def bootstrap_weights(n,seed):
    gen=torch.Generator().manual_seed(seed)
    draws=torch.randint(n,(BOOT,n),generator=gen)
    return torch.zeros(BOOT,n,dtype=DT).scatter_add_(1,draws,torch.ones_like(draws,dtype=DT))/n

def intervals(x,paired):
    # x: pair, template, metric. Multinomial product bootstrap of this crossed design.
    np,nt,nk=x.shape
    def ci(batch):
        assert torch.isfinite(batch).all()
        q=torch.quantile(batch,torch.tensor([.025,.975],dtype=DT),dim=0)
        return torch.cat([q,batch.std(0)[None]],dim=0).T.tolist()
    wp=bootstrap_weights(nt,1740300)
    ans={'page':ci(wp@x.mean(0))}
    if np>1:
        def cross(v,seed,tag):
            w=bootstrap_weights(len(v),seed)
            ans[tag]=ci(w@v.mean(1))
            # Sum across units and templates independently with each draw kept aligned.
            means=[]
            for i in range(0,BOOT,256):
                t=(w[i:i+256]@v.reshape(len(v),-1)).reshape(-1,nt,nk)
                means.append((wp[i:i+256,None,:]@t).squeeze(1))
            ans[tag+'Xpage']=ci(torch.cat(means))
        cross(x,1740301,'pair')
        if paired:
            cross(x.reshape(np//2,2,nt,nk).mean(1),1740302,'block')
    return ans

MEAS=['stockT','stockWin','stockBoth','M0','M1','T','K','R','win','fixedWin','both','transferV','transferW','transferD','phiW','phiD','phiresid','phispan','winAfterV','winAfterW','winAfterD','bare','bareWin']
SELECT=['stockT','stockWin','K','win','fixedWin','transferV','phiW','phiD','T','both','phiresid','phispan']
KEYS=[k+ext for k in MEAS for ext in ('','.sham','.gap','.pageSham')]

def infer(label,v,paired=False,diff=False,drop=None):
    x=torch.stack([v[k] for k in KEYS],-1)
    np,nt=x.shape[:2]
    if paired:
        for k in MEAS: check('same_sham_after_trade_'+label, v[k+'.sham'].mean(0)-v[k+'.pageSham'].mean(0))
    bands=intervals(x,paired)
    principal='blockXpage' if paired else 'page'
    point=dict(zip(KEYS,x.mean((0,1)).tolist()))
    stats={w:dict(zip(KEYS,data)) for w,data in bands.items()}
    for w,results in stats.items():
        for k,(lo,hi,se) in results.items():
            with open('intervals.tsv','a') as file:
                print(label,np,nt,k,w,point[k],lo,hi,se,2.802*se,file=file,sep='\t')
    def pp(k,w=principal):
        lower,upper=stats[w][k][:2]
        return f'[{lower:.6f}, {upper:.6f}]'
    def passes(k):
        return stats[principal][k][0]>0 and (drop is None or all(t[k]>0 for t in drop))
    log('===',label,'pairs',np,'templates',nt,'pair-pages',np*nt,'histories',2*np*nt,'blocks',np//2 if paired else '-', 'decision CI',principal,'===')
    log('metric   real [lo, hi]   own-cue-sham [lo, hi]   gap [lo, hi]   same-page-sham   approximate 80% resolution(gap)')
    for name in (SELECT if diff else MEAS):
        k=name+'.gap'; sh=name+'.sham'
        log(label,name,fmt(point[name]),pp(name),fmt(point[sh]),pp(sh),fmt(point[k]),pp(k),fmt(point[name+'.pageSham']),fmt(stats[principal][k][2]*2.802))
    for k in ['K','K.gap','win.gap','fixedWin.gap','phiW.gap','phiD.gap']:
        log(label,k,'uncertainty',*[f'{col} {pp(k,col)}' for col in bands])
    if not diff:
        for k,mult in [('stockWin',2),('win',2),('fixedWin',4),('both',1)]:
            cnt=[]
            for ext in ('','.sham','.pageSham'):
                z=v[k+ext].sum()*mult
                assert z.item().is_integer()
                cnt.append(int(z))
            log(label,k,'real/own-sham/page-sham counts',*cnt,'of',np*nt*mult,'rates',*[pct(point[k+u]) for u in ('','.sham','.pageSham')], 'gap vs own %+.3f pp'%(100*point[k+'.gap']),'[%+.3f, %+.3f]'%tuple(100*i for i in stats[principal][k+'.gap'][:2]))
        stock=passes('stockT') and passes('stockT.gap')
        stock_w=passes('stockWin.gap')
        core=stock and passes('K') and passes('K.gap')
        strict=stock_w and passes('win.gap') and passes('fixedWin.gap')
        if paired and np//2<20: verdict='UNDERPOWERED'
        elif not stock: verdict='INCONCLUSIVE score control'
        elif core: verdict='SUPPORTED' if strict else ('PARTIALLY SUPPORTED' if stock_w else 'PARTIALLY SUPPORTED, strict control inconclusive')
        elif stats[principal]['K'][1]<0: verdict='REFUTED direction'
        else: verdict='NO CLEAR EVIDENCE for key'
        scale='above' if stats[principal]['K'][0]>.05 else ('below' if stats[principal]['K'][1]<.05 else 'unresolved')
        log(label,'stock score',stock,'stock win',stock_w,'key',core,'strict',strict,'K vs 0.05 nat',scale,'verdict',verdict)
    else:
        log(label,'sham-adjusted K lower>0',passes('K.gap'),'D transfer phi lower>0',passes('phiD.gap'))
    return point,stats[principal]

def summary(panels):
    log('Each panel: K key-only, R query remainder, T=K+R, wins strict >0 and <0, ties lose. fixedWin freezes each query history across both key settings. both requires win on both native histories. All off except stock rows and context-free bare control.')
    log('Patches: transfer=(T-Tpatch)/2, phi=two-order average (W individual, D projected card, V joint). resid/span sensitivity split by projection in vocabulary space. winAfter is strict after swapping specified value component. Rates fractions unless %; margins nats.')
    log('95% percentile intervals; torch 4096 draws. seeds 1740300 page, 1740301 pair, 1740302 quartet block. Product draws for Xpage. 2.802*SE resolution, marginal not joint. Pairs overlap within signs: pair resampling is sensitivity only.')
    log('trials.jsonl.gz: each prefix_plus_ABCD = original 79 ids plus four alternative query ids. cols=P,Q,X,Z follower indices. Swap P-1 with Q-1 for history 1. Each d is raw P-Q by page,history,query (ABCD); opposite exchanges own keys only. trade 1 reverses pair roles. Same-cue sham is other trade last two queries.')
    Path('intervals.tsv').write_text('panel\tpairs\tpages\tmetric\tresample\tmean\tlower\tupper\tse\tmde80\n')
    with open('pair_means.tsv','w') as f:
        print('panel','far','pair','cue1','cue2','chars','count1','count2','cos','sameTags','sameCard',*KEYS,file=f,sep='\t')
        for (kind,far),items in panels.items():
            for i,((a,b),vv) in enumerate(items):
                print(kind,far,i,a,b,lab((a,b)),CNT[a],CNT[b],SIM[a][b],int(TAG[a]==TAG[b]),int(CLASS[a]==CLASS[b]),*[vv[k].mean().item() for k in KEYS],file=f,sep='\t')
    near,far=[table(panels['main',j]) for j in (0,1)]
    pn,bn=infer('near',near,True)
    pf,bf=infer('far',far,True)
    pd,bd=infer('far-minus-near',{k:far[k]-near[k] for k in near},True,True)
    log('Secondary positive lower bounds: paired K gap far-near',bd['K.gap'][0]>0,'near individual W phi gap',bn['phiW.gap'][0]>0,'paired descriptor D phi gap far-near',bd['phiD.gap'][0]>0)
    tagged=[(e,v) for e,v in panels['main',0] if TAG[e[0]]==TAG[e[1]]]
    log('Identical 0:96 tag rows among nearest pairs',len(tagged),'of',len(panels['main',0]),*[lab(e) for e,v in tagged])
    if tagged:
        v=table(tagged)
        log('Tag-only subgroup (descriptive means):',*[k+' '+fmt(v[k].mean()) for k in ['K','K.sham','K.gap','win','win.sham','win.gap','phiW.gap','phiD.gap']])
    for j,items in enumerate([panels['main',0],panels['main',1]]):
        for k in ['K','K.gap','win.gap','fixedWin.gap','phiW.gap','phiD.gap']:
            vals=table(items)[k].mean(1)
            log(['near','far'][j],k,'positive pair means',int((vals>0).sum()),'of',len(vals),'range',fmt(vals.min()),fmt(vals.max()))
    for kind,items in [('exact',panels['exact',0]),('exactFar',panels['exact',1]),('sign',panels['sign',0]),('punct',panels['punct',0])]:
        for edge,v in items:
            log('pair',kind,lab(edge),'cos',fmt(SIM[edge[0]][edge[1]]),*[k+' '+fmt(v[k].mean()) for k in ['stockT','stockWin.gap','K','K.sham','K.gap','win','win.sham','win.gap','fixedWin.gap','phiW.gap','phiD.gap']])
    for i in range(0,len(panels['exact',0]),2):
        for farflag in (0,1):
            items=panels['exact',farflag][i:i+1]
            infer(('twinFar-' if farflag else 'twin-')+lab(items[0][0]),table(items))
        x=table(panels['exact',0][i:i+1]); y=table(panels['exact',1][i:i+1])
        infer('twinDiff-'+str(i//2),{k:y[k]-x[k] for k in x},diff=True)
    five=panels['sign',0]; small=panels['punct',0][:1]
    drop=[]
    for a in SIGNS[:5]:
        sub=[(e,v) for e,v in five if a not in e]
        assert len(sub)==6
        p={k:t.mean().item() for k,t in table(sub).items()}
        drop.append(p)
        log('five excluding focal pairs with',SHOW[a],*[k+' '+fmt(p[k]) for k in ['stockT','stockT.gap','stockWin.gap','K','K.gap','win.gap','fixedWin.gap']])
    infer('five',table(five),drop=drop)
    infer('commaSpace',table(small))
    infer('allSigns',table(five+small))
    log('Caveat: leave-outs omit focal pairs containing one sign; it can remain as decoy. Fixed signs and spelling pair support no inferences to unseen cue inventory.')

@torch.inference_mode()
def main():
    assert ROOT.name=='20261227-burn-D174'
    Path('output.txt').write_text('')
    log(now(),'D174 EIM-1, D104 controlled extension, D96/D146 split caveat; matched Han y slots only. No natural generation win claim.')
    pins={p:sha(p) for p in (WEIGHT,WEIGHT.with_name('config.json'),Path('PREREG.md'),Path('analyze.py'))}
    for p,h in pins.items(): log('before',p.name,'sha256',h)
    assert pins[WEIGHT]==EXPECTED
    try: m=load(threads=1)
    except Exception as e: log('blocked:',repr(e)); raise
    log('torch',torch.__version__,'threads',torch.get_num_threads(),'nice',os.nice(0),m.embed.device,m.embed.dtype)
    assert torch.get_num_threads()==1 and os.nice(0)>=15 and m.embed.dtype==DT and m.embed.device.type=='cpu'
    log('Pointer: stock=shifted (0:64) + own (64:128) with scale sqrt(128) and position.2; off drops shifted only. Frozen queries and routing for L0H0 swaps.')
    log('Allocation clarification before execution: both relative edge labels balanced in groups of 8; PREREG.md. See dated section.')
    design(m); prepare(m)
    templates=background(m)
    panels=run(m,templates)
    log('Scored forced endings',N_END,'stock as well as cut model oracle checked',N_ORACLE,'endings; 4 queries x 2 histories per role-page.')
    summary(panels)
    log('Checks: max absolute errors (1e-9 tolerance)')
    for k,err in sorted(ERR.items()): log(k,f'{err:.12g}')
    Path('poem.txt').write_text(m.generate('~',80,temperature=.85,seed=20261227))
    log('Separate poem seed 20261227')
    for p in ['poem.txt','blocks.tsv','templates.jsonl','trials.jsonl.gz','intervals.tsv','pair_means.tsv']: log('artifact',p,sha(p))
    for p,h in pins.items():
        new=sha(p); log('after',p.name,'sha256',new); assert h==new
    log('PASS technical gates and unchanged hashes',now(),'elapsed %.2fs'%(time.monotonic()-start))
    progress('complete')

if __name__=='__main__': main()
