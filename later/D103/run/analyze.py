"""D103 | Which rows spread out under prefix substitution?
Run from here: dispatcher/dpy analyze.py
Uses sample.py (stock generator and integrity checks). No writes outside the run.
No precomputed states or external analysis code. Double precision, one CPU thread.
"""
import sys
sys.dont_write_bytecode = True
import csv, json, math, time, traceback
from collections import defaultdict
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
import sample as s
from sample import t, daughter, FIRST, P, T, B, sha

K = 32
MASK_SEED = 1032720000
BOOT_SEED = 1032720001
DRAWS = 10000
NROWS = P*T
F = t.float64
VOC = 384
FRESH = '3e225c1bdb3eb638a18821ab23fa9c6a61247637260e23a6ce53128d786898e6'
DEPTHS = ('pre','post')
errors = defaultdict(float)

def check_error(key, x):
    x = t.as_tensor(x, dtype=F)
    err = float(x.abs().max())
    assert math.isfinite(err) and err < 1e-8, (key, err)
    errors[key] = max(errors[key], err)

def data(m):
    if not Path('fresh.jsonl').exists(): s.run(m)
    receipt = Path('sample.txt').read_text(encoding='utf8')
    print(receipt.rstrip())
    assert 'sampling PASS' in receipt and sha('fresh.jsonl')==FRESH
    for fn in ['sample.py','PREREG.md','fresh.jsonl','poem.txt',s.WEIGHTS,daughter.__file__,s.CONFIG]:
        assert sha(fn) in receipt, fn
    pages = []
    for line in Path('fresh.jsonl').read_text(encoding='utf8').splitlines():
        rec = json.loads(line)
        assert rec['seed']==FIRST+len(pages)
        pages.append(s.parse(m,rec['text']))
    assert len(pages)==B*P
    return t.tensor(pages,dtype=t.long).reshape(B,P,T)

def stock(m, ids):
    # Non-mutating observation of the final stock norm's argument and result.
    calls = []
    real = daughter.rms_norm
    def observe(x):
        y = real(x)
        calls.append((x,y))
        return y
    daughter.rms_norm = observe
    try: m.forward(ids)
    finally: daughter.rms_norm = real
    assert len(calls)==5
    return calls[-1]

def states(m, tokens, past=None, donors=None):
    """All columns are independent queries. Keys/values <t come only from an
    intact donor. The lagged part of key t also belongs to the donor. The
    unlagged part and the value at t alone are taken from the current branch.
    """
    w = m.W
    x = m.embed[tokens]
    mask = t.ones((T,T),dtype=t.bool).triu(1)
    d = x.size(-1)
    half = d//2
    hist = []
    for level in (0,1):
        prefix = f'layers.{level}.'
        h = daughter.rms_norm(x)
        hist.append(h)
        src = h if past is None else past[level][donors]
        inc = 0
        for head in (0,1):
            base = prefix+f'heads.{head}.'
            q = h @ w[base+'q'].T
            k = src @ w[base+'k'].T
            v = src @ w[base+'v'].T
            # Delay first half of K by one timestep; column zero gets zeros.
            kk = t.cat((t.nn.functional.pad(k[:,:-1,:half],(0,0,1,0)),k[:,:,half:]),-1)
            scores = q @ kk.transpose(1,2)
            if past is not None:
                newkey = h @ w[base+'k'][half:].T
                scores.diagonal(dim1=1,dim2=2).copy_((q[:,:,:half]*kk[:,:,:half]).sum(-1)+(q[:,:,half:]*newkey).sum(-1))
            scores = scores / math.sqrt(d) + w[f'position.{head}'][:T,:T]
            a = scores.masked_fill_(mask,-t.inf).softmax(-1)
            if past is None:
                context = a @ v
            else:
                self_weights = a.diagonal(dim1=1,dim2=2).clone().unsqueeze(-1)
                a.diagonal(dim1=1,dim2=2).zero_()
                context = (a @ v) + self_weights * (h @ w[base+'v'].T)
            inc = inc + context @ w[base+'o'].T
        x = x + inc
        x = x + (daughter.rms_norm(x) @ w[prefix+'first'].T).relu() @ w[prefix+'second'].T
    return (x, daughter.rms_norm(x)), hist

def length(y): return t.linalg.vector_norm(y,dim=-1,keepdim=True)
def flat(y): return y.reshape(NROWS,-1)
def center(y): return y-y.mean(0)
def pr(y):
    x = center(y)
    c = x.T @ x
    return c.trace().square()/c.square().sum()

def select(y, z, mask):
    # keep y except at mask, then use z; all in fixed target order
    return t.where(mask[:,None],z,y)

def masks(D, rg):
    d = D.view(P,T)
    k = d.sum(0)
    limit = t.minimum(k,P-k)
    def draw(num, excluded):
        r = t.rand((K,P,T),dtype=F,generator=rg)
        if excluded is not None: r = r + excluded*2.
        # Column-wise ranks for independent sampling without replacement.
        chosen = r.argsort(1).argsort(1) < num
        assert t.equal(chosen.sum(1),num.expand(K,-1))
        if excluded is not None: assert not (chosen & excluded).any()
        return chosen.flatten(1)
    return (draw(k,None),draw(limit,~d),draw(limit,d))

class Recenter:
    """PR of many masks via new raw sums and second moments. Subtract the
    outer product of the NEW sum divided by n, never a frozen center.
    """
    def __init__(self, natural, masks):
        self.indices = masks.nonzero(as_tuple=True)[1].view(len(masks),-1)
        new = natural[self.indices]
        self.plus = new.transpose(1,2) @ new
        self.sum = new.sum(1)
    def values(self, mismatch):
        old = mismatch[self.indices]
        first = mismatch.sum(0)+self.sum-old.sum(1)
        c = (mismatch.T @ mismatch) + self.plus - old.transpose(1,2) @ old
        c -= first.unsqueeze(-1)*first.unsqueeze(-2)/NROWS
        return c.diagonal(dim1=1,dim2=2).sum(-1).square() / c.square().sum((1,2))

def angular(z):
    # Ordered distinct-occurrence cosines; never subtract a token-only mean.
    u = z/length(z)
    n = len(u)
    assert n>=2
    return ((u.sum(0).square().sum()-n)/(n*(n-1)), ((u.T @ u).square().sum()-n)/(n*(n-1)))

def cloud(y,D,ids,common,verify):
    x = center(y)
    xd, xo = x[D], x[~D]
    a, b = xd.T @ xd, xo.T @ xo
    e = (a+b).trace()
    dd, do, oo = a.square().sum()/e**2, 2*(a*b).sum()/e**2, b.square().sum()/e**2
    q = dd+do+oo
    diagD = xd.square().sum(1).square().sum()/e**2
    diagO = xo.square().sum(1).square().sum()/e**2
    ed = a.trace()/e
    # Endpoint share: sum_j [x_i dot x_j]^2 / E^2; use x_i S x_i^T.
    share = ((x @ (a+b))*x).sum(1)/e**2
    bychar = t.zeros(VOC,dtype=F).scatter_add_(0,ids,share)
    check_error('token sum vs total Q',bychar.sum()-q)
    check_error('D endpoint vs DD+DO/2',share[D].sum()-dd-0.5*do)
    check_error('PR vs unpartitioned',1/q-pr(y))
    if verify:
        gram = (x @ x.T).square()/x.square().sum().square()
        check_error('explicit ordered Gram', t.stack([gram[D][:,D].sum()-dd,gram[D][:,~D].sum()+gram[~D][:,D].sum()-do,gram[~D][:,~D].sum()-oo,gram.sum(1).sub(share).abs().max(),gram.diag().sum()-diagD-diagO]))
        check_error('PR vs singular values',1/q-t.linalg.svdvals(x).square().sum().square()/t.linalg.svdvals(x).pow(4).sum())
    raw,raw2 = angular(y[D])
    centered,centered2 = angular(xd)
    row = dict(PR=1/q,Q=q,DD=dd,DO=do,OO=oo,diagD=diagD,diagO=diagO,DDoff=dd-diagD,OOoff=oo-diagO,
               energy=e/NROWS,eD=ed,wDD=dd/ed.square(),rawcos=raw,rawcos2=raw2,ctrcos=centered,ctrcos2=centered2,
               normD=length(y[D]).mean(),normO=length(y[~D]).mean())
    for tok in common:
        take = ids==tok
        if int(take.sum())>=2:
            row[f'cos_{tok}'] = angular(y[take])[0]
            row[f'cc2_{tok}'] = angular(x[take])[1]
        else:
            row[f'cos_{tok}'] = row[f'cc2_{tok}'] = t.tensor(float('nan'),dtype=F)
    return row, bychar

def hybrid_pr(m,n,D,ids,common):
    # m=borrowed prefix, n=natural, both indexed by identical (target,t).
    rm,rn = length(m),length(n)
    assert min(float(rm.min()),float(rn.min()))>0
    um,un = m/rm,n/rn
    d_only = un*rm
    r_only = um*rn
    check_error('norm matching', t.stack([(length(d_only)-rm).abs().max(),(length(r_only)-rn).abs().max()]))
    row = dict(allDir=pr(d_only),allRad=pr(r_only),allBoth=pr(n),
               dotDir=pr(select(m,d_only,D)),dotRad=pr(select(m,r_only,D)),dotBoth=pr(select(m,n,D)),
               unitN=pr(un),unitM=pr(um),unitPatch=pr(select(um,un,D)),
               absNormGap=(rn-rm).abs().mean(), deltaD=(rn[D]-rm[D]).mean())
    for tok in common:
        row[f'fix_{tok}'] = pr(select(m,n,ids==tok))
    return row

def put(target,prefix,vals):
    for field,value in vals.items(): target[prefix+field]=float(value)

def block(m,pages,bi,rg,common):
    ids = pages.flatten()
    D = ids==m.id['。']
    dcount = int(D.sum())
    maskset = masks(D,rg)
    trimmed = int(maskset[1][0].sum())
    row = dict(first_seed=FIRST+P*bi,stops=dcount,disjoint_kept=trimmed,
               overlap=float((maskset[0]&D).sum(1).double().mean()))
    natural,hist = states(m,pages)
    reference = stock(m,pages)
    for x,y in zip(natural,reference): check_error('stock natural',x-y)
    N = [flat(x) for x in natural]
    targets, nq, mq = [], [], []
    for depth,y in zip(DEPTHS,N):
        r,contrib = cloud(y,D,ids,common,bi==0)
        targets.append(r)
        nq.append(contrib)
        put(row,depth+'_N_',r)
    # Same full and disjoint masks at every shift; controls measure final PR.
    batch = [Recenter(N[1],z) for z in maskset]
    if bi==0:
        for fast in batch: check_error('identity patch',fast.values(N[1])-targets[1]['PR'])
    rows, allctrl, same_counts, changed_peak = [], [], [], 0.
    comparisons = 0
    for shift in range(1,P):
        donors = (t.arange(P)+shift)%P
        assert not (donors==t.arange(P)).any() and t.equal(donors.sort().values,t.arange(P))
        alt,_ = states(m,pages,hist,donors)
        donor_tokens = pages[donors]
        same = donor_tokens==pages
        same_counts.append(int(same.sum()))
        for base,arm in zip(natural,alt):
            check_error('incidental equal donor token',base[donors][same]-arm[same])
        changed_peak = max(changed_peak,float((alt[1]-natural[1]).abs().max()))
        if bi==0:
            for pos in (0,1,8,40,80):
                literal = t.cat((donor_tokens[:,:pos],pages[:,pos:pos+1]),1)
                assert t.equal(literal[:,pos],pages[:,pos])
                ref = stock(m,literal)
                for y,z in zip(alt,ref): check_error('stock literal branch',y[:,pos]-z[:,-1])
                comparisons += P
        M = [flat(x) for x in alt]
        one = {}
        cs = []
        for idx,(depth,y,x,r) in enumerate(zip(DEPTHS,M,N,targets)):
            v,contrib = cloud(y,D,ids,common,bi==0 and shift==1)
            cs.append(contrib)
            cross = hybrid_pr(y,x,D,ids,common)
            check_error('all-row closure',cross['allBoth']-r['PR'])
            check_error('dot repair vs single token',cross[f"fix_{m.id['。']}"]-cross['dotBoth'])
            # Symmetric product difference for Q_DD: w denotes energy-weighted cosine^2.
            a,b = r['eD'].square(),v['eD'].square()
            w,z = r['wDD'],v['wDD']
            energy = (a-b)*(w+z)/2
            angle = (w-z)*(a+b)/2
            check_error('DD symmetric identity',energy+angle-r['DD']+v['DD'])
            put(one,depth+'_M_',v)
            put(one,depth+'_',dict(**cross,ddEnergy=energy,ddAngle=angle))
        for suffix in ('rawcos','rawcos2'):
            check_error('RMS preserves uncentered direction',one['post_M_'+suffix]-one['pre_M_'+suffix])
        for suffix in ('unitN','unitM','unitPatch'):
            check_error('RMS unit cloud invariant',one['post_'+suffix]-one['pre_'+suffix])
        if bi==0 and shift==1:
            anymask = t.stack((D,t.ones_like(D),t.zeros_like(D)))
            for z,key in zip(anymask,('post_dotBoth','post_allBoth','post_M_PR')):
                check_error('rebuilt dot, full, empty patch',Recenter(N[1],z[None]).values(M[1])[0]-one[key])
        ctrl_values = []
        for key,fast,z in zip(('random','trimD','trimO'),batch,maskset):
            vals = fast.values(M[1])
            if bi==0 and shift==1:
                slow = t.stack([pr(select(M[1],N[1],sel)) for sel in z])
                check_error('rebuilt controls',vals-slow)
            one['post_'+key] = float(vals.mean())
            ctrl_values.append(vals)
        allctrl.append(t.stack(ctrl_values))
        mq.append(t.stack(cs))
        rows.append(one)
    assert changed_peak>1e-6
    if bi==0: assert comparisons==450
    for name in rows[0]: row[name]=sum(r[name] for r in rows)/len(rows)
    row['incidental_count']=sum(same_counts)
    row['changed_peak']=changed_peak
    assert all(math.isfinite(v) or '_cos_' in k or '_cc2_' in k for k,v in row.items())
    return row,t.stack(nq),t.stack(mq).mean(0),t.stack(allctrl).mean(0)

class Bootstrap:
    def __init__(self,rows):
        self.col = {name:t.tensor([row[name] for row in rows],dtype=F) for name in rows[0]}
        ix = t.randint(0,B,(DRAWS,B),generator=t.Generator().manual_seed(BOOT_SEED))
        w = t.zeros((DRAWS,B),dtype=F).scatter_add_(1,ix,t.ones_like(ix,dtype=F))/B
        self.w = t.cat((t.full((1,B),1/B,dtype=F),w))
        self.quantiles = t.tensor([.025,.975],dtype=F)
    def __getitem__(self,key): return self.col[key]
    def mean(self,vec): return self.w @ vec
    def stat(self,vec,den=None):
        draws = self.mean(vec)
        if den is not None: draws = draws / self.mean(den)
        assert t.isfinite(draws).all()
        return (float(draws[0]),*t.quantile(draws[1:],self.quantiles).tolist())
    def report(self,name,vec,den=None,digits=6):
        stat = self.stat(vec,den)
        print(f'{name:<45} {fmt(stat,digits)}')
        return stat

def fmt(stat,digits=6):
    m,lo,hi = stat
    return f'{m:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]'

def tabulate(m,ids,bs,nq,mq,checks):
    """Exploratory endpoint ledger for every observed token plus descriptive top list."""
    counts = t.bincount(ids.flatten(),minlength=VOC)
    diffs = nq-mq
    with open('tokens.tsv','w',encoding='utf8') as out:
        writer = csv.writer(out,delimiter='\t',lineterminator='\n')
        writer.writerow(['depth','id','token','count','N_Q','M_Q','N-M_Q','share_pct','mean_N-M_Q_per_row_x1e6','dcos','dcentered_cos2','PR_recovery_pct','angular_blocks'])
        for i,depth in enumerate(DEPTHS):
            print('\nEXPLORATORY',depth,'one endpoint per ordered pair; positive Q delta = less concentration with mismatch. Shares sum to 100%, may be signed.')
            d = diffs[:,i,:]
            total = bs[depth+'_N_Q']-bs[depth+'_M_Q']
            check_error('all endpoint deltas',d.sum(1)-total)
            delta = d.mean(0)
            shares = delta*100/total.mean()
            print('id token n   Q(N-M)    %net    delta per row ×1e6   dcos  dcentered_cos2   single-type repair % (common only)')
            order = [j for j in delta.argsort(descending=True).tolist() if counts[j]>0]
            show = set(order[:8]+order[-5:]+checks)
            for j in order:
                name = json.dumps(m.vocab[j],ensure_ascii=False)
                rate = float(1e6*delta[j]*B/counts[j])
                extra = ['']*4
                if j in checks:
                    pref = depth+'_'
                    raw = bs[pref+'N_cos_'+str(j)]-bs[pref+'M_cos_'+str(j)]
                    ctr = bs[pref+'N_cc2_'+str(j)]-bs[pref+'M_cc2_'+str(j)]
                    a,b = bs[pref+'N_PR'],bs[pref+'M_PR']
                    fix = 100*((b-bs[pref+'fix_'+str(j)])/a).mean()/((b-a)/a).mean()
                    extra = [f'{raw.nanmean():.6f}',f'{ctr.nanmean():.6f}',f'{fix:.4f}',int(t.isfinite(raw).sum())]
                if j in show:
                    print(f'{j:3} {name:5} {int(counts[j]):5} {delta[j]:.9f} {shares[j]:8.4f} {rate:11.5f}',*extra)
                writer.writerow([depth,j,name,int(counts[j]),float(nq[:,i,j].mean()),float(mq[:,i,j].mean()),float(delta[j]),float(shares[j]),rate,*extra])

def report(m,pages,rows,nq,mq,controls,common):
    bs = Bootstrap(rows)
    print('\nSUMMARIES | 95% paired percentile intervals,',DRAWS,'whole-block bootstrap resamples seed',BOOT_SEED)
    print('Masks: seed',MASK_SEED, K,'draws/block per family. Per-column selection counts checked. Random may include stops; strict trims both arms.')
    nd,keep,ov = (bs[key] for key in ('stops','disjoint_kept','overlap'))
    print(f'{B} blocks x {P} poems x {T} positions = {B*P*T} natural rows, {NROWS} rows/cloud. {P-1} shifts per block = {B*(P-1)} rotated clouds, {B*NROWS*(P-1)} branch endpoints.')
    print('prompt included; incidental token agreements',int(bs['incidental_count'].sum()),'of',B*NROWS*(P-1))
    print(f'stops {int(nd.sum())} of {B*NROWS}, {100*nd.mean()/NROWS:.4f}%; strict kept {int(keep.sum())} ({100*keep.sum()/nd.sum():.4f}%), random overlap {100*ov.sum()/nd.sum():.4f}%')
    print('All ratios are ratios of paired means after averaging rotations within block. Signed shares may exceed 100%.')
    print('PR percentage denominator = each block natural PR. Q=1/PR measured per cloud. Delta Q = natural minus mismatch.')
    results, gaps, dirs, lens = {},{}, {},{}
    for dep in DEPTHS:
        print('\n==',dep,'RMS ==')
        p = dep+'_'
        n = lambda key: bs[p+'N_'+key]
        a = lambda key: bs[p+'M_'+key]
        h = lambda key: bs[p+key]
        N,M = n('PR'),a('PR')
        g = 100*(M-N)/N
        gaps[dep]=g
        bs.report('natural PR',N)
        bs.report('mismatched PR',M)
        bs.report('natural minus mismatch % of natural',-g,digits=5)
        results[dep+'G'] = bs.report('positive G % natural',g)
        bs.report('M - N raw PR',M-N)
        print('blocks with M > N',int((M>N).sum()),'of',B)
        q = n('Q')-a('Q')
        print('Q groups include diagonals unless labelled off. DO includes both orders.')
        for key in ('Q','DD','DO','OO','diagD','diagO','DDoff','OOoff'):
            delta = n(key)-a(key)
            print(f'{key:7} N {n(key).mean():.9f} M {a(key).mean():.9f} delta {fmt(bs.stat(delta),9)}; %net {fmt(bs.stat(100*delta,q),4)}')
        results[dep+'Q'] = bs.stat(q)
        results[dep+'DD'] = bs.stat(100*(n('DD')-a('DD')),q)
        if bs.stat(q)[1]<=0<=bs.stat(q)[2]: print('WARNING unstable Q denominator')
        if bs.stat(g)[1]<=0<=bs.stat(g)[2]: print('WARNING unstable G denominator')
        print('energy = mean centered squared length; eD = stop share. wDD = DD/eD². Cosines exclude self and do not use energy weights.')
        for key in ('energy','eD','wDD','rawcos','rawcos2','ctrcos','ctrcos2','normD','normO'):
            delta = n(key)-a(key)
            print(f'{key:9} N {n(key).mean():.8f} M {a(key).mean():.8f} N-M {fmt(bs.stat(delta),8)}')
            results[dep+key] = bs.stat(delta)
        for key in ('ddEnergy','ddAngle'):
            bs.report(key+' contribution to DD change',h(key),digits=9)
        bs.report('mean |paired length differences|',h('absNormGap'),digits=10)
        print('Repairs: changing M toward N. PR recomputed with its own mean each time.')
        for group in ('all','dot'):
            D,R,H = (h(group+key) for key in ('Dir','Rad','Both'))
            dr = 100*(M-D)/N; rd = 100*(M-R)/N
            dr_last = 100*(R-H)/N; rd_last = 100*(D-H)/N
            direction = (dr+dr_last)/2; radial = (rd+rd_last)/2
            check_error('direction + length repair',direction+radial-100*(M-H)/N)
            print(group,f'PR direct N directions {D.mean():.7f} N lengths {R.mean():.7f} both {H.mean():.7f}')
            for name,value in [('direction first',dr),('direction last',dr_last),('length first',rd),('length last',rd_last),('symmetric direction',direction),('symmetric length',radial),('both',direction+radial)]:
                print(f'{group:4} {name:19} % of natural {fmt(bs.stat(value),8)}; %G {fmt(bs.stat(100*value,g),5)}')
            if group=='all':
                dirs[dep],lens[dep]=direction,radial
                results[dep+'dir'],results[dep+'rad']=bs.stat(direction),bs.stat(radial)
            else:
                results[dep+'Ddir']=bs.stat(dr)
                results[dep+'recover']=bs.stat(100*(dr+rd_last),g)
                bs.report('dot absolute-PR recovery %',100*(M-H),M-N)
        if dep=='post':
            u,v,z = h('unitN'),h('unitM'),h('unitPatch')
            print('Unit length exactly before re-centering, identical pre/post directions:')
            print(f'unit N {u.mean():.8f} unit M {v.mean():.8f} unit dot repair {z.mean():.8f}')
            bs.report('unit G % natural',100*(v-u)/u)
            bs.report('unit dot recovery %',100*(v-z)/u,(v-u)/u)
            print('\nPOST CONTROL PATCHES | PR and % gap removed | strictly disjoint pair is trimmed')
            for name in ('dotBoth','random','trimD','trimO'):
                y = h(name)
                pct = 100*(M-y)/N
                print(f'{name:10} PR {fmt(bs.stat(y))}; %G {fmt(bs.stat(100*pct,g),5)}; raw-PR recovery % {fmt(bs.stat(100*(M-y),M-N),5)}')
            for key,better,baseline in (('randomContrast','dotBoth','random'),('strictContrast','trimD','trimO')):
                diff = h(baseline)-h(better)
                results[key] = bs.report(key+' pp of gap',10000*diff/N,g,digits=5)
                bs.report(key+' raw PR',diff)
                print(key,'better blocks',int((diff>0).sum()),'of',B)
            for i,key in enumerate(('random','trimD','trimO')):
                vals = controls[:,i,:]
                check_error('mask averages',h(key)-vals.mean(1))
                rec = 10000*((M[:,None]-vals)/N[:,None]).mean(0)/g.mean()
                print(f'{key} across {K} aligned mask draws: min-max %G {rec.min():.5f} to {rec.max():.5f} (range, not CI)')
    print('\nAMPLIFICATION | points of the within-stage percentage gap (M-N)/N')
    bs.report('post G minus pre G',gaps['post']-gaps['pre'])
    bs.report('post minus pre direction term',dirs['post']-dirs['pre'])
    bs.report('post minus pre length term',lens['post']-lens['pre'])
    tabulate(m,pages,bs,nq,mq,common)
    print('\nPREREGISTERED TESTS | 95% lower bounds >0 unless noted')
    A = all(results[k][1]>0 for k in ('postrawcos','postctrcos2','postDdir'))
    BB = results['postQ'][1]>0 and results['postDD'][1]>50
    C = results['postrecover'][1]>50 and min(results['randomContrast'][1],results['strictContrast'][1])>0
    print('prerequisite post G',results['postG'][1]>0,'pre G positive',results['preG'][1]>0,'amplification positive',bs.stat(gaps['post']-gaps['pre'])[1]>0)
    print('A shared direction',A,'B DD >50% net Q',BB,'C >50% PR recovery and both controls',C)
    print('DD upper <50%',results['postDD'][2]<50,'recovery upper <50%',results['postrecover'][2]<50)
    print('separate pre length offset',results['prerad'][2]<0 and results['predir'][1]>0)
    passes = sum((A,BB,C))
    if results['postG'][1]<=0: verdict='UNRESOLVED' if results['postG'][2]>=0 else 'REVERSED'
    elif passes==3: verdict='SUPPORTED'
    elif passes: verdict='PARTIALLY SUPPORTED'
    elif min(results['postDD'][2],results['postrecover'][2])<50: verdict='REFUTED'
    else: verdict='UNRESOLVED'
    return f'D103 {verdict} {passes}/3'

def main():
    start = time.monotonic()
    print('D103 daughter-eim1 | phase: endpoints and geometry |',datetime.now().astimezone().isoformat())
    s.check('START')
    source = sha('analyze.py')
    print('analyze.py sha256',source)
    m = s.model()
    ids = data(m)
    counts = t.bincount(ids.flatten(),minlength=VOC)
    common = counts.topk(10).indices.tolist()
    print('Exploratory common group = top 10 by natural count',[(m.vocab[k],int(counts[k])) for k in common])
    assert m.id['。'] in common
    rg = t.Generator().manual_seed(MASK_SEED)
    rows,nq,mq,controls = [],[],[],[]
    with open('blocks.tsv','w',encoding='utf8') as out:
        for i,page in enumerate(ids):
            r,n,mismatch,ctrl = block(m,page,i,rg,common)
            if i==0:
                writer = csv.DictWriter(out,fieldnames=list(r),delimiter='\t',lineterminator='\n')
                writer.writeheader()
            writer.writerow(r)
            out.flush()
            rows.append(r); nq.append(n); mq.append(mismatch); controls.append(ctrl)
            if i==0 or (i+1)%8==0: print('analyzed blocks',i+1,'elapsed',f'{time.monotonic()-start:.1f}s')
    result = report(m,ids,rows,t.stack(nq),t.stack(mq),t.stack(controls),common)
    print('\nNUMERIC GATES | max absolute discrepancies, tolerance 1e-8')
    for key,v in errors.items(): print(key,f'{v:.4e}')
    print('stock natural pages',B*P,'literal hybrids 450, positions 0 1 8 40 80 all 9 shifts; donor derangements and aligned ids checked')
    print('wrong-reader control: substituting target natural states for hybrid final states; min over blocks of peak error',f"{min(r['changed_peak'] for r in rows):.6f}",'>1e-6')
    for filename in ('blocks.tsv','tokens.tsv'): print(filename,'sha256',sha(filename))
    assert source==sha('analyze.py')
    print('all gates PASS | elapsed',f'{time.monotonic()-start:.1f}s')
    return result

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8') as out, redirect_stdout(s.Both(out)), t.no_grad():
        try:
            result = main()
        except Exception:
            traceback.print_exc(file=sys.stdout)
            raise
        finally:
            s.check('END')
        print(result)
