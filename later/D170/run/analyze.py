"""D170. Run from here: dispatcher/dpy analyze.py
The only project imports are read-only (via sample). No numpy, network or training.
On a clean run sample.py constructs the pages; on replay require the hashed sample.
"""
import sys
sys.dont_write_bytecode = True
import csv, gzip, io, json, math, random, time, traceback
from collections import Counter, defaultdict
from pathlib import Path
import sample as s
from sample import t, daughter, DT, NT, NP, NM, T, B, WIDTH, FIRST, sha

PAIR_SEED = 1702720001
BOOT_SEED = 1702720002
DRAWS = 10000
FRESH_HASH = '132836bae51bf4bc2352258f7d4e4740a9c284ed1890123e1da5121365b353d7'
CONTROLS = {'nl':'\n','I':'我','of':'的','stop':'。'}
TYPES = {'mark':'~', **CONTROLS}
PAGES_P = range(NT,NT+NP)
PAGES_M = range(NT+NP,WIDTH)
ROWS = NT*T
ORDER = t.arange(ROWS)
WHO, POS = ORDER//T, (ORDER%T)+1
STAGES = 'NPRMESJ'
errors = defaultdict(float)
counts = Counter()
prev = defaultdict(Counter)

def emit(*args):
    print(*args,file=log,flush=True)
    print(*args,flush=True)

def close(tag,difference):
    if isinstance(difference,t.Tensor): e = difference.abs().max().item()
    else: e = abs(difference)
    assert math.isfinite(e) and e<1e-8, (tag,e)
    errors[tag] = max(errors[tag],e)

def data(m):
    if not s.FRESH.exists(): s.run(m)
    receipt = s.LOG.read_text(encoding='utf8')
    assert 'sampling PASS' in receipt and sha(s.FRESH)==FRESH_HASH
    for path in (s.FRESH,s.WEIGHT,s.CONFIG,daughter.__file__,'PREREG.md','poem.txt','sample.py'):
        assert sha(path) in receipt, path
    emit(receipt.rstrip())
    rows=[]
    for line in s.FRESH.read_text(encoding='utf8').splitlines():
        r = json.loads(line); b,i = divmod(len(rows),WIDTH)
        assert r['seed']==FIRST+len(rows) and r['block']==b and r['role']==s.role(i)
        rows.append(s.parse(m,r['text']))
    assert len(rows)==WIDTH*B and (set(PAGES_P).isdisjoint(PAGES_M)) and NT==NP
    return t.tensor(rows).view(B,WIDTH,T+1)

def plan(m,b,pages,writer):
    # Random draws depend on tokens, never states. Indices are target-major,
    # t in 1..80; columns in a donor assignment are always at the target time.
    rng=random.Random(PAIR_SEED+b)
    toks=pages.tolist()
    ids={k:m.id[v] for k,v in TYPES.items()}
    P,M,S=[[-1]*ROWS for _ in range(3)]
    groups=defaultdict(list)
    for j in range(1,T+1):
        cand=defaultdict(list); cell=defaultdict(list)
        for u in PAGES_M: cand[toks[u][j-1]].append(u)
        perm=rng.sample(PAGES_P,NT)
        assert sorted(perm)==list(PAGES_P)
        for i in range(NT):
            q=i*T+(j-1); P[q]=perm[i]
            y,pr=toks[i][j],toks[i][j-1]
            if y in ids.values(): cell[y,pr].append(q)
        # Fresh injection within type and (position, predecessor) cell. A
        # donor can serve two different types but not twice in a type at t.
        kept=defaultdict(list)
        for (y,pr),qs in cell.items():
            pool=cand[pr]; n=min(len(qs),len(pool))
            for q,u in zip(rng.sample(qs,n),rng.sample(pool,n)):
                assert M[q]==-1 and toks[u][j-1]==pr
                M[q]=u; kept[y].append(q)
            assert sum(M[q]>=0 for q in qs)==n
        for qs in kept.values(): assert len(set(M[q] for q in qs))==len(qs)
        marks=kept[ids['mark']]
        for q,u in zip(marks,rng.sample(PAGES_M,len(marks))): S[q]=u
        groups['mark'].extend(marks)
        groups['all'].extend(i*T+j-1 for i in range(NT) if toks[i][j]==ids['mark'])
        for k in CONTROLS:
            other=kept[ids[k]]; n=min(len(marks),len(other))
            groups['mark_'+k].extend(rng.sample(marks,n))
            groups[k].extend(rng.sample(other,n))
    P,M,S=map(lambda x:t.tensor(x,dtype=t.long),(P,M,S))
    groups={name:t.tensor(sorted(g),dtype=t.long) for name,g in groups.items()}
    eligible=groups['mark']; allmark=groups['all']
    tokens=pages[WHO,POS]; prior=pages[WHO,POS-1]; beforeP=pages[P,POS-1]
    assert int(POS.min())==1 and int(POS.max())==T
    assert t.equal(allmark,ORDER[tokens==ids['mark']])
    assert t.equal(eligible,allmark[M[allmark]>=0]) and t.equal(eligible,ORDER[S>=0])
    assert (P>=NT).all() and (P<NT+NP).all()
    assert (M[M>=0]>=NT+NP).all() and (S[S>=0]>=NT+NP).all()
    hit=ORDER[M>=0]
    assert t.equal(pages[M[hit],POS[hit]-1],prior[hit])
    for k in CONTROLS:
        a,c=groups['mark_'+k],groups[k]
        assert (M[a]>=0).all() and (M[c]>=0).all()
        assert (tokens[a]==ids['mark']).all() and (tokens[c]==ids[k]).all()
        assert t.equal(t.bincount(POS[a],minlength=T+1),t.bincount(POS[c],minlength=T+1))
        counts['exact position paired panel-blocks']+=1
    labels=[[] for _ in range(ROWS)]
    for k,g in groups.items():
        assert len(g)==len(g.unique())
        for q in g.tolist(): labels[q].append(k)
    for k,v in ids.items():
        counts['observed_'+k]+=int((tokens==v).sum())
        counts['eligible_'+k]+=int(((tokens==v)&(M>=0)).sum())
        counts['positions_'+k]+=len(groups[k])
        for suffix,values in (('target',prior),('P',beforeP)):
            prev[k+'_'+suffix].update(values[groups[k]].tolist())
    prev['all_target'].update(prior[allmark].tolist())
    prev['mark_S'].update(pages[S[eligible],POS[eligible]-1].tolist())
    counts['incidental mark']=counts['incidental mark']+int((beforeP[eligible]==prior[eligible]).sum())
    counts['same token P']+=int((pages[P,POS]==tokens).sum())
    counts['mark differs earlier M']+=int(((pages[M[eligible]]!=pages[WHO[eligible]]) & (t.arange(T+1)<POS[eligible,None]-1)).any(1).sum())
    offset=FIRST+b*WIDTH
    for q,(p,u,v) in enumerate(zip(P.tolist(),M.tolist(),S.tolist())):
        i,j=divmod(q,T)
        writer.writerow((b,offset+i,j+1,toks[i][j+1],toks[i][j],offset+p,toks[p][j],offset+u if u>=0 else '',offset+v if v>=0 else '',toks[v][j] if v>=0 else '',','.join(labels[q])))
    return P,M,S,groups

def stock(m,ids):
    """Observe only. h at entry to each attention layer, and final RMS."""
    trace=[]; original=daughter.rms_norm
    def capture(x):
        y=original(x);trace.append(y);return y
    daughter.rms_norm=capture
    try: m.forward(ids)
    finally: daughter.rms_norm=original
    assert len(trace)==5
    return trace[0],trace[2],trace[4]

class Reader:
    """Recompute the last TWO slots of each hybrid with cached intact earlier
    slots. Queries and outputs at t-1 and t are independent of all future rows.
    The delayed half at t-1 is inherited; the delayed half at t is NEW.
    """
    def __init__(self,m,pages):
        self.m=m;self.pages=pages
        h0,h1,self.N=[t.cat(z) for z in zip(*(stock(m,a) for a in pages.split(16)))]
        self.cache=[]
        for l,h in enumerate((h0,h1)):
            layer=[]
            for i in range(2):
                n=f'layers.{l}.heads.{i}.'
                q,k,v,o=[m.W[n+z].T for z in 'qkvo']
                keys=h@k
                delayed=t.zeros_like(keys)
                delayed[:,1:,:64]=keys[:,:-1,:64]; delayed[:,:,64:]=keys[:,:,64:]
                layer.append((q,k,v,o,delayed,h@v,m.W[f'position.{i}']))
            self.cache.append(layer)
    def chunk(self,src,end,two):
        mx=int(end.max())+1
        col=t.stack((end-1,end),1); row=t.arange(len(src))[:,None]
        future=t.arange(mx)>col[:,:,None]
        x=self.m.embed[two]
        for l,layer in enumerate(self.cache):
            h=daughter.rms_norm(x); add=0
            for wq,wk,wv,wo,K,V,pos in layer:
                # advanced indexing copies; the bank is not modified
                k=K[src,:mx]; v=V[src,:mx]
                new=h@wk
                k[row,col,64:]=new[:,:,64:]
                k[row[:,0],end,:64]=new[:,0,:64]
                v[row,col]=h@wv
                score=(h@wq)@k.transpose(1,2)/math.sqrt(128)+pos[col,:mx]
                att=score.masked_fill_(future,-t.inf).softmax(2)
                add=add+(att@v)@wo
            x=x+add
            x=x+(daughter.rms_norm(x)@self.m.W[f'layers.{l}.first'].T).relu()@self.m.W[f'layers.{l}.second'].T
        return daughter.rms_norm(x[:,1])
    def get(self,arm,g,src,last,validate):
        end=POS[g]; two=t.stack((last,self.pages[WHO[g],end]),1)
        order=end.argsort(); result=t.empty(len(g),128,dtype=DT)
        assert len(g)>0 and int(end.min())>=1 and int(end.max())<=T
        for ix in order.split(64): result[ix]=self.chunk(src[ix],end[ix],two[ix])
        assert t.isfinite(result).all()
        if validate:
            # Literal stock on the actual prefix, not the padded donor. Check
            # every distinct position in this arm on the first block.
            for j in end.unique().tolist():
                ix=t.where(end==j)[0][:2]
                literal=t.cat([self.pages[src[ix],:j-1],two[ix]],1)
                assert t.equal(literal[:,-1],self.pages[WHO[g[ix]],j])
                if arm in 'NPMS': assert t.equal(literal[:,:j],self.pages[src[ix],:j])
                assert t.equal(literal[:,0],t.zeros(len(ix),dtype=t.long))
                close('literal stock '+arm,stock(self.m,literal)[-1][:,-1]-result[ix]);counts['literal_'+arm]+=len(ix)
                counts['literal_max_t']=max(j,counts['literal_max_t'])
        equal=(self.pages[src,end]==two[:,1])&(self.pages[src,end-1]==last)
        if equal.any(): close('incidental identity '+arm,result[equal]-self.N[src[equal],end[equal]])
        return result

def branches(m,pages,P,M,S,groups,b):
    reader=Reader(m,pages); check=b==0
    N=reader.N[:NT,1:].reshape(ROWS,128).contiguous()
    if check: close('all natural targets',reader.get('N',ORDER,WHO,pages[WHO,POS-1],True)-N)
    base=reader.get('P',ORDER,P,pages[P,POS-1],check)
    assert float((N-base).abs().max())>1e-6
    z={'N':N,'P':base,'R':N}
    ids=groups['mark']
    union=t.cat([ids]+[groups[k] for k in CONTROLS]).sort().values
    assert len(union)==len(union.unique()) and (M[union]>=0).all()
    for arm,idx,bank,source_for_last in [('M',union,M,M),('E',union,P,WHO),('S',ids,S,S),('J',ids,P,S)]:
        donor=bank[idx]; end=POS[idx]; last=pages[source_for_last[idx],end-1]
        if arm in 'ME': assert t.equal(last,pages[WHO[idx],end-1])
        if arm in 'EJ': assert t.equal(donor,P[idx])
        vals=reader.get(arm,idx,donor,last,check)
        if arm in 'EJ':
            same=last==pages[P[idx],end-1]
            if same.any(): close('no-op '+arm,vals[same]-base[idx[same]])
            counts['no-op '+arm]+=int(same.sum())
        z[arm]=t.full_like(N,t.nan);z[arm][idx]=vals
    assert float((z['E'][ids]-base[ids]).abs().max())>1e-6
    return z

def unit(y):return y/y.norm(dim=1,keepdim=True)

def calc(y,idx,nat,validate):
    # Full cloud re-centered from scratch, with no non-panel row movements
    # prior to centering. Pair sums exclude self; inverse PR includes self.
    X=y-y.mean(0); C=X.T@X; energy=C.trace(); Q=C.square().sum()/energy.square()
    x=X[idx]; yc=y[idx]; v=unit(yc); u=unit(x); n=len(idx)
    A=((u.T@u).square().sum()-n)/(n*(n-1))
    raw=(v.sum(0).square().sum()-n)/(n*(n-1))
    dist=1-(unit(nat[idx])*v).sum(1).mean()
    qg=((x@C)*x).sum()/energy.square()
    if validate:
        off=~t.eye(n,dtype=t.bool)
        close('direct centered cosine squared',(u@u.T)[off].square().mean()-A)
        close('direct raw cosine',(v@v.T)[off].mean()-raw)
        close('explicit endpoint Q',(x@X.T).square().sum()/energy.square()-qg)
        eig=t.linalg.eigvalsh(C)
        close('PR eigenvalues',eig.sum().square()/eig.square().sum()-1/Q)
        close('recentered mean',X.mean(0))
    result=dict(PR=float(1/Q),Q=float(Q),part=float(qg),A=float(A),raw=float(raw),dist=float(dist))
    assert all(math.isfinite(v) for v in result.values())
    return result

def replace(base,g,donation):
    y=base.clone(); y[g]=donation[g];return y

def score(b,key,idx,z):
    row=dict(block=b,panel=key,n=len(idx))
    assert len(idx)>=2
    for arm in STAGES:
        if key=='all' and arm not in 'NPR': continue
        if key!='mark' and arm in 'SJ': continue
        y=z[arm] if arm in 'NP' else replace(z['P'],idx,z[arm])
        stats=calc(y,idx,z['N'],b==0 and key=='mark')
        row.update({arm+'_'+k:v for k,v in stats.items()})
    if key=='mark':
        close('complete panel restoration',replace(replace(z['P'],idx,z['M']),idx,z['N'])-replace(z['P'],idx,z['N']))
        close('no patch limit',replace(z['P'],idx,z['P'])-z['P'])
        close('complete cloud restoration',replace(z['P'],ORDER,z['N'])-z['N'])
        if b==0:
            wrong=z['P']-z['N'].mean(0)
            c=wrong.T@wrong
            delta=abs(float(c.trace().square()/c.square().sum())-row['P_PR'])
            emit('negative check: freeze natural center on P; block 0 PR absolute shift',f'{delta:.9f}')
            assert delta>1e-6
    return row

def measure(m,all_pages):
    start=time.monotonic();rows=defaultdict(list)
    ledger=io.StringIO();writer=csv.writer(ledger,delimiter='\t',lineterminator='\n')
    writer.writerow(('block','target_seed','t','id','prev_id','P_seed','P_prev','M_seed_if_paired','S_seed','S_prev','panels'))
    for b,pages in enumerate(all_pages):
        P,M,S,groups=plan(m,b,pages,writer)
        z=branches(m,pages,P,M,S,groups,b)
        for name,g in groups.items():
            if len(g)<2:
                assert name not in ('all','mark'), 'insufficient mark panel: unresolved'
                continue
            rows[name].append(score(b,name,g,z))
        if b==0 or (b+1)%8==0: emit('measured blocks',b+1,'elapsed seconds',round(time.monotonic()-start,2))
    Path('pairs.tsv.gz').write_bytes(gzip.compress(ledger.getvalue().encode(),compresslevel=5,mtime=0))
    with open('blocks.tsv','w',encoding='utf8') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows['mark'][0]),delimiter='\t',lineterminator='\n')
        writer.writeheader()
        for group in rows.values(): writer.writerows(group)
    return rows

def summary(x):
    assert t.isfinite(x).all()
    lo,hi=t.quantile(x[1:],t.tensor([.025,.975],dtype=DT)).tolist()
    return float(x[0]),lo,hi

def fmt(x,d=5):
    a,lo,hi=summary(x)
    return f'{a:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]'

def ratio(num,den,d=3):
    _,lo,hi=summary(den)
    if lo<=0<=hi or (den==0).any(): return 'UNSTABLE'
    return fmt(100*num/den,d)

def bootstrap(n):
    g=t.Generator().manual_seed(BOOT_SEED)
    ix=t.randint(n,(DRAWS,n),generator=g)
    counts=t.zeros((DRAWS,n),dtype=DT).scatter_add_(1,ix,t.ones_like(ix,dtype=DT))
    return t.cat((t.ones((1,n),dtype=DT),counts))/n

def draws(rows,W):
    arms=[a for a in STAGES if a+'_PR' in rows[0]]
    columns={k:t.tensor([v[k] for v in rows],dtype=DT) for k in rows[0] if k not in ['panel','block']}
    # Each block has its own natural-PR denominator BEFORE taking means.
    for a in arms:
        columns[a+'_H']=100*(columns[a+'_PR']-columns['R_PR'])/columns['N_PR']
    columns['G']=100*(columns['P_PR']-columns['N_PR'])/columns['N_PR']
    return {k:W@v for k,v in columns.items()}

def coverage(m,rows):
    emit('\nSAMPLE AND TARGET LEDGER')
    emit(f'{NT*B} targets, {NP*B} P donors, {NM*B} M donors. Private banks; {NT*T} rows/cloud; positions 1..{T} including final draw; excluded {NT*B} prompt rows. Total natural rows {B*ROWS}.')
    emit('RNG: pairing random.Random seed',PAIR_SEED,'+ zero-based block. S uses M bank unconditioned; J uses S predecessor.')
    emit('A target need not match its donor token. Incidental same current id in P:',counts['same token P'])
    for name,ch in TYPES.items():
        n,k,c=[counts[p+'_'+name] for p in ('observed','eligible','positions')]
        emit(f'{name} {ch!r}: observed {n} eligible {k} ({100*k/n:.3f}%) in panel {c}')
    for name,c in prev.items():
        head=c.most_common(8); n=c.total()
        emit('predecessors',name,'n',n,' '.join(f'{m.vocab[k]!r} {v} ({100*v/n:.3f}%)' for k,v in head),'other',n-sum(v for _,v in head))
    k=counts['eligible_mark']; n=counts['observed_mark']
    assert sum(r['n'] for r in rows['mark'])==k and sum(r['n'] for r in rows['all'])==n
    inc,diff=counts['incidental mark'],counts['mark differs earlier M']
    sizes=[r['n'] for r in rows['mark']]
    emit(f'~ eligible {k}/{n} ({100*k/n:.3f}%), excluded {n-k} without distinct M partner; min {min(sizes)} max {max(sizes)} per block')
    emit(f'P predecessor already correct {inc}/{k} ({100*inc/k:.3f}%); E changed {k-inc}. M predecessor matches {k}/{k}, earlier text differs {diff}/{k} ({100*diff/k:.3f}%)')
    emit('pairwise exact t histograms checked:',counts['exact position paired panel-blocks'],'panel-blocks; every paired target id, predecessor, disjoint bank and nonreuse at t within type checked')
    return k/n>=.9 and len(sizes)==B and min(sizes)>=2

def mainstats(z):
    emit('\nPRIMARY | internal eligible ~ | N natural; P position; R natural panel in P; M matched; E edit; S bank sham; J edit sham')
    emit('A squared cosine after whole-cloud centering; raw cosine about origin; each excludes self. dist = paired raw 1-cos with own natural row.')
    emit('H = 100(PR_arm - PR_R)/PR_N blockwise; H_R zero by construction. PR_R uses a new center.')
    G=z['G'];L=z['N_A']-z['P_A'];H=z['P_H']
    Q=z['N_Q']-z['P_Q']; part=z['N_part']-z['P_part']
    emit('full mismatch gap G % of natural PR',fmt(G,6))
    emit('Q(N-P)',fmt(Q,9),'panel endpoints',fmt(part,9),'share %',ratio(part,Q,4))
    emit('panel patch H_P (% of natural PR)',fmt(H,6),'as % of G',ratio(H,G,4))
    for a in STAGES:
        emit(f"{a} PR {fmt(z[a+'_PR'],6)} H {fmt(z[a+'_H'],6)}")
        emit(f"{a} A {fmt(z[a+'_A'],7)} raw {fmt(z[a+'_raw'],7)} paired_dist {fmt(z[a+'_dist'],7)}")
    for metric,ref,base in [('A','N',L),('A','R',z['R_A']-z['P_A']),('raw','N',z['N_raw']-z['P_raw']),('H','R',H),('dist','N',z['P_dist'])]:
        label=metric+'-'+ref
        if label in ('A-N','H-R'): label+=' PRIMARY'
        emit('\n'+label+' P loss/patch',fmt(base,7))
        for a in 'MESJ':
            arm=z[a+'_'+metric]
            residual=arm if metric in ('H','dist') else z[ref+'_'+metric]-arm
            effect=base-residual
            emit(f'{a} remaining {fmt(residual,7)} removed {fmt(effect,7)} gone % {ratio(effect,base)}')
        delta=z['M_'+metric]-z['E_'+metric]
        if metric in ('H','dist'): delta=-delta
        emit('M minus E recovery pp',ratio(delta,base))
    return G,L,H

def sensitivity(z):
    q=z['N_Q']-z['P_Q']; part=z['N_part']-z['P_part']
    emit('\nALL INTERNAL ~ (including any unmatched), P vs restoration only')
    emit('A loss',fmt(z['N_A']-z['P_A'],7),'raw loss',fmt(z['N_raw']-z['P_raw'],7))
    emit('panel endpoints Q(N-P)',fmt(part,9),'share %',ratio(part,q,4))
    emit('R PR',fmt(z['R_PR'],6),'H_P % natural',fmt(z['P_H'],6),'% G',ratio(z['P_H'],z['G'],4))

def controls(rows):
    emit('\nPAIRWISE POSITION CONTROLS: token and ~ each patch only their own matched subset of P. Draws are paired; unstable denominator -> no fraction.')
    emit('L = N - P centered angle; H = P patch (% natural PR). Removed = absolute drop in L or H; gone = relative %, including signed reversals.')
    for k,v in CONTROLS.items():
        panel=rows['mark_'+k]; ctrl=rows[k]
        common=[(r['block'],r['n']) for r in panel]
        assert common==[(r['block'],r['n']) for r in ctrl]
        n=sum(u[1] for u in common)
        emit(f'\n{k} {v!r} vs ~: {n} per side in {len(common)} blocks; {B-len(common)} omitted')
        if not panel: continue
        W=bootstrap(len(panel)); left=draws(panel,W); right=draws(ctrl,W)
        for name,z in [('~',left),(k,right)]:
            L=z['N_A']-z['P_A'];H=z['P_H']
            emit(name,'L',fmt(L,6),'H',fmt(H,6),'% G',ratio(H,z['G']))
            for arm in 'ME':
                A=z[arm+'_A']-z['P_A'];P=H-z[arm+'_H']
                emit(name,arm,'L removed',fmt(A,6),'gone %',ratio(A,L),'H removed',fmt(P,6),'gone %',ratio(P,H))
        emit('~ minus control: L',fmt(left['N_A']-left['P_A']-right['N_A']+right['P_A'],6),'H',fmt(left['P_H']-right['P_H'],6))
        for arm in 'ME':
            emit('~ minus control',arm,'L removed',fmt(left[arm+'_A']-left['P_A']-right[arm+'_A']+right['P_A'],6),'H removed',fmt(left['P_H']-left[arm+'_H']-right['P_H']+right[arm+'_H'],6))

def decision(z,coverage_ok,G,L,H):
    emit('\nPREREGISTERED VERDICT | recovery band [75%, 125%] both active arms; sham upper bounds <50%; coverage >=90%; G,L,H_P lower >0')
    gates=coverage_ok and all(summary(x)[1]>0 for x in (G,L,H))
    emit('coverage gate',coverage_ok,'all prerequisites',gates)
    if not gates: return 'D170 UNRESOLVED: prerequisite failed'
    decisions=[]
    for metric,base in [('A',L),('H',H)]:
        active=[]; null=[]
        for a in 'MESJ':
            gain=z[a+'_A']-z['P_A'] if metric=='A' else H-z[a+'_H']
            result=summary(100*gain/base)
            (active if a in 'ME' else null).append(result)
        yes=all(lo>=75 and hi<=125 for _,lo,hi in active) and all(hi<50 for _,_,hi in null)
        no=any(hi<75 or lo>125 for _,lo,hi in active)
        status='PASS' if yes else ('CONTRADICTED' if no else 'UNRESOLVED')
        emit(metric,status,'bank sham and edit sham under ceiling',all(hi<50 for _,_,hi in null))
        decisions.append(status)
    n=decisions.count('PASS')
    status='SUPPORTED' if n==2 else ('PARTIALLY SUPPORTED' if n==1 else ('REFUTED' if 'CONTRADICTED' in decisions else 'UNRESOLVED'))
    return f'D170 {status} {n}/2'

@t.inference_mode()
def main():
    start=time.monotonic(); code=sha('analyze.py')
    emit('D170 | Daughter EIM-1 | final RMS geometry |',s.now())
    emit('analyze.py sha256',code)
    s.check('START',emit)
    m=s.model();all_pages=data(m)
    emit('analysis torch',t.__version__,'threads',t.get_num_threads(),'interop',t.get_num_interop_threads(),'device',m.embed.device,'dtype',m.embed.dtype,'nice',s.os.nice(0))
    rows=measure(m,all_pages)
    coverage_ok=coverage(m,rows)
    emit(f'\n{DRAWS} paired whole-block resamples with replacement, torch seed {BOOT_SEED}; recomputed ratios; 95% marginal percentile intervals')
    W=bootstrap(B);z=draws(rows['mark'],W)
    G,L,H=mainstats(z)
    sensitivity(draws(rows['all'],W));controls(rows)
    emit('\nGATES | comparisons absolute max errors <1e-8')
    for key,e in sorted(errors.items()): emit(key,f'{e:.5e}')
    literals=sum(counts['literal_'+a] for a in 'PMESJ')
    emit('natural endpoint comparisons',ROWS,'literal hybrids',literals,'through t',counts['literal_max_t'],'by arm',[(a,counts['literal_'+a]) for a in 'PMESJ'])
    emit('unchanged E edits checked (union)',counts['no-op E'],'unchanged J edits',counts['no-op J'])
    assert literals>=100 and counts['literal_max_t']==T and counts['no-op E'] and counts['no-op J']
    assert all(counts['literal_'+a] for a in 'PMESJ') and sha('analyze.py')==code
    for path in ('pairs.tsv.gz','blocks.tsv'): emit(path,'sha256',sha(path))
    emit('numerical gates PASS; nontrivial P and E displacement >1e-6 in each block')
    verdict=decision(z,coverage_ok,G,L,H)
    emit('elapsed analysis seconds',round(time.monotonic()-start,2),s.now())
    return verdict

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8') as log:
        try: verdict=main()
        except Exception:
            traceback.print_exc(file=log);raise
        finally: s.check('END',emit)
        emit(verdict)
