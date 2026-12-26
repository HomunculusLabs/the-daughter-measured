"""D85 | old age in the window. From this directory run via dpy analyze.py.
Without marks, produces only blinded sheet + gates. Use dpy stream.py for just that phase.
With locked marks, writes output.txt; run again for the same analysis. Rebuild derived data
from scratch by moving blocks/ aside first. No changes to weights or repositories.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import json, math, re, statistics, collections
import random
import torch
import stream as s
from stream import N,L,B,D,CUTS,SHOCK,TRACK,PROBE,FIRST,sha

# Optional clock contingency, frozen before inspection (PREREG). The unmodified
# stream.assignment still controls which rolling twins are generated in the cache.
RAW_PLAN=s.assignment
RAW_SHEET=s.sheet
if Path('budget.txt').exists():
    N=int(Path('budget.txt').read_text())
    assert 96<=N<=s.N and N%B==0
    s.N=N

def readplan():
    if N==576:
        return RAW_PLAN()
    r=random.Random(851090)
    pool=[u for u,a in RAW_PLAN() if a=='roll' and u<N]
    sets=min(20,N//27,len(pool)//5)
    rolls=r.sample(pool,sets*5)
    rest=[u for u in range(N) if u not in rolls]
    r.shuffle(rest)
    rows=[]
    for _ in range(sets):
        arms=s.MARKERS[:5]*5+['disrupted']*2
        r.shuffle(arms)
        for a in arms:
            rows.append((rolls.pop() if a=='roll' else rest.pop(),a))
    assert not rolls and len(set(u for u,_ in rows))==sets*27
    return rows

def readsheet(text,roll):
    if N==576:
        return RAW_SHEET(text,roll)
    rows=[]
    for i,(u,a) in enumerate(readplan(),1):
        j=dict(early=17,first=97,old=609,cross=561,roll=561,disrupted=97)[a]
        line=roll[u] if a=='roll' else text[u][j:j+32]
        if a=='disrupted':
            letters=[ch for ch in line if ch not in s.NON]
            random.Random(6002001+u).shuffle(letters)
            line=''.join(ch if ch in s.NON else letters.pop() for ch in line)
        assert len(line)==32
        rows.append(f'{i:03} '+line.replace('\n','⏎'))
    return '\n'.join(rows)+'\n'

if N!=576:
    s.sheet=readsheet
    # The original progress label in stream.prepare() has a fixed sheet size.
    import builtins
    def announce(*args,**kw):
        if args and args[0]=='sheet 540 rows sha256':
            args=(f'sheet {len(readplan())} rows sha256',)+args[1:]
        builtins.print(*args,**kw)
    s.print=announce

# Literal labels, enough precision to distinguish all prereg thresholds.
REPS=6000
W={}

def bootstrap(n,salt=0):
    key=(n,salt)
    if key not in W:
        g=torch.Generator().manual_seed(852525+n+salt*1009)
        draws=torch.randint(n,(REPS,n),generator=g)
        z=torch.ones((REPS,n),dtype=D)
        W[key]=torch.zeros_like(z).scatter_add_(1,draws,z)/n
    return W[key]

def ci(name,x,other=None):
    # Independent arms only if other is supplied. For paired comparisons x is within-seed difference.
    x=x.to(D).flatten()
    assert torch.isfinite(x).all()
    est=x.mean()
    sims=bootstrap(len(x))@x
    if other is not None:
        other=other.to(D).flatten()
        assert torch.isfinite(other).all()
        est-=other.mean()
        sims-=bootstrap(len(other),1)@other
    lo,hi=torch.quantile(sims,torch.tensor([.025,.975],dtype=D)).tolist()
    print(f'{name}: {float(est):+.5f} [{lo:+.5f}, {hi:+.5f}]')
    return float(est),lo,hi

def ratio(name,a,b):
    assert a.shape==b.shape and a.ndim==1
    sims=(bootstrap(len(a))@a)/(bootstrap(len(b))@b)
    lo,hi=torch.quantile(sims,torch.tensor([.025,.975],dtype=D)).tolist()
    est=float(a.mean()/b.mean())
    print(f'{name}: {est:.5f} [{lo:.5f}, {hi:.5f}]')
    return est

def metrics(ids,meas,m):
    # Ignore the starter for all observed n-grams. A previous match may overlap but must end earlier.
    f=ids[:,1:].contiguous()
    assert tuple(f.shape)==(N,L)
    x={k:meas[:,:,j] for j,k in enumerate(TRACK)}
    g=f.unfold(1,4,1)@torch.tensor([384**3,384**2,384,1])
    match=torch.zeros_like(f,dtype=torch.bool)
    trip=torch.zeros_like(f,dtype=torch.bool)
    for lag in range(1,33):
        match[:,3+lag:] |= (g[:,lag:]==g[:,:-lag])
        if lag<=12:
            same=(f[:,lag:]==f[:,:-lag]).unfold(1,2*lag,1).all(-1)
            trip[:,3*lag-1:] |= same
    x['R']=match.double()
    x['triple']=trip.double()
    x['mark']=(f==0).double()
    x['begin']=(ids[:,:-1]==0).double()
    x['content']=~torch.isin(f,torch.tensor([m.id[c] for c in s.NON]))
    lex=torch.zeros_like(f,dtype=D)
    for i,row in enumerate(f.tolist()):
        last={}
        chars=[]
        for j,c in enumerate(row):
            if c in IGNORE:
                continue
            chars.append(c)
            if len(chars)>=4:
                key=tuple(chars[-4:])
                if len(chars)-last.get(key,-9999)<=32:
                    lex[i,j]=1.
                last[key]=len(chars)
        if i<4:
            # Slow independent definition of the primary outcome.
            check=[int(t>=3 and any(row[q-3:q+1]==row[t-3:t+1] for q in range(max(t-32,3),t))) for t in range(L)]
            assert check==match[i].int().tolist()
    x['lex4']=lex
    x['content']=x['content'].double()
    x['pointerH']=x['H']-x['Hv']
    return x

def blocks(f,x):
    z={k:v.reshape(N,10,64).mean(-1) for k,v in x.items()}
    pairs=f[:,1:].reshape(N,10,64)
    u=(pairs[:,:,:-1]*384+pairs[:,:,1:]).sort(-1).values
    z['distinct2']=1.-(u[:,:,1:]==u[:,:,:-1]).double().sum(-1)/63
    return z

def table(label,cols,d):
    print(label,' '.join(cols))
    for i in range(next(iter(d.values())).size(1)):
        print(f'{i+1:02d}', ' '.join(f'{float(d[k][:,i].mean()):.5f}' for k in cols))

def histories(arm,x,z):
    print('\n'+arm+' history conditioning: previous 4-gram R, then previous content vs signs. Descriptive accounting only.')
    r=z['R']
    severe=(r>=.5).double()
    print('severe R>=0.50 blocks 1..10 counts',' '.join(str(int(n)) for n in severe.sum(0)))
    ci(arm+' severe 10 minus 2',severe[:,9]-severe[:,1])
    for variable in ('R','content'):
        keys=['H','C','R','Hv']
        print('variable block level n share '+' '.join(keys))
        shares,means=[],[]
        for b in [2,10]:
            start=(b-1)*64
            prev=x[variable][:,start-1:start+63]
            cut=slice(start,start+64)
            shares.append([]);means.append([])
            for flag in (0,1):
                valid=(prev==flag)
                shares[-1].append(float(valid.double().mean()))
                means[-1].append([float(x[k][:,cut][valid].mean()) for k in keys])
                print(variable,b,flag,int(valid.sum()),' '.join(f'{v:.5f}' for v in [shares[-1][-1]]+means[-1][-1]))
        ss=torch.tensor(shares,dtype=D)
        mu=torch.tensor(means,dtype=D)
        if torch.isfinite(mu).all():
            change_mix=(ss[1]-ss[0])@mu.mean(0)
            within=ss.mean(0)@(mu[1]-mu[0])
            for j,k in enumerate(keys):
                actual=(z[k][:,9]-z[k][:,1]).mean()
                assert abs(float(actual-change_mix[j]-within[j]))<1e-10
                print(f'{arm} by previous {variable} age {k} shift {actual:+.5f} occupancy {change_mix[j]:+.5f} within {within[j]:+.5f}')

def growth(arm,f,x):
    cols='C H Hraw Hv pointerH top posterior R triple mark distinct2 content'.split()
    z=blocks(f,x)
    table('\n'+arm+' block (each 64 steps; 2 and 10 at identical visible lengths)',cols,z)
    print(arm,'Rlex = content-only 4-gram repeat within 32 content steps (pooled by character)')
    print(' '.join(f'{float(a/b):.5f}' for a,b in zip(z['lex4'].sum(0),z['content'].sum(0))))
    def contrast(a,b,label):
        print(arm,'block',a+1,'minus',b+1,label)
        return {k:ci(arm+' '+label+' '+k,z[k][:,a]-z[k][:,b]) for k in cols}
    out=contrast(9,1,'age')
    # Attenuation/stationarity: isolate the first refill and later refills.
    for k in ['C','H','R','triple']:
        ci(arm+' first refill minus initial mature '+k,z[k][:,2]-z[k][:,1])
        ci(arm+' last 2 minus blocks 5-6 '+k,z[k][:,8:10].mean(1)-z[k][:,4:6].mean(1))
    for block in (1,9):
        ratio(arm+' block '+str(block+1)+' Rlex',z['lex4'][:,block],z['content'][:,block])
    print('Across-seed percentiles 10 25 50 75 90, not intervals')
    for k in ['H','R','triple']:
        for b in [1,9]:
            print(arm,'block',b+1,k,' '.join(f'{v:.5f}' for v in torch.quantile(z[k][:,b],torch.tensor([.1,.25,.50,.75,.9],dtype=D))))
    a={k:v[:,128:].reshape(N,8,8,8).mean((1,3)) for k,v in x.items()}
    cols2='C H Hraw Hv pointerH top posterior R triple mark'.split()
    table(arm+' refill octiles 1..8 (seen 65..72 through 121..128; blocks 3..10 pooled)',cols2,a)
    dif={k:ci(arm+' refill last8-first8 '+k,a[k][:,-1]-a[k][:,0]) for k in cols2}
    # Finer ring: compare the steps next to the cuts, not substitutes for same-prefix tests.
    ix=torch.tensor(CUTS)-1
    print(arm,'per-cycle edge, H C R Hv averaged across slides')
    for d in [-8,-2,-1,0,1,7,31,63]:
        print(f'offset {d:+d}',' '.join(f'{float(x[k][:,ix+d].mean()):.5f}' for k in ['H','C','R','Hv']))
    histories(arm,x,z)
    return out,dif,z

def shock(ids,S,P):
    # S:N x 8 x m. P:96 x 8 x 4 x m. Paired prefixes at offsets 0,7,31,63.
    assert S.shape==(N,8,len(SHOCK)) and P.shape==(96,8,4,len(SHOCK))
    assert torch.equal(P[:,:,0,:],S[:96])
    a={k:S[:,:,i] for i,k in enumerate(SHOCK)}
    b={k:v.mean(1) for k,v in a.items()}
    print('\nSAME PAGE at slide, offset 0: FULL=rolling 128 PRUNE=FULL with 63 slots removed CUT=stock 65')
    for k in SHOCK:
        ci('slide '+k,b[k])
    cdrop=ci('CUT-FULL C',b['Cc']-b['Cf'])
    ci('PRUNE-FULL C (direct)',b['Cp']-b['Cf'])
    ci('CUT-PRUNE C (recompute)',b['Cc']-b['Cp'])
    slotshare=ratio('direct C drop / total C drop',b['Cf']-b['Cp'],b['Cf']-b['Cc'])
    ratio('C drop relative to FULL',b['Cf']-b['Cc'],b['Cf'])
    h=ci('CUT-FULL H',b['Hc']-b['Hf'])
    ci('CUT-FULL Hraw',b['Hrawc']-b['Hrawf'])
    ci('CUT-FULL Hv no pointer',b['Hcv']-b['Hfv'])
    ci('PRUNE-FULL H direct',b['Hp']-b['Hf'])
    ci('fixed C retained targets redistribution H (A)',b['HkeepC']-b['Hf'])
    ci('lower C given retained targets H (B)',b['Hp']-b['HkeepC'])
    ci('CUT-PRUNE H recompute (C)',b['Hc']-b['Hp'])
    ci('fraction H rises on CUT', (a['Hc']>a['Hf']).double().mean(1))
    ci('fraction C rises on CUT', (a['Cc']>a['Cf']).double().mean(1))
    print('Per slide b Cf Cc Hf Hc dH dC')
    for j,t in enumerate(CUTS):
        print(t,' '.join(f'{v[:,j].mean():.5f}' for v in [a['Cf'],a['Cc'],a['Hf'],a['Hc'],a['Hc']-a['Hf'],a['Cc']-a['Cf']]))
    print('Same ON prefixes first 96 seeds during refill: offset visible Hc-Hf Cc-Cf TVfc')
    for j,off in enumerate(PROBE):
        d={k:P[:,:,j,i].mean(1) for i,k in enumerate(SHOCK)}
        print(off,65+off,f"{(d['Hc']-d['Hf']).mean():+.5f} {(d['Cc']-d['Cf']).mean():+.5f} {d['TVfc'].mean():.5f}")
        if off==63:
            assert d['TVfc'].abs().max()<1e-8
    # Which induction opportunities were lost? First retained slot lacks its original predecessor.
    ctx=torch.stack([ids[:,t-128:t] for t in CUTS],1)
    old=(ctx[:,:,:62]==ctx[:,:,-1:]).any(-1)
    kept=(ctx[:,:,63:127]==ctx[:,:,-1:]).any(-1)
    boundary=(ctx[:,:,62]==ctx[:,:,127])
    print('Cue = exact earlier occurrence of final token, with a next token. Exclude boundary cue at 62:',int(boundary.sum()))
    print('cue group n Cf Cc Cc-Cf Hf Hc Hc-Hf Hp-Hf Hc-Hp TVfc')
    for label,mask in [('old-only',old&~kept),('both',old&kept),('kept-only',~old&kept),('neither',~old&~kept),('boundary',boundary)]:
        if label!='boundary':
            mask=mask&~boundary
        print(label,int(mask.sum()),' '.join(f'{float(z[mask].mean()):.5f}' for z in [a['Cf'],a['Cc'],a['Cc']-a['Cf'],a['Hf'],a['Hc'],a['Hc']-a['Hf'],a['Hp']-a['Hf'],a['Hc']-a['Hp'],a['TVfc']]))
    return h[0]>=.02 and h[1]>0 and cdrop[0]<0 and slotshare>=.50

def ratings(lines):
    rows=Path('ratings.txt').read_text().splitlines()
    marks=[]
    for row in rows:
        if not row.strip():
            continue
        start,*parts=row.split()
        code=''.join(parts)
        assert int(start)==len(marks)+1 and len(code)==27 and not set(code)-set('012X'),(start,len(code))
        marks.extend(code)
    assert len(marks)==len(lines)==len(readplan())
    return marks

def sense(m,text,roll):
    assert Path('sheet.txt').read_text()==s.sheet(text,roll)
    lines=Path('sheet.txt').read_text().splitlines()
    codes=ratings(lines)
    groups=collections.defaultdict(list)
    records=['sheet\tseed\tcondition\tmark\tready\trep4\ttext']
    changed=[]
    print('\nSENSE one LM reader; ratings locked before unmask; X=stuck, counts as 0; nonoverlapping seeds')
    for i,((u,arm),line,code) in enumerate(zip(readplan(),lines,codes)):
        assert int(line[:3])==i+1
        string=line[4:]
        assert len(string)==32
        rep=1-len({string[j:j+4] for j in range(29)})/29
        if arm=='roll':
            assert string[:16]==text[u][561:577].replace('\n','⏎')
            changed.append(string!=text[u][561:593].replace('\n','⏎'))
        groups[arm].append([int(code=='2'),int(code.replace('X','0')),int(code in ('X','0')),int(code=='X'),rep,i+1])
        records.append(f'{i+1}\t{FIRST+u}\t{arm}\t{code}\t{int(code=="2")}\t{rep:.5f}\t{string}')
    assert len({u for u,_ in readplan()})==len(lines)
    Path('key.tsv').write_text('\n'.join(records)+'\n')
    print('revealed key.tsv digest',sha('key.tsv'))
    print('arm n ready=2 almost=1 broken=0(incl X) X mean repeat4within32 ready-firsthalf ready-secondhalf')
    g={k:torch.tensor(groups[k],dtype=D) for k in s.MARKERS}
    for k in s.MARKERS:
        z=g[k]; n=len(z); ready=int(z[:,0].sum()); broken=int(z[:,2].sum())
        assert n==(2 if k=='disrupted' else 5)*(len(lines)//27)
        assert int((z[:,5]<=len(lines)//2).sum())==n//2 or (len(lines)//27)%2
        print(k,n,f'{ready}/{n}',n-ready-broken,broken,int(z[:,3].sum()),f'{z[:,1].mean():.5f} {z[:,4].mean():.5f}',int(z[:n//2,0].sum()),int(z[n//2:,0].sum()))
    print('roll twin text changed vs its unshown stock twin, 16 post-cut draws:',sum(changed),'of',len(changed))
    real=torch.cat([g[k] for k in s.MARKERS[:-1]])
    first=real[:,5]<=len(lines)//2
    ci('real rows second half minus first half score',real[~first,1],real[first,1])
    ci('real rows second half minus first half ready',real[~first,0],real[first,0])
    checks={}
    for k,l in [('first','disrupted'),('old','early'),('old','first'),('first','early'),('cross','roll'),('cross','old')]:
        for i in (0,1,2,3,4):
            what=['ready','score','broken','stuck','rep4'][i]
            checks[k,l,what]=ci(k+' minus '+l+' '+what,g[k][:,i],g[l][:,i])
    print('First shown example per condition (selection by sheet order, raw except ⏎=newline)')
    for k,z in g.items():
        n=int(z[0,5]);print(k,codes[n-1],lines[n-1])
    # A cue to the arm can remain even when labels are hidden.
    for k,l in [('old','early'),('old','first'),('cross','roll'),('first','disrupted')]:
        delta=g[k][:,4,None]-g[l][:,4]
        auc=float((delta>0).double().mean()+.5*(delta==0).double().mean())
        print('repeat-only arm AUC (higher in first named)',k,l,f'{auc:.5f}')
    sens=checks['first','disrupted','score']
    gate=sens[0]>=.40 and sens[1]>0
    a,b=checks['old','early','ready'],checks['cross','roll','ready']
    print('read sensitivity gate',gate,'old-early loss bar',a[0]<=-.10+1e-12 and a[2]<0,'cross-roll noninferiority bar',b[1]>-.20+1e-12)
    return gate and a[0]<=-.10+1e-12 and a[2]<0 and b[1]>-.20+1e-12

def main():
    global IGNORE
    print('D85 old age in the window | EIM-1 | 2026-12-25 | 20261225-burn-D85 | D10 D25 D24 D45 context')
    print('sha256 start',sha(s.WEIGHTS))
    assert sha(s.WEIGHTS)==s.EXPECTED
    assert torch.get_num_threads()==1
    m=s.prepare()
    IGNORE={m.id[ch] for ch in s.NON}
    files=json.loads(Path('cache.json').read_text())
    assert len(files)==N//B+1 and all(sha(path)==digest for path,digest in files.items())
    print('cache verified digest',sha('cache.json'))
    print('analyze.py',sha('analyze.py'))
    if not Path('ratings.txt').exists():
        print('STOP before unmask: rate sheet and lock hashes first.')
        return
    for line in Path('locked.sha256').read_text().splitlines():
        digest,name=line.split()
        assert sha(name)==digest
        print('locked',name,digest)
    pieces=[torch.load(s.manifestfile(i),weights_only=True) for i in range(0,N,B)]
    ids=torch.cat([p['ids'] for p in pieces],1)
    meas=torch.cat([p['meas'] for p in pieces],1)
    S=torch.cat([p['probe'][:,:,0] for p in pieces])
    P=torch.cat([p['probe'] for p in pieces if p['id']<96])
    roll={i:r for p in pieces for i,r in p['roll'].items()}
    text=[m.decode(row) for row in ids[0].tolist()]
    assert torch.isfinite(meas).all() and (meas[1,:,:,0]==0).all()
    print(f'ON and OFF: {N} seeds {FIRST}..{FIRST+N-1}, {L} draws each, {N*L} steps per arm, {len(CUTS)} slides/poem, {N*len(CUTS)} slide pairs, 1 prompt ~, temperature 0.85')
    print(f'Clock contingency {N!=576}; original plan 576 paired seeds, 540 readings; used {N} paired seeds, {len(readplan())} readings in {len(readplan())//27} sets of 27; controls {len(readplan())//27*2}')
    print('blocks 1=1..64 2=65..128 3=129..192 4=193..256 5=257..320 6=321..384 7=385..448 8=449..512 9=513..576 10=577..640; 65..128 visible after slide')
    print('17..48 early | 97..128 first | 609..640 old | 561..592 late cross or roll | 577 is the cut; 32 characters per excerpt')
    print('H sampler entropy (nats), C raw pointer sum, Hv sampler entropy without pointer on those prefixes, Hraw unmasked entropy, R=4-gram repeat lag 1..32, triple=3 copies of any motif 1..12, mark=~; posterior=raw copy credit for emitted character')
    print('95% percentile intervals;',REPS,'bootstraps by independent seed; paired for ON/OFF and comparisons on same seeds')
    print('bars P1 C>=0.04 H<=-0.03; P2 H>=0.02 share>=0.50; P3 H<=-0.08 R>=0.03 OFF less than half; P4 ready<=-0.10 crossing LB>-0.20 sensitivity>=0.40; also CI gates per PREREG')
    x=[metrics(ids[i],meas[i],m) for i in range(2)]
    on,ref,z=growth('ON',ids[0],x[0]); off,_,w=growth('OFF',ids[1],x[1])
    print('\nFixed-phase age: difference-in-differences (ON change minus OFF change)')
    for k in 'H R triple distinct2 mark'.split():
        ci('age DiD '+k,(z[k][:,9]-z[k][:,1])-(w[k][:,9]-w[k][:,1]))
    for k in ['H','R']:
        if abs(on[k][0])>1e-9:
            print(f'age OFF/ON {k} {off[k][0]/on[k][0]:+.5f}')
    print('block 10 minus 2 paired per-seed ON H vs R Pearson',f"{torch.corrcoef(torch.stack([z['H'][:,9]-z['H'][:,1],z['R'][:,9]-z['R'][:,1]]))[0,1]:+.5f}")
    print('Age gross distribution, 64-step blocks; ON H and R at fixed C quantile-free bins')
    print('block C_bin n H R triple')
    for j in (1,9):
        for lo,hi in [(0.,.3),(.3,.4),(.4,.5),(.5,.6),(.6,.7),(.7,1.01)]:
            mask=(z['C'][:,j]>=lo)&(z['C'][:,j]<hi)
            if mask.any():
                print(j+1,f'{lo:.1f}..{hi:.2f}',int(mask.sum()),' '.join(f'{float(z[k][mask,j].mean()):.5f}' for k in ['H','R','triple']))
    p1=ref['C'][0]>=.04 and ref['C'][1]>0 and ref['H'][0]<=-.03 and ref['H'][2]<0
    p2=shock(ids[0],S,P)
    p3=on['H'][0]<=-.08 and on['H'][2]<0 and on['R'][0]>=.03 and on['R'][1]>0 and off['H'][0]>on['H'][0]/2 and off['R'][0]<on['R'][0]/2
    p4=sense(m,text,roll)
    results=[p1,p2,p3,p4]
    count=sum(results)
    verdict='SUPPORTED' if count==4 else 'PARTIALLY SUPPORTED' if count else 'REFUTED'
    print('\nRegistered P1 REFILL, P2 CUT, P3 AGE, P4 READ:',results)
    print('D85',verdict,f'{count}/4')
    from checks import confirm
    confirm(m,N)
    poem=m.generate('~',80,.85,20261225)
    Path('poem.txt').write_text(poem+'\n')
    print('ritual seed 20261225 stock ~ 80 sha256',sha('poem.txt'))
    assert sha(s.WEIGHTS)==s.EXPECTED
    print('GATES PASS ending sha256',sha(s.WEIGHTS))

if __name__=='__main__':
    torch.set_num_threads(1)
    if Path('ratings.txt').exists():
        from contextlib import redirect_stdout
        with open('output.txt','w',buffering=1) as out, redirect_stdout(out):
            main()
        print('D85 output.txt complete',sha('output.txt'))
    else:
        main()
