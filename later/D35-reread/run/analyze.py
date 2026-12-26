"""D35-reread. Run only AFTER blind.py lock. See HOWTO.txt. Never re-scores a judgement.
Rebuild key and blind order, join calls with original slots, compute reader comparisons.
"""
import sys
sys.dont_write_bytecode=True
import math, re, json, io, contextlib
from collections import Counter,defaultdict
from pathlib import Path as P
import blind as B
import torch
torch.set_num_threads(1)
RUN=P.cwd().name
SRC=B.SRC
L=B.LETTERS
N=10000
TN={v:k for k,v in B.THEMES.items()}
TN['-']='any'
prereg='edf5ea7dde7587fd85fde995eb9615e1b1d3af530468c9edb5ba4aeac6a6fc82'
commit='6e1a2caca12f7ebb08b791a299a83253bd95d0b8bf5d2b25d8b30fc8041c6ace'
lock='97ef6ea2cd3bf8ba761a2641fc61961a8206426f42fdb90db402b3fbf2bfb17c'
sha,get=B.sha,B.get

def unblind():
    assert sha('all.lock')==lock
    for p in ['all.lock','ratings.lock','commit.json']:
        state=json.loads(get(p));B.verify(state);print(p,state['time'],sha(p))
    assert sha('PREREG.md')==prereg
    calls,_=B.check();g=B.guesses()
    assert sha('key.json')==state['key_sha']==commit
    assert sha(B.W)==state['weights']==B.WSHA
    print('PREREG.md sha256',prereg,'\nkey.json sha256',commit)
    print('weights pre-blind',state['weights'])
    key=json.loads(get('key.json')); data,s,gs=B.draw(key['seed'])
    assert B.pack(data)==get('key.json') and s==get('blind.txt') and gs==get('guess.txt')
    print('Replay exact: preregistered files, source join, hidden key, blind and guess orders, all locked calls. Random seed',key['seed'])
    orig=get(SRC/'output.txt');assert orig.rstrip().endswith('DONE')
    assert f'weights sha256 before: {B.WSHA}' in orig and f'weights sha256 after: {B.WSHA}' in orig
    assert 'pointer on : 8 of 8 poems OK' in orig and 'pointer off: 24 of 24 poems OK' in orig
    for p,h in key['hashes'].items():
        print('D35 source sha256',p,h)
        if p!='output.txt':assert h in orig
    print('Original D35 generation gates on file incl stock-forward checks. No generation rerun for this read.')
    records=key['recs']; rows=[]; repeats=[];slots=defaultdict(dict)
    for i,((rid,extra),call) in enumerate(zip(key['rows'],calls,strict=True),1):
        r=records[rid]
        if extra:
            assert r['blind']<=400 and i>len(calls)-400
            repeats.append((r['new'],call));continue
        assert 'new' not in r
        r.update(blind=i,new=call,rid=rid);rows.append(r)
        for a,t,j,c in r['picks']:slots[a,t][j]=r
    for a,t,j in key['empties']:slots[a,t][j]=None
    assert len(repeats)==60 and len(rows)==len(records)==1107
    print('Coverage:',len(calls),'sealed =',len(rows),'original rows +',len(repeats),'hidden rechecks;',len({r['text'] for r in rows}),'unique exact texts.')
    n=sum(len(v) for v in slots.values());ne=len(key['empties'])
    print(f'Original arms {len(B.ARMS)}: filled={n-ne}/{n}, empty={ne}, total excess filled positions over sheet rows={n-ne-len(rows)}. Empties:',Counter((a,t) for a,t,i in key['empties']))
    lines=['blind_id\tsheet\torig_id\tscroll\told_grade\told_tags\tnew_grade\tnew_tags\tslots_arm:theme:rank']
    for r in rows:
        lines.append('\t'.join(map(str,[r['blind'],r['sheet'],r['id'],r['text'],*r['old'],*r['new'],';'.join(f'{a}:{t}:{j}' for a,t,j,_ in r['picks'])])))
    P('paired.tsv').write_text('\n'.join(lines)+'\n')
    print('paired.tsv',sha('paired.tsv'))
    print('Guess codes f=off o=on. After judgement lock, before unblind.')
    guesses=Counter((truth,ans) for (_,truth),ans in zip(key['guesses'],g,strict=True))
    assert len({x for x,_ in key['guesses']})==100
    hit=guesses['f','f']+guesses['o','o'];k=g.count('f');x=guesses['f','f']
    pr=sum(math.comb(50,z)*math.comb(50,k-z) for z in range(max(k-50,0),min(k,50)+1) if abs(2*z-k)>=abs(2*x-k))/math.comb(100,k)
    print(f'Guess correct={hit}/100 off={x}/50 on={hit-x}/50 predicted-off={k} exact p={pr:.6f} detectability flag={pr<.05}')
    return rows,repeats,slots

def ratio(n,d):return f'{n}/{d} ({n/d:.3f})'
def ka(a,b):
    n=len(a);assert len(b)==n
    q=sum(x==y for x,y in zip(a,b));e=sum(v*Counter(b)[k] for k,v in Counter(a).items())
    return q,(n*q-e)/(n*n-e)
def agree(label,data):
    a,b=zip(*data);n=len(a);y=[v[0] for v in a];z=[v[0] for v in b]
    ready=ka([v==2 for v in y],[v==2 for v in z]);exact=ka(y,z)
    t=sum(set(i[1])==set(j[1]) for i,j in data)
    tab=Counter(zip(y,z));print(f'{label}: first_ready={y.count(2)}/{n} second_ready={z.count(2)}/{n}; binary agreement={ratio(ready[0],n)} kappa={ready[1]:.4f}; grade agreement={ratio(exact[0],n)} kappa3={exact[1]:.4f}; theme-set exact={ratio(t,n)}')
    print('  grades rows first 0/1/2, cols second 0/1/2',' | '.join(' '.join(str(tab[i,j]) for j in range(3)) for i in range(3)))
    both=tab[2,2];u=y.count(2)-both;v=z.count(2)-both
    print('  both ready',both,'first only',u,'second only',v,'neither',n-both-u-v,'total flips',u+v,'Jaccard',ratio(both,both+u+v))
    return ready[1]

def interval(y):
    z=y.sort().values; assert len(z)==N and torch.isfinite(z).all()
    return float(z[249]),float(z[9749])
def fci(ci):return f'{ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}]'
def t64(v):return torch.tensor(v,dtype=torch.float64)
def resamp(rows,kap):
    # Stats per exact-text cluster: n, ready(old), ready(new), both ready
    groups=defaultdict(lambda:[0,0,0,0]);gen=torch.Generator().manual_seed(35)
    for r in rows:
        a,b=[int(r[k][0]==2) for k in ('old','new')];g=groups[r['text']]
        for i,d in enumerate([1,a,b,a*b]):g[i]+=d
    M=t64(list(groups.values()));ks=[]
    for _ in range(N//200):
        n,u,v,w=M[torch.randint(len(M),(200,len(M)),generator=gen)].sum(1).T
        ks.append(2*(n*w-u*v)/(n*(u+v)-2*u*v))
    lo,hi=interval(torch.cat(ks)); print(f'Pooled kappa {kap:.4f} 95% text bootstrap [{lo:.4f}, {hi:.4f}]')
    # Conditional permutation, old ready flags shuffled within original sheets.
    gen.manual_seed(35);n=len(rows);u=v=0;both=torch.zeros(N,dtype=torch.float64)
    for s in (1,2):
        sub=[r for r in rows if r['sheet']==s];a,b=[t64([r[k][0]==2 for r in sub]) for k in ('old','new')]
        u+=int(a.sum());v+=int(b.sum())
        for i in range(0,N,200):
            p=torch.rand(200,len(a),generator=gen,dtype=torch.float64).argsort(1)
            both[i:i+200]+=(a[p]*b).sum(1)
    null=2*(n*both-u*v)/(n*(u+v)-2*u*v);nh=int((null>=kap-1e-12).sum());il,ih=interval(null)
    print(f'Null within-sheet label permutations mean kappa={null.mean():.4f} [{il:.4f}, {ih:.4f}] >=observed {nh}/{N} plus-one p={(nh+1)/(N+1):.6f}')

def comparisons(rows,repeat):
    print('\nAGREEMENT: first=original Opus 5.6, second=blind Astra, except explicit repeats. Grade 2=ready.')
    f=lambda rr:[(r['old'],r['new']) for r in rr]
    k=agree('POOLED',f(rows));resamp(rows,k)
    for s in (1,2):agree('sheet '+str(s),f([r for r in rows if r['sheet']==s]))
    distinct={};cross=[]
    for r in rows:
        x=r['text']
        if x in distinct:cross.append((distinct[x],r))
        else:distinct[x]=r
    agree('First blind occurrence only',f(distinct.values()))
    agree('Hidden rechecks Astra first -> later',repeat)
    print('Cross-sheet shared exact texts, paired blind IDs and old/new marks',[(a['text'],[(r['blind'],r['old'],r['new']) for r in (a,b)]) for a,b in cross])
    print('Order diagnostic excluding hidden checks (exploratory)')
    for i in range(4):
        z=rows[i*len(rows)//4:(i+1)*len(rows)//4];print('  block',i+1,len(z),'old/new ready',*(sum(r[k][0]==2 for r in z) for k in ['old','new']))
    print('Earliest new ID in each direction of readiness disagreement:')
    for u in [True,False]:
        rr=[r for r in rows if (r['old'][0]==2)==u and (r['new'][0]==2)!=u]
        for r in rr[:3]:print('  blind',r['blind'],r['text'],'old',r['old'],'new',r['new'])
    return k

def ready(r,k):return bool(r and r[k][0]==2)
def fit(r,k,t):return bool(t!='-' and r and t in r[k][1])   # BOOK has no target; '-' on a call means no themes.
def good(r,k,t):return ready(r,k) and fit(r,k,t)

def diagnostics(rows,slots):
    print('\nEXPLORATORY, after seeing counts: order balance and target-vs-ready conventions. No changes to scores or endpoints.')
    cuts=[i*len(rows)//4 for i in range(5)]
    quart={r['blind']:i for i in range(4) for r in rows[cuts[i]:cuts[i+1]]}
    print('Order = quartile among original rows in blind order, ignoring rechecks. Gap in ready count Opus minus Astra, by quarter:')
    print([sum(ready(r,'old')-ready(r,'new') for r in rows[i:j]) for i,j in zip(cuts,cuts[1:])])
    rates={};fixed={};newcounts={}
    for a in ['OFF6','ON6','R1','R2','R3']:
        table=[(r,t) for t in B.ARMS[a] for r in slots[a,t].values()]
        count=[0]*4;hit=[0]*4
        for r,t in table:
            if r:
                q=quart[r['blind']];count[q]+=1;hit[q]+=int(good(r,'new',t))
        rates[a]=sum(h/n for h,n in zip(hit,count))/4*sum(count)/len(table)
        by=[[int(ready(r,'new') and fit(r,'old',t)) for j,r in sorted(slots[a,t].items())] for t in B.ARMS[a]]
        fixed[a]=by
        newcounts[a]=[sum(good(r,'new',t) for r in slots[a,t].values()) for t in B.ARMS[a]]
        weak=[TN[t] for t,n in zip(B.ARMS[a],newcounts[a]) if n<10]
        print(f'{a} order hits={hit} filled={count}; equal-weight quarters x original fill fraction={rates[a]:.4f}. Weak themes {len(weak)}/{len(B.ARMS[a])}:',', '.join(weak))
    for a,b in [('OFF6','ON6'),('R2','R1'),('R3','R1'),('R3','R2')]:
        print(f'{a}-{b} order-standardized (not theme-standardized) {rates[a]-rates[b]:+.4f}; separate sensitivity, Astra ready x Opus tags (unadjusted):',frac(fixed[a]),'vs',frac(fixed[b]),fci(boot(fixed[a],fixed[b])))
    print('Theme convention in original PREREG addendum:')
    source=get(SRC/'PREREG.md');snippet=' '.join(source.split()).split('漢家 is not. ')[1].split(' 遠 counts')[0]
    assert 'thing or a name counts for jade' in snippet;print(snippet)

def build(slots):
    v={};print('\nSLOT TABLE. Good = ready AND assigned theme present, missing slot=0. BOOK no target, ready only. 20 slots per theme; weak <10/20.')
    print('Sheet 1: OFF6 vs ON6 (D23), OFF5 vs ON5, 9600 poems per side, HALF6 4800 off, BOOK D11. Sheet 2: R1 on 9600; R2 off 9600; R3 off 38400 (includes R2 pool).')
    exp={'OFF6':(120,81,110,76),'ON6':(120,72,113,70),'ON5':(95,49,84,46),'OFF5':(100,48,87,43),'HALF6':(120,70,112,66),'BOOK':(60,42,0,0),'R1':(215,111,194,99),'R2':(220,136,205,123),'R3':(220,159,202,144)}
    for a,ts in B.ARMS.items():
        pairs=[(t,slots[a,t][j]) for t in ts for j in sorted(slots[a,t])];n=len(pairs);m=sum(r is not None for t,r in pairs)
        print(a,'filled',f'{m}/{n}',end='; ')
        for k in ['old','new']:
            rr=sum(ready(r,k) for t,r in pairs);ft=sum(fit(r,k,t) for t,r in pairs);g=sum(good(r,k,t) for t,r in pairs)
            if k=='old':assert (m,rr,ft,g)==exp[a]
            print(f'{k} ready={rr}/{m} fit={ft}/{m} good={g}/{n}' if a!='BOOK' else f'{k} ready={rr}/{m}',end='; ')
            for typ in ['ready','good','both']:
                def call(t,r):
                    if typ=='ready':return int(ready(r,k)) if r else None
                    if typ=='both':return int(good(r,'new',t) and good(r,'old',t))
                    return int(good(r,k,t))
                if a=='BOOK' and typ!='ready':continue
                v[a,k,typ]=[[call(t,r) for t1,r in pairs if t1==t] for t in ts]
        if a=='BOOK':print('both ready',sum(ready(r,'old') and ready(r,'new') for t,r in pairs));continue
        counts=Counter((good(r,'old',t),good(r,'new',t)) for t,r in pairs)
        print(f'both good={counts[1,1]}/{n} old-only={counts[1,0]} new-only={counts[0,1]}')
        for k,lbl in [('old','old-only'),('new','new-only')]:
            other='new' if k=='old' else 'old';miss=Counter((not ready(r,other),not fit(r,other,t)) for t,r in pairs if good(r,k,t) and not good(r,other,t))
            print(' ',lbl,'failure on other read: ready only',miss[1,0],'theme only',miss[0,1],'both',miss[1,1])
    print('Original D35 all arm count anchors PASS.')
    print('Per theme: D35/Astra/both (* if Astra below 10); ordered',*B.ARMS.keys())
    for t in L:
        print(f'{TN[t]:15}',end='')
        for a,ts in B.ARMS.items():
            st='-'
            if t in ts:
                old,new,both=[sum(v[a,k,typ][ts.index(t)]) for k,typ in [('old','good'),('new','good'),('new','both')]]
                st=f'{old}/{new}/{both}'+('*' if new<10 else '')
            print(f'{st:>11}',end='')
        print()
    for k in ['old','new']:
        for typ in ['good','ready','both']:
            for side,r in [('OFF','R2'),('ON','R1')]:
                v[side+'11',k,typ]=v[side+'6',k,typ]+v[side+'5',k,typ]
                v[side+'pool',k,typ]=v[side+'11',k,typ]+v[r,k,typ]
    return v

def boot(x,y):
    gen=torch.Generator().manual_seed(0);m=[];avg=[]
    for vals in [x,y]:
        s=torch.zeros(N,dtype=torch.float64);n=s.clone()
        for v in vals:
            j=torch.randint(len(v),(N,len(v)),generator=gen)
            s+=t64([a or 0 for a in v])[j].sum(1);n+=t64([a is not None for a in v])[j].sum(1)
        flat=[a for v in vals for a in v if a is not None];avg.append(sum(flat)/len(flat));m.append(s/n)
    return (avg[0]-avg[1],*interval(m[0]-m[1]))
def frac(mat):
    z=[x for t in mat for x in t if x is not None];return f'{sum(z)}/{len(z)}'
def contrasts(v,slots):
    print('\nCONTRASTS: mean A-B, percentile 95% slot sensitivity; 10,000 within-theme draws per arm seed 0; order stats 250,9750. Not independent seeds/readers.')
    tests=[('OFF6','ON6','good'),('OFF6','BOOK','ready'),('OFF5','ON5','good'),('OFF11','ON11','good'),('HALF6','ON6','good'),('R2','R1','good'),('R3','R1','good'),('R3','R2','good'),('OFFpool','ONpool','good'),('R3','R2','ready'),('R3','R1','ready'),('R2','R1','ready')]
    out={}
    for a,b,typ in tests:
        print(a+'-'+b,typ,end=': ')
        for k in ['old','new']:
            x,y=v[a,k,typ],v[b,k,typ];ci=boot(x,y);out[a,b,typ,k]=ci
            print(k,frac(x),'vs',frac(y),fci(ci),end='; ')
        print()
    print('Shared-theme sensitivity for R3 - R2 (sample whole paired themes)')
    for k in ['old','new']:
        d=[sum(x)-sum(y) for x,y in zip(v['R3',k,'good'],v['R2',k,'good'])]
        j=torch.randint(len(d),(N,len(d)),generator=torch.Generator().manual_seed(0)); z=t64(d)[j].sum(1)/(20*len(d))
        lo=[(sum(d)-u)/(20*(len(d)-1)) for u in d]
        print(k,'delta counts',list(zip(L,d)),'positive',sum(i>0 for i in d),'zero',d.count(0),'negative',sum(i<0 for i in d))
        print(' ',k,'theme CI',fci((sum(d)/220,*interval(z))),f'leave-one-theme-out min={min(lo):+.3f} max={max(lo):+.3f}')
    print('Supplement: shared-reader good counts by arm and same-theme/text reuse R3 vs R2 (not independent).')
    for a,b in [('R3','R2'),('R3','R1'),('R2','R1'),('OFF6','ON6')]:
        x,y=v[a,'new','both'],v[b,'new','both'];print('both-readers',a,frac(x),b,frac(y),fci(boot(x,y)))
    q={a:{(t,r['text']):r for t in L for r in slots[a,t].values()} for a in ['R2','R3']}
    shared=q['R3'].keys() & q['R2'].keys()
    print('R3 / R2 shared exact text',len({x for t,x in q['R2']} & {x for t,x in q['R3']}),'same theme & text',len(shared))
    for a,ss in [('shared',shared),('R2 exits',q['R2'].keys()-shared),('R3 enters',q['R3'].keys()-shared)]:
        allq=q['R2']|q['R3']; print(a,'old/new good',*[ratio(sum(good(allq[t,x],k,t) for t,x in ss),len(ss)) for k in ('old','new')])
    return out['OFF6','ON6','good','new'][1]>-.15,all(out['R3',b,'good','new'][1]>0 for b in ['R1','R2'])

def audit(rows,slots):
    # Reconstruct source file in D35's preference order and check character-for-character.
    index=defaultdict(list);picked=defaultdict(list);seen=set();s2={r['text']:r for r in rows if r['sheet']==2}
    for r in rows:index[r['text']].append(r)
    for a in ['R3','R2','OFF6','OFF5']:
        for t in B.ARMS[a]:
            for j,r in sorted(slots[a,t].items()):
                if not r:continue
                x=r['text'];ls=re.split('[。，？！]',x);assert len(ls)==3 and ls[-1]==''
                if good(r,'old',t) and (x not in s2 or ready(s2[x],'old')) and not seen.intersection(ls[:2]):
                    seen.update(ls[:2]);picked[t].append((x,r))
    src=B.SRC/'good-scrolls.txt';lines=get(src).splitlines();original=[]
    for t in L:original+=['',f'# {TN[t]} ({len(picked[t])})']+[x for x,r in picked[t]]
    assert lines[1:]==original and sum(map(len,picked.values()))==273
    print('\nDELIVERY AUDIT: D35 good-scrolls.txt sha256',sha(src),'all 273/273 rebuilt in order; original pointer-off only. Require every main-sheet Astra read of exact text ready and tagged for retained theme.')
    reasons=Counter();keep=['# D35 delivered subset | Opus + Astra LM agreement only | non-commercial; needs human review'];audit=['theme\tscroll\tnew_ids\tnew_calls\tstatus']
    for t in L:
        kept=[];why=Counter()
        for x,r in picked[t]:
            ok=all(ready(w,'new') for w in index[x]);fitall=all(fit(w,'new',t) for w in index[x])
            reason={(True,True):'keep',(False,True):'sense',(True,False):'theme',(False,False):'both'}[ok,fitall];why[reason]+=1
            if reason=='keep':kept.append(x)
            audit.append('\t'.join([TN[t],x,','.join(str(w['blind']) for w in index[x]),','.join(str(w['new'][0])+w['new'][1] for w in index[x]),reason]))
        keep+=['',f'# {TN[t]} ({len(kept)})',*kept];reasons.update(why)
        print(TN[t],f'keep={len(kept)}/{len(picked[t])}',dict(why))
    print('Total keeps',ratio(reasons['keep'],273),f"{reasons['keep']/273:.1%}",'removed',273-reasons['keep'],'by reason',dict(reasons))
    print('Examples (first blind IDs for each delivered-file status; all target-fit losses)')
    for status in ['keep','sense','theme','both']:
        examples=[x.split('\t') for x in audit[1:] if x.endswith('\t'+status)]
        for name,x,bid,call,why in sorted(examples,key=lambda z:int(z[2].split(',')[0]))[:2 if status in ('keep','sense') else None]:print(why,bid,name,x,call)
    P('delivery.tsv').write_text('\n'.join(audit)+'\n');P('consensus-scrolls.txt').write_text('\n'.join(keep)+'\n')
    print('delivery.tsv',sha('delivery.tsv'),'consensus-scrolls.txt',sha('consensus-scrolls.txt'))

def main():
    print('D35-reread |',RUN,'| D35 original',SRC.name,'| EIM-1 | runner-astra')
    rows,repeats,slots=unblind();k=comparisons(rows,repeats);v=build(slots);p2,p3=contrasts(v,slots);audit(rows,slots);diagnostics(rows,slots)
    criteria=[k>=.50,p2,p3];score=sum(criteria);verdict=['NOT REPLICATED','PARTIAL','PARTIAL','REPLICATED'][score]
    print('\nRegistered: 1 kappa >=0.50; 2 OFF6-ON6 lower > -0.15; 3 R3-R1 and R3-R2 lower >0. D35 P3 BOOK is descriptive, D35 P1 yield not retested.')
    print('VERDICT',verdict,f'{score}/3',criteria)
    print('Ritual only 20261225 filename poem.txt sha256',sha('poem.txt'))
    assert sha(B.W)==B.WSHA and sha('PREREG.md')==prereg
    print('weights after',sha(B.W),'unchanged; PREREG unchanged; all gates passed.')
if __name__=='__main__':
    buf=io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):main()
    except Exception:
        print(buf.getvalue());raise
    P('output.txt').write_text(buf.getvalue());print(buf.getvalue(),end='')
