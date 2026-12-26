"""D101-v. Counter mass/descriptor, matched assignments and interactions."""
import sys
sys.dont_write_bytecode=True
import torch,math
from itertools import permutations,combinations,product
from statistics import fmean
from engine import NUM,COUNTERS as C,NOUNS as N,LEADS as L,DIG4 as NUMS,OTHER as CTRL,DETS as DET


def slot(m):
    print('\nD: pooled glyph mass at fixed leads',*L,'counters',C,'nouns',N)
    levels=[*NUMS,'二',*CTRL,*DET,'第','']
    prompts=[l+x for x in levels for l in L]
    assert not set(''.join(prompts))&set(N+C)
    m.anchor('D',prompts)
    lp,_=m.sample(prompts)
    def group(xs):
        return torch.stack([lp[l+x].exp() for l in L for x in xs]).mean(0)
    ci,ni=m.ids(C),m.ids(N)
    def tot(xs):return group(xs)[ci].sum().item()
    def odds(xs):return (group(xs)[m.id['二']]/group(xs)[m.id['兩']]).item()
    def check(a,c,minus):
        return a[ci].sum().item()/c[ci].sum().item()>=2 and int((a[ci]>c[ci]).sum())>=7 and minus[ci].sum().item()/c[ci].sum().item()>=1.5
    for x in [NUMS,NUMS[1:],CTRL,DET,*levels]:
        r=group(x or [''])
        print(x or 'unmarked',f'counters={r[ci].sum():.8f} nouns={r[ni].sum():.8f}')
    pr,co=group(NUMS),group(CTRL);a,b=tot(NUMS),tot(CTRL)
    lifts=pr/co
    print(f'{NUMS}={a:.4%} {CTRL}={b:.4%} ratio={a/b:.4f}x individual={int((pr[ci]>co[ci]).sum())}/9 without 一={tot(NUMS[1:])/b:.4f}x noun ratio={pr[ni].sum()/co[ni].sum():.4f}x')
    print('per-glyph changes',*[f'{c}:{lifts[m.id[c]]:.4f}x' for c in C+N])
    print('odds 二:兩',f'unmarked={odds([""]):.5f} after 第={odds("第"):.5f} lift={odds("第")/odds([""]):.5f}x 兩 vs 二 counter ratio={tot("兩")/tot("二"):.5f}x')
    ok=check(pr,co,group(NUMS[1:]));print('D gate',ok)
    # Verifier-only control baseline sensitivity: same number of leads and four fake test symbols, all ordered slots for the first dropped symbol.
    null=[];rat=[]
    for quartet in combinations(CTRL,4):
        rest=[x for x in CTRL if x not in quartet];p=group(quartet);q=group(rest)
        rat.append(tot(quartet)/tot(rest))
        for dropped in quartet:null.append(check(p,q,group([c for c in quartet if c!=dropped])))
    print('Verifier-only control splits 4:4, all drop-one options: passes',sum(null),'/',len(null),'max ratio',max(rat),'DETS vs CTRL gate',check(group(DET),co,group(DET[1:])))
    print('Verifier-only leave-one-out control effects',*[f'-{c}:counter={a/tot(CTRL.replace(c,"")):.4f}x nouns={pr[ni].sum()/group(CTRL.replace(c,""))[ni].sum():.4f}x' for c in CTRL])
    print('Verifier-only lead-specific ratios',*[f'{l}:{fmean(lp[l+x][ci].exp().sum().item() for x in NUMS)/fmean(lp[l+x][ci].exp().sum().item() for x in CTRL):.3f}' for l in L])
    # Read membership as sets, choose before evaluating intervention; rebuild entire projected input table for each perturbation.
    d=m.w['descriptors'];rows=range(96)
    members=[{m.v[j] for j in (d[i]>.3).nonzero().flatten().tolist()} for i in rows]
    f1=[2*len(set(NUM)&s)/(len(s)+len(NUM)) for s in members]
    best=f1.index(max(f1));active=[i for i in rows if members[i]&set(NUMS)]
    print(f'Best F1 row {best}: {f1[best]:.6f}', ''.join(c for c in m.v if c in members[best]), f'active among numeral prompts={len(active)}/96',active)
    targets=[l+x for l in L for x in NUMS]
    m.anchor('D tag base',targets)
    out=m.model.unembed.clone();masses=[]
    for i in rows:
        edited=d.clone();edited[i,m.ids(NUMS)]=d[i][d[i]<=.3].mean()
        v=m.rebuild(edited)
        if i not in active and torch.equal(v,m.emb):
            masses.append(a);continue
        log,_=m.sample(targets,emb=v)
        masses.append(fmean(log[t][ci].exp().sum().item() for t in targets))
    print('Changed inputs only, measure masses',*[f'{j}:{v:.9f}' for j,v in enumerate(masses) if abs(v-a)>1e-12])
    print(f'row {best} before={a:.7f} after={masses[best]:.7f} fraction lost={(a-masses[best])/(a-b):.6f} rank={1+sum(x<masses[best]-1e-12 for x in masses)}/96')
    assert torch.equal(out,m.model.unembed)
    return ok


def association(m):
    print('\nE/F: switches and exact tails')
    keys=[c+n for c,n in zip(C,N)];z=len(keys)
    levels=[*NUMS,'二',*CTRL,*DET,'']
    texts=[l+x+c for x in levels for l in L for c in C]
    assert not set(''.join(texts))&set(N)
    m.anchor('EF',texts)
    lps,_=m.sample(texts)
    def values(xs,leads=L,raw=False):
        vec=[]
        for c in C:
            obs=torch.stack([lps[l+x+c] for l in leads for x in xs])
            vec.append(obs.exp().mean(0) if raw else obs[:,m.ids(N)].mean(0))
        return torch.stack(vec)
    def gap(arr):
        n=len(arr)
        return fmean(arr[i][i]-fmean(arr[i][j] for j in range(n) if j!=i) for i in range(n))
    def stats(name,matrix,bar=.5,exact=True):
        a=matrix.tolist(); g=gap(a);trim=gap([row[1:-1] for row in a[1:-1]])
        diffs={(keys[i],keys[j]):(a[i][i]-a[i][j])+(a[j][j]-a[j][i]) for i,j in combinations(range(z),2)}
        scores=list(diffs.values());assert abs(g-fmean(scores)/2)<1e-12
        wins=sum((x>1e-11)+.5*(abs(x)<=1e-11) for x in scores)
        msg=f'{name} gap={g:+.6f} nats switches={wins:g}/{len(scores)} trimmed={trim:+.6f}'
        if exact:
            mat=[[v-row[i] for v in row] for i,row in enumerate(a)]
            # Exhaustive, relative to the chosen key, using scalar entries and compensated summation.
            n=sum(math.fsum(row[j] for row,j in zip(mat,perm))>=-1e-11 for perm in permutations(range(z)))
            total=math.factorial(z);p=n/total
            passed=g>=bar and p<=.05 and wins>=len(scores)*2/3 and trim>0
            msg+=f' tail={n}/{total} p={p:.8f} gate={passed}'
        else:passed=None
        print(msg)
        if wins>=35:print('nonwinning swaps',*[f'{x}+{y}:{v:+.6f}' for (x,y),v in diffs.items() if v<=0])
        return passed
    # Scorer controls: arbitrary nonuniform row and column effects; exact keys with injected bonus.
    rowcol=torch.tensor([[i*i-7*j for j in range(z)] for i in range(z)],dtype=torch.float64)
    eye=torch.eye(z,dtype=torch.float64)
    assert not stats('row+column only',rowcol) and stats('planted',rowcol+eye)
    a=values(NUMS); b=values([''])
    e=stats('E',a); f=stats('F',a-b,.25)
    stats('no numeral',b);stats('~ plus measure only',values([''],['~']))
    for x in [DET,CTRL,NUMS[1:],*NUMS,'二']:stats(x,values(x),exact=False)
    print('Verifier-only sensitivity: keyed interaction on observed F matrix')
    for signal in [.25,.5]:stats(f'F planted+{signal}',a-b+signal*eye,.25)
    raw=values(NUMS,raw=True)
    h=k=0
    for j,key in enumerate(keys):
        p=raw[j];candidate=N[int(p[m.ids(N)].argmax())];winner=m.name(p)
        h+=winner==key[1];k+=candidate==key[1]
        print(key,'top',repr(winner),'keyed-rank',int((p>p[m.id[key[1]]]).sum())+1,'top noun',candidate,'raw',*[f'{x:.7f}' for x in p[m.ids(N)]])
    print('open',str(h)+'/9','within nouns',str(k)+'/9')
    return e,f
