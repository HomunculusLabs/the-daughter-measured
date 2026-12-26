"""Reconstruct D80 estimates and uncertainty from the independent effects.pt.
Same generator, different ordering of sites, reductions via bincount;
Shapley by explicit orders. Compare to the matched output lines, not a
pooled bag of numbers. No execution of worker code.
"""
import sys,itertools,time,math,re
sys.dont_write_bytecode=True
from anchor import sha,wt,root,expected,Path
import torch
torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
sys.stdout=open('output.txt','a',buffering=1)
print('Independent paired bootstrap + permutations',sha(__file__),'data',sha('effects.pt'))
res=torch.load('effects.pt',weights_only=True,map_location='cpu')
poem=res.pop('poem'); t=res.pop('pos'); win=res.pop('winter'); prev=res.pop('prev'); pi=res.pop('prev_id')
report=['']+(root/'output.txt').read_text().splitlines()
problems=[]; checks=[]
def match(i,s):
    checks.append((i,s))
    if s not in report[i]: problems.append((i,s,report[i]))
    return s

def fmt(x,unit='pp'):
    sign='' if unit=='%' else '+'; places=3 if unit=='' else 2
    seq=x*(1 if unit=='' else 100); lo,hi=torch.quantile(seq[1:],torch.tensor([.025,.975]))
    return f'{seq[0]:{sign}.{places}f}{unit} [{lo:{sign}.{places}f}, {hi:{sign}.{places}f}]'
def at(i,label,x,unit='pp'):
    s=fmt(x,unit); print(i,label,match(i,s)); return s
def lb(x): return float(torch.quantile(x[1:],.025))
def ub(x): return float(torch.quantile(x[1:],.975))
page,pid=poem.unique(sorted=True,return_inverse=True); n=len(page); repeats=2000; seed=20261225
print('union',n,'pages',len(poem),'sites; 95% percentile, cluster draws',repeats,'seed',seed)
assert n==6274
# The denominator for each cue must be resampled along with all its numerators.
keys=list(res); ones=torch.ones_like(t,dtype=torch.double)
columns=[]
for mask in [win,~win]:
    count=torch.bincount(pid[mask],minlength=n)
    print('winter' if mask is win else '歲','sites',int(count.sum()),'poems',int((count>0).sum()),'max repeats',int(count.max()),'Kish effective poems (multiplicity only)',f'{float(count.sum().square()/count.square().sum()):.1f}')
    for y in [ones]+list(res.values()): columns.append(torch.bincount(pid[mask],weights=y[mask],minlength=n))
perpage=torch.stack(columns,1)
g=torch.Generator().manual_seed(seed); sums=[perpage.sum(0,keepdim=True)]
for k in range(0,repeats,50):
    sample=torch.randint(n,(50,n),generator=g)+n*torch.arange(50)[:,None]
    mult=torch.bincount(sample.flatten(),minlength=n*50).reshape(50,n).double()
    sums.append(mult@perpage)
r=torch.cat(sums).reshape(repeats+1,2,len(keys)+1)
assert (r[:,:,0]>0).all()
M={k:r[:,:,j+1]/r[:,:,0] for j,k in enumerate(keys)}
def gap(x): return x[:,0]-x[:,1]
base=M['N11111']; bare=M['N00000']; G=gap(base); swing=G-gap(bare)
for idx in [0,1]:
    at(50+idx*2,'raw',base[:,idx],'%'); at(50+idx*2,'lookup',bare[:,idx],'%')
    at(51+idx*2,'share from copy',M['copied'][:,idx]/base[:,idx],'%')
at(54,'raw gap',G); at(54,'lookup gap',gap(bare)); at(54,'swing',swing)
loss={}
for label,key,i in [('table','D0111',55),('first MLP','N10111',56),('second MLP','N11101',57),('mute pointer','N11110',58),('first attention','N01111',60),('second attention','N11011',61),('layer 0','N00111',62),('layer 1','N11001',63),('history input only','history',72)]:
    if key not in M: continue
    sub=M[key]; loss[key]=1-sub/base
    for idx,c in enumerate('冬歲'):
        match(i,f'{c} {fmt(sub[:,idx],"%")} loss {fmt(loss[key][:,idx],"%")}' )
    print(label,fmt(sub[:,0],'%'),fmt(sub[:,1],'%'),'loss 冬',fmt(loss[key][:,0],'%'),'歲',fmt(loss[key][:,1],'%'),'gap',match(i,fmt(gap(sub))))
pl=[G-.05,loss['D0111'][:,0]-.75]
for i,k in enumerate(('N10111','N11101','N11110'),78):
    pl.append(loss['D0111'][:,0]-loss[k][:,0]); at(i,'relative loss contrast '+k,pl[-1])
P1=all(lb(z)>0 for z in pl)
print('P1 all lower margins above 5 pp / 75% / other losses',P1)
for block,names,j,j2 in [('D',['table','M0','M1','P'],85,101),('N',['A0','M0','A1','M1','P'],107,139)]:
    d=len(names); grid=[]
    for mask in range(2**d):
        tag=format(mask,f'0{d}b'); v=M[block+tag]; grid.append(v)
        match(j+mask,f'{tag} {100*v[0,0]:.3f}% {100*v[0,1]:.3f}% {100*gap(v)[0]:+.3f}pp')
    ph=[torch.zeros_like(base) for _ in names]
    for order in itertools.permutations(range(d)):
        mask=0
        for index in order:
            new=mask | (1<<(d-1-index)); ph[index]+=grid[new]-grid[mask]; mask=new
    ph=[v/math.factorial(d) for v in ph]
    assert torch.allclose(sum(ph),grid[-1]-grid[0],atol=1e-12,rtol=0)
    print(block,'grid',len(grid),'orders',math.factorial(d),'telescoping PASS')
    for offset,(key,x) in enumerate(zip(names,ph)):
        s=f'{block} Shapley {key} 冬 {fmt(x[:,0])} 歲 {fmt(x[:,1])} contrast {fmt(gap(x))}'
        print(match(j2+offset,s))
A=gap(ph[0]); noA=gap(M['N01111'])
at(145,'A0 swing proportion',A/swing,'%'); at(145,'A0 above half',A-.5*swing); at(145,'no A0',noA)
P2=lb(A-.5*swing)>0 and ub(noA)<0
print('P2 >50% and no-A0 gap below zero',P2)
print('Proportion 歲 sites intact below no A0',float((res['N11111'][~win]<res['N01111'][~win]).double().mean()))
if '冬' in M:
    for pre,suf,i in [('', '',149),('withoutA0','',152),('','mute',154),('withoutA0','mute',156)]:
        a,b=[M[pre+c+suf] for c in '冬歲']; d=a-b; cue=d.mean(1); history=gap((a+b)/2); net=a[:,0]-b[:,1]
        assert (net-cue-history).abs().max()<1e-12
        for k,c in enumerate('冬歲'):
            text=f'H{c}: 冬 {fmt(a[:,k],"%")} 歲 {fmt(b[:,k],"%")} diff {fmt(d[:,k])}'
            print(pre,suf,match(i,text))
        text=f'gap {fmt(net)} cue {fmt(cue)} history {fmt(history)} cue minus history {fmt(cue-history)} interaction {fmt(gap(d))}'
        print(match(i+1,text))
        if i==149:
            P3=lb(d[:,0])>0 and lb(d[:,1])>0 and lb(cue-history)>0
            print('P3 both within-row differences >0 and cue > history:',P3)
    def avg(k): return M[k].mean(1)
    for i,c in enumerate('冬歲春夏秋年',158): at(i,'same history mix '+c,avg(c),'%')
    for other,i in [('歲',168),('秋',173)]:
        # 2x2 main effects in log odds of pooled mean; hybrid labels table then word
        L={k:torch.logit(avg(k)) for k in ('冬',other,other+'冬','冬'+other)}
        at(i-3,other+'/冬',avg(other+'冬'),'%'); at(i-2,'冬/'+other,avg('冬'+other),'%')
        diff=L['冬']-L[other]; cross=L[other+'冬']-L['冬'+other]; learned=(diff+cross)/2; card=(diff-cross)/2
        at(i,'冬−'+other,avg('冬')-avg(other)); at(i,'logit gap',diff,''); at(i,'table',card,''); at(i,'word',learned,''); at(i,'word minus table',cross,'')
        if other=='秋':
            P4=lb(avg('冬')-avg('秋'))>0 and lb(cross)>0
            at(174,'learned share',learned/diff,'%'); print('P4 winter vs autumn: both contrasts >0',P4)
    for j,c in enumerate('冬歲'):
        tags=[int(k[3:]) for k in M if k.startswith('out')]
        for i,rid in enumerate(sorted(tags),195+j*21): match(i,f'{c} out 月 {rid} adds nats '+fmt(M['out'+str(rid)][:,j],''))
        peak=max(tags,key=lambda x:M['out'+str(x)][0,j]); print(c,'largest output mark',peak,fmt(M['out'+str(peak)][:,j],''))
    for i,rid in enumerate([16,17,34,83,92],188):
        y=M['in'+str(rid)][:,0]; s=f'冬 in {rid} {fmt(y,"%")} loss {fmt(1-y/base[:,0],"%")}'; print(match(i,s))
    for key,i in [('priorA0',232),('localH0',234),('localH1',235)]:
        y=M[key]; s=f'local cut {key} 冬 {fmt(y[:,0],"%")} 歲 {fmt(y[:,1],"%")} gap {fmt(gap(y))}'; print(match(i,s))
    for flag,c,i in [(True,'~',269),(False,'~',286),(True,'的',270),(False,'的',290),(False,'歲',287)]:
        z=win.eq(flag)&prev.eq(pi[c]); raw=f'{100*res["N11111"][z].mean():.2f}%'; no=f'{100*res["N01111"][z].mean():.2f}%'; de=f'{100*(res["冬"][z]-res["歲"][z]).mean():+.2f}pp'
        print('conditional',match(i,f'{"冬" if flag else "歲"} prev={c} {int(z.sum())} {raw} {no}'),match(i,de))
    ver=[P1,P2,P3,P4]; print('Decision',ver,match(314,f'P1 {P1} P2 {P2} P3 {P3} P4 {P4} VERDICT: PARTIALLY SUPPORTED {sum(ver)}/4'))
    # Additional sensitivity / placebo, not part of D80 registration.
    if 'sample冬' in M:
        a,b=M['sample冬'],M['sample歲']; cue=(a-b).mean(1); hist=gap((a+b)/2)
        print('post hoc generation temperature 0.85 masked: row differences',fmt((a-b)[:,0]),fmt((a-b)[:,1]),'gap',fmt(a[:,0]-b[:,1]),'cue',fmt(cue),'history',fmt(hist))
    # Pooling in proportion to site counts rather than using equal strata,
    # and assigning disjoint histories per poem by parity as a sham split.
    alt=res['冬']-res['歲']; print('post hoc site-weighted cue',f'{100*alt.mean():+.3f}pp')
    h=(res['冬']+res['歲'])/2; coin=poem%2==0
    print('post hoc parity split history component',f'{100*(h[coin].mean()-h[~coin].mean()):+.3f}pp')
    print('post hoc first site per poem per cue')
    for mask in (win,~win):
        pp=poem[mask]; first=torch.ones_like(pp,dtype=torch.bool); first[1:]=pp[1:]!=pp[:-1]
        print('poems',int(first.sum()),'raw',f'{100*res["N11111"][mask][first].mean():.2f}%','paired',f'{100*alt[mask][first].mean():+.2f}pp')
print('Semantic checks against D80 reported fields:',len(checks),'mismatches',len(problems))
for e in problems: print('MISMATCH',e)
assert sha(wt)==expected
print('weights end',sha(wt),'D80 registration',sha(root/'PREREG.md'),'our registration',sha('PREREG.md'))
assert not problems and '冬' in M
print('ALL INDEPENDENT COMPUTATION CHECKS PASS')
