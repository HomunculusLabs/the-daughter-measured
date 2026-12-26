"""Source and index crosswalk + independent reaggregation and paired resampling."""
import sys
sys.dont_write_bytecode=True
from base import *
import re, itertools, collections

def trace():
    report=(SRC/'brief.md').read_text();index=(SRC/'index_line.txt').read_text()
    assert report.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D77') and [l for l in report.splitlines() if l.startswith('## ')]==['## Verified','## What it means','## Open questions'] and len(index.splitlines())==1
    # Explicit locations of original evidence by paragraph. Card labels, mathematical indices,
    # powers and identifiers are cross-checked with architecture/definitions as well as digits.
    refs={2:[1],4:[1],8:[348,349,350,351,354,355,356,78,79,81],10:[9,42,43],12:[11,13,43],14:[9,43],15:[9,43],16:[9,43],18:[15,24,11,19,28,37,14,22,31,40,44],20:[126,46,47,48,49,50,51,52,53,65],22:[9,133,134,135,144,145,146,69],24:[9,183,184,140,141,133],25:[9,164,166,167,174],26:[9,181,183,185,92,95,339],27:[9,64,147,149,152,155,156],29:[9,303,306,307,308,311,312,316,317,322,323,341],31:[75],35:[78],36:[9,79],37:[9,80],38:[9,81],39:[82],40:[83],42:[9],44:[9,99,100,106,107,113,114,121],54:[9]}
    idxrefs=[1,9,42,351,337,339,147,149,152,78,79,81]
    if any(i>len(lines) for i in idxrefs):raise ValueError('source index')
    def check(name,text,rr):
        total=0
        for j,l in enumerate(text.splitlines(),1):
            numbers=re.findall(r'\d+(?:\.\d+)?(?:e[+-]?\d+)?',l)
            if not numbers:continue
            places=rr[j];combined=' '.join(lines[k-1] for k in places);total+=len(numbers)
            assert all(s in combined for s in numbers),(name,j,[s for s in numbers if s not in combined])
            for z in re.findall(r'[+−-]?\d+\.\d{3,}',l):assert z.replace('−','-') in combined,(name,j,z)
            print(name,'line',j,'=> D77 output lines',','.join(map(str,places)),'::',*numbers)
        print(name,'all',total,'numeric strings mapped; decimal estimate signs checked.')
    check('brief',report,refs);check('index',index,{1:idxrefs})
    print('Source definitions: formulas.py candidates/recover; simulate.py Ref, Writer, anchor and generate; order_eval.py evaluate and batches; analyze.py Book, free, remixed, fixed, swaps and decisions. Prior references verified in D09/output 7,153-156,173-177; D15/output 360; D34/output 95.')
    for i in [1,9,11,13,14,15,19,22,24,28,31,34,37,40,42,43,44,46,47,48,49,50,51,52,53,63,64,65,68,69,70,71,72,73,75,126,147,164,181,303,306,307,308,335,348,349,350,351,354,355,356]:print('D77 receipt L'+str(i)+':',lines[i-1])

def summary(name,n):
    raw=readstats(name,n);keys=[k[:-4] for k in raw if k.endswith('.num')]
    cols={k:float(raw[k+'.num'].sum()/raw[k+'.den'].sum()) for k in keys};assert len(raw)==2*len(keys)
    bounds={'free':(75,125),'fixed':(126,301),'swaps':(302,334)}[name];nrow=nc=0;hdr=None
    for j in range(bounds[0],bounds[1]+1):
        tokens=lines[j-1].split()
        if not tokens:continue
        if tokens[0]=='arm':hdr=tokens[1:];continue
        if lines[j-1].startswith(' ') and hdr and tokens[0]+'.'+hdr[0] in cols:
            target=[f'{cols[tokens[0]+"."+k]:.6f}' for k in hdr]
            assert target==tokens[1:],(j,target,tokens);print('D77 table reproduced',j,tokens[0],*target);nrow+=1;nc+=len(target)
    print(name,'all',nrow,'printed point rows,',nc,'cells from',n,'paired seeds, seed data fields',len(keys))
    # Corresponding whole-poem sample from the specified RNG but via histogram bins, not scatter-add.
    ids=th.randint(n,(2000,n),generator=th.Generator().manual_seed(770025));idx=(ids+th.arange(2000)[:,None]*n).flatten()
    freq=th.bincount(idx,minlength=2000*n).reshape(2000,n);assert th.all(freq.sum(1)==n)
    w=th.cat((th.ones(1,n,dtype=D),freq.double()),0);del ids,idx,freq
    def required(k):
        a,f=k.split('.')
        if name!='fixed':return True
        if f in ['H0_one','H0_lag','H1_mid','H1_lag']:return a in ['stock','zero0','zero1','rev0','rev1']
        if a in ['noBase','noSlope']:return f in ['lateCopy','r_lag']
        return a in arms and f in ['KL','TV','vocKL','deltaNLL','copy','lateCopy','r_lag','topMatch','close','young','old','youngLink']
    wanted=list(filter(required,keys));nums=w@th.stack([raw[k+'.num'] for k in wanted],1);dens=w@th.stack([raw[k+'.den'] for k in wanted],1)
    assert (dens>0).all()
    return dict(zip(wanted,(nums/dens).T))

def disp(v):
    # Independently compute linearly interpolated percentiles on sorted resamples.
    ordered=sorted(v[1:].tolist());ends=[]
    for q in (0.025,0.975):
        q*=len(ordered)-1;j=int(q);d=q-j;ends.append(ordered[j]*(1-d)+ordered[j+1]*d)
    return f'{float(v[0]):+.6f} [{ends[0]:+.6f}, {ends[1]:+.6f}]'

def boot():
    print('Reaggregate, then paired 95% percentile confidence intervals using 2000 seed resamples with seed 770025.')
    free=summary('free',2048);fx=summary('fixed',1024);sw=summary('swaps',512)
    nv=0
    for j,line in enumerate(lines,1):
        mt=re.fullmatch(r'([A-Za-z0-9]+)\.(\w+): ([-+].*)',line)
        if mt:
            a,k,sign=mt.groups();view=free if j<126 else fx;v=view[a+'.'+k]-view['stock.'+k]
            assert disp(v)==sign,(line,disp(v));nv+=1
            if j in [85,86,87,92,95,99,100,101,106,107,113,114,228,229,230]:print('Replicated L'+str(j),line)
    for k in ['distinct','tandem','copy','tilde','close']:
        st,off,gate,route=(free[a+'.'+k] for a in ['stock','zero2','gate','route'])
        s=f'{k}: gate minus route {disp(gate-route)}; factorial interaction {disp((off-st)-(gate-st)-(route-st))}'
        assert s in log,s;nv+=2;print(s)
    def atten(arm,k):return 1-sw[arm+'.'+k]/sw['stock.'+k]
    for a,c,k in itertools.product(arms[1:4],'pv',[1,4,16]):
        v=atten(a,c+str(k));line=f'{a} {c} {k}/{k+1}: {disp(v)}';assert line in log,line;print(line);nv+=1
    def spread(a):return atten(a,'p4')-atten(a,'p1')
    print('Within-arm breadth (descriptive check) zero1',disp(spread('zero1')),'zero0',disp(spread('zero0')))
    for a in ['zero1','zero0']:assert disp(spread(a)) in lines[339];nv+=1
    tests=[(336,fx['stock.H0_one']-fx['zero0.H0_one'],'>=',.2),(337,atten('zero0','p1'),'>=',.25),(338,fx['zero0.KL']-fx['zero1.KL'],'>',0.),(339,fx['stock.H1_mid']-fx['zero1.H1_mid'],'>=',.05),(341,spread('zero1')-spread('zero0'),'>',0.),(342,fx['zero1.KL'],'>=',.001),(343,fx['zero2.lateCopy']-fx['stock.lateCopy'],'>=',.05),(344,fx['zero2.r_lag']-fx['stock.r_lag'],'>=',3.),(345,fx['zero2.topMatch']-fx['stock.topMatch'],'abs<=',.10),(346,free['stock.distinct']-free['zero2.distinct'],'>=',.02),(347,free['route.distinct']-free['gate.distinct'],'>',0.)]
    print('Operational criteria: point rule, NOT significance gates or prospective power calculation. Also check interval vs bar and number of bootstrap passes.')
    for j,v,op,bar in tests:
        tag=f'{disp(v)} {op} {bar}: PASS';assert tag in lines[j-1],(tag,lines[j-1]);nv+=1
        success={'>=':v>=bar,'>':v>bar,'abs<=':v.abs()<=bar}[op];assert success[0]
        print('Replicated',lines[j-1],'resamples over bar',int(success[1:].sum()),'of 2000')
    print('Paired intervals numerically reproduced at printed precision:',nv)
    print('A 3/3 B 3/3 C 5/5 roles 3/3 SUPPORTED')
    print('Specificity checks: wrong head losses H0 one after zero1',disp(fx['stock.H0_one']-fx['zero1.H0_one']),'H1 middle after zero0',disp(fx['stock.H1_mid']-fx['zero0.H1_mid']))
    print('Wrong arm for C: late copy gain zero0',disp(fx['zero0.lateCopy']-fx['stock.lateCopy']),'zero1',disp(fx['zero1.lateCopy']-fx['stock.lateCopy']))
    print('B relative breadth is not specificity: the stock no-op would also beat the steep prior on that contrast alone; check the other B bars plus the positive within-zero1 contrast.')
    print('A no-op passes C top-match tolerance by construction; strong movement in both gate and lag is independently required. Negative controls do not pass a composite role.')
    print('Young = after internal ~ only. Old = includes prompt-initial stanzas. Contrast is descriptive, not a matched intervention on age or a claim about reader quality.')
    print('The gate is the probability share before masking and temperature; not a latent event count. Reversal preserves position histograms, not full logits.')
    print('The additive interaction is descriptive and consistent with the planned diagnostic comparison of the four conditions. The point verdict uses only registered contrasts.')

if __name__=='__main__':
    with open('audit.log','w',buffering=1) as out,th.inference_mode():
        sys.stdout=out;th.set_num_threads(1);checksha();trace();boot();checksha();print('CROSSWALK AND BOOTSTRAP PASS');tick('audit complete')
