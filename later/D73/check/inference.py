"""Independent cluster resampling + one-to-one number audit for D73. Run with dpy."""
import sys,re
sys.dont_write_bytecode=True
from utils_v import *
receipt('inference.log');t.set_num_threads(1);gate('start')
source=(R/'output.txt').read_text(); lines=source.splitlines(); brief=(R/'brief.md').read_text().splitlines(); index=(R/'index_line.txt').read_text().strip()
assert len(index.splitlines())==1 and len(lines)==644
assert sha(R/'output.txt')=='f0b647cff25b123c8147da5ed0ce7824886229d4a9a4339551ff59b295adb656'
assert sha(R/'brief.md')=='6810d910c553420f4a3d300b209646b025acbcb82f5c5208e9a39cb84a7d28b6'
assert sha(R/'index_line.txt')=='642d3783108399b6286b386bb73cc65853d16cb61f4b77a7891b68b8c21d3d96'
linemap={2:[2],4:[2],8:[3,250,343,395],12:[397,398,399,400,401,594,595,596,597],16:[402,598],17:[409,600],18:[413,601],19:[417,602],20:[2,405,599],22:[403,410,412,421,436,456,480,494,603,604,605,607,608,609,610],24:[625,629,631,635,641,643],28:[258,280,281,282,284,285,289,554,555,556,557,558,560],29:[258,295,300,302,331,332,333,339,340,561,562,572,573,574,575,576,577],30:[258,291,298,336,341,342,563,569,571,578,579],34:[258,259,345,580],36:[2,259,346,356,357,358,391,581,582,583,587],37:[2,344,363,370,373,376,377,584,586,588,589,590],38:[521,527,529,530,611,612,613],42:[117],46:[15,616],47:[50,617],48:[85,618],50:[271,510,619],52:[250,258,549,551],60:[361,591]}
pat=r'[-+]?\d+(?:\.\d+)?'
nums=[]
for line,s in enumerate(brief,1):
    ns=re.findall(pat,s)
    if not ns:continue
    assert line in linemap,(line,ns)
    refs=linemap[line]; text=' '.join(lines[j-1] for j in refs)
    for token in ns:
        assert token in source,(line,token)
        if line==22 and token=='34':continue # referenced D34, not a measurement; separately inspected in vault
        assert token in text or token.lstrip('+') in text,(line,token)
    print('D73 brief line',line,'numbers',*ns,'| source output lines',*refs)
    nums+=ns
ni=re.findall(pat,index);assert all(x in nums and x in source for x in ni)
print('original index tokens',*ni, '| all in linked body and source; same claims verified')
print('number occurrences brief/index',len(nums),len(ni),'distinct literals',len(set(nums+ni)))
print('D34 lines 73-81 of filed brief: multi-head finding, pointer off, different estimand; D73 does not equate magnitudes.')
print('Original result and index number strings all present. Formatted measurements checked below against numeric ledgers, not by substring alone.')

# Resampling distributions exactly share the original generator stream, via independent bincount aggregation.
po=ledger('poems');pairs=ledger('pairs');free=ledger('paired-free');local=ledger('local')
seeds=[730901,730902,730905,730914]

def bootstrap(tab,seed):
    n=len(next(iter(tab.values())));indices=t.randint(0,n,(2000,n),generator=t.Generator().manual_seed(seed))
    weights=t.stack([t.bincount(row,minlength=n) for row in indices]).double()
    cols=list(tab); data=t.stack([tab[k] for k in cols],1)
    vals=t.cat([data.mean(0,True),weights@data/n],0)
    return dict(zip(cols,vals.T))

def triple(x):return [float(x[0]),*x[1:].quantile(t.tensor([.025,.975])).tolist()]
pairTV=po['swap.TV12'].reshape(-1,2).mean(-1); pairs['swap.TV12correct']=pairTV
P,D,F,C=[bootstrap(v,seed) for v,seed in zip([po,pairs,free,local],seeds)]
checks={}; nlines={}; reported={}

def trace(k,x):
    raw=triple(x);checks[k]=raw
    found=[(i+1,s) for i,s in enumerate(lines) if s.startswith(k+' ') and re.match(r'^\s*[-+]\d+\.\d+ \[',s[len(k):])]
    if not found:raise ValueError(k)
    [(j,ref)]=found; z=list(map(float,re.findall(r'[-+]\d+\.\d+',ref[len(k):])))
    assert len(z)==3 and max(abs(a-b) for a,b in zip(raw,z))<5.00001e-8,(k,raw,z)
    nlines[k]=j;reported[k]=z

for k,x in P.items():
    prefix=k.split('.')[0]
    if prefix in ('ai','x','le','period'):
        if k.endswith('.count') or k.endswith('.gain.stock'):continue
        den=prefix+'.count';trace(k+'/'+den,x/P[den])
    else:trace(k,x)
for x,y in [('dropLag1.TV4','all.4'),('dropLag1.TV4','dropLag2.TV4'),('dropOld.TV12','all.12'),('pos.TV12','all.12')]:trace(x+'/'+y,P[x]/P[y])
for stat in ['off','noCue','cut1','cut2']:trace('diff gain ai-x gain.'+stat,P['ai.gain.'+stat]/P['ai.count']-P['x.gain.'+stat]/P['x.count'])
for k,x in D.items():
    if k=='swap.TV12correct' or ('.raw.' in k and not k.startswith('full.')):continue
    trace(k,x)
for tab in [F,C]:
    for k,x in tab.items():trace(k,x)
print('Recalculated',len(checks),'point and 95% percentile interval triplets using 2000 draws per table. All match stated computation including poem-based auxiliary swap.TV12.')
for key in ['TV','stock.lag1','lag1_adv','dropLag1.TV4/all.4','dropLag1.TV4/dropLag2.TV4','stock.oldmass','pos.oldmass','dropOld.TV12/all.12','pos.TV12/all.12','full.off','semantic.off','full.oldoff','full.swap','shuffled.swap','advantage.swap','diff gain ai-x gain.noCue','localGain','aiNi']:
    print('independent estimate [lo hi]',key,*['%+.8f'%v for v in checks[key]])
print('swap.TV12 ancillary only, not a reported brief interval: original poem bootstrap %.7f [%.7f, %.7f]'%tuple(checks['swap.TV12']))
print('swap.TV12 corrected by joint resampling of 768 donor/recipient pairs seed 730902: %.7f [%.7f, %.7f]'%tuple(triple(D['swap.TV12correct'])))
print('within-pair correlation of the two directions of swap.TV12',float(t.corrcoef(po['swap.TV12'].reshape(-1,2).T)[0,1]))

# Every numeric estimate, interval and count in the front-facing text at its displayed precision.
def show(i,k,percent=True,ci=False):
    y=checks[k]; selected=y if ci else y[:1]; expected=[('%.2f'%(x*100)) if percent else ('%.4f'%x) for x in selected]
    for s in expected:assert s in brief[i-1] and s in source,(i,k,s,brief[i-1])
    print('line',i,'worker log',nlines[k],k,*expected)
for i,prop in [(12,'a1'),(12,'cue.a1'),(12,'prevQK1'),(12,'curQK1'),(16,'P.stock'),(17,'P.noCue'),(18,'P.cut1'),(19,'P.cut2'),(20,'P.off'),(22,'V.stock'),(22,'V.noCue'),(22,'gain.noCue')]:show(i,'ai.'+prop+'/ai.count',not prop.endswith('QK1'))
for i,keys in [(22,['x.gain.noCue/x.count','period.gain.off/period.count','le.gain.off/le.count']),(24,['stock','local','positive','absPriorDifference']),(28,['flip','stock.copy','off.copy']),(29,['stock.lag1','pos.lag1','dropLag1.TV4/all.4','pos.winmatch']),(30,['stock.oldmass']),(34,['eligible']),(36,['full.stock','full.raw.off']),(37,['full.oldoff','full.oldoff0','full.swap','shuffled.swap']),(60,['sound.off'])]:
    for k in keys:show(i,k)
for i,keys in [(28,['KL','VocabTV']),(29,['dropLag1.TV4/dropLag2.TV4','noPrev.TV4','noCurr.TV4','noPos.TV4']),(30,['dropOld.TV12','all.12','pos.TV12/all.12'])]:
    for k in keys:show(i,k,False)
for i,k in [(22,'diff gain ai-x gain.noCue'),(24,'localGain'),(28,'TV'),(30,'dropOld.TV12/all.12'),(36,'full.off'),(36,'semantic.off'),(37,'advantage.swap'),(38,'aiNi')]:show(i,k,i not in [28,30,38],True)
for key,x in [('ai',1895),('x',1207)]:assert int(po[key+'.count'].sum())==x
assert len(local['stock'])==922 and int((pairs['full.off']>0).sum())==554 and len(pairs['full.off'])==768
for k in ['distinctBigram','tilde']:
    row=next(s for s in Path('anchors.log').read_text().splitlines() if s.startswith('free generation '+k+' '));u=row.split()
    for x in [u[4],u[6]]:assert f'{float(x):.4f}' in brief[37]
for i,name in [(46,'prev'),(47,'curr'),(48,'OV')]:
    row=next(s for s in Path('anchors.log').read_text().splitlines() if s.startswith('independent signed projection '+name+' '))
    assert re.findall(pat,brief[i-1])==row.split('=>')[1].split()
if Path('replay.log').exists() and 'REPLAY PASS' in Path('replay.log').read_text():
    row=next(s for s in Path('replay.log').read_text().splitlines() if s.startswith('stock direct path projection '))
    assert row.split()[-1] in brief[49]
# Apply the original registered thresholds even if an alternative test might be nicer.
A=P['stock.lag1'][0]>=.5 and P['lag1_adv'][0]>=.05;B=P['dropLag1.TV4'][0]>=P['all.4'][0]*.5 and P['dropLag1.TV4'][0]>=2*P['dropLag2.TV4'][0]
hist=(P['stock.oldmass'][0]>=.55 and P['dropOld.TV12'][0]>=.5*P['all.12'][0] and P['pos.TV12'][0]<.65*P['all.12'][0]); nonliteral=checks['full.off'][0]>=.0015 and min(checks[k][1] for k in ('full.off','semantic.off'))>0
transfer=checks['full.swap'][0]>=.002 and min(checks[k][1] for k in ('full.swap','advantage.swap'))>0
print('Initial relay A B',bool(A),bool(B),'refuted' if not A and not B else 'not refuted')
print('Discovery-selected name distributed / nonliteral / transfer',bool(hist),bool(nonliteral),bool(transfer),'total',sum(map(int,[hist,nonliteral,transfer])),'of 3')
assert not A and not B and hist and nonliteral and transfer
print('Power diagnostic: cluster SE vs registered point bar (not a retrospective significance test)')
for k,bar in [('full.off',.0015),('semantic.off',0.),('full.swap',.002),('advantage.swap',0.),('shuffled.swap',.002)]:
    se=float(pairs[k].std()/math.sqrt(len(pairs[k]))); mean=float(pairs[k].mean()); print(k,'estimate',mean,'SE',se,'threshold',bar,'distance in SE',(mean-bar)/se)
print('Block shuffle and other-head old deletion both below corresponding size bars; shuffled scores can be positive, hence test against shuffled matters.')
gate('end');print('INFERENCE PASS')
