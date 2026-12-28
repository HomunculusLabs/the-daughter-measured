"""After analyze.py: independent D122-v decision, power and receipt checks. dpy audit.py."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import torch,hashlib,re,csv,json,io,itertools as it
from functools import lru_cache

torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
run=Path('../20261227-burn-D122')
record=Path('output.txt'); original=record.read_text()
prior,marker,past=original.partition('\nD122-v statistical checks |')
if marker: assert 'D122-v checks complete' in past
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha('stats.pt') in prior and 'whole-table checks PASS' in prior
assert sha('PREREG.md')=='1eae73d8ca5b9b5747e0122b9c5dfea3bf11a6526280c6738e1a6c1baac852da'
source=(run/'output.txt').read_text();lines=['']+source.splitlines()
assert sha(run/'output.txt') in prior
means=torch.load('stats.pt',weights_only=True,map_location='cpu')
result=io.StringIO()
def log(*x):
    print(*x,file=result)
    if str(x[0]).startswith(('Independent gates','D122-v checks','brief.md','index_line.txt','followups.json')):print(*x,flush=True)
def track(i,s):
    assert s in lines[i],(i,s,lines[i]);return s
log('\nD122-v statistical checks | audit.py',sha('audit.py'))
log('Evidence paths preserved; checks by worker output.txt line. Matched RNG 4000 paired draws; frame or page percentile intervals 95%.')

def cell(o,c,repeat=0,gap='short'):return means[f'primary_{gap}_{o}_{repeat}_{c}']
def old(o,x):return x if o[0]=='N' else 1-x
def pooledNT(d):return (d('NT')+d('TN'))/2
@lru_cache(None)
def resamples(size):return torch.randint(size,(4000,size),generator=torch.Generator().manual_seed(12227))
def stats(x):
    a=x[resamples(len(x))].mean(1).quantile(torch.tensor([.025,.975]))
    return float(x.mean()),float(a[0]),float(a[1])
def interval(x):
    a,l,h=stats(x);return f'{a:+.5f} [{l:+.5f}, {h:+.5f}]'
def m(x):return f'{x.mean().item():.5f}'
def checkci(i,desc,x):log(i,desc,track(i,interval(x)))
def fields(i,pairs):
    items=[]
    for col,x in pairs:items.append(track(i,col+'='+m(x)))
    log(i,' '.join(items))
def ckrow(i,o,columns,gap='short'):
    assert lines[i].startswith(f'{gap} {o} novel ');fields(i,[(c,cell(o,c,gap=gap)) for c in columns.split()])
def changes(x,y):
    assert not ((x==.5)|(y==.5)).any()
    up=((x<.5)&(y>.5)).sum().item();down=((x>.5)&(y<.5)).sum().item()
    u2=((x<.48)&(y>.52)).sum().item();d2=((x>.52)&(y<.48)).sum().item()
    n=len(x);return f'up={up}/{n} down={down}/{n} net={(up-down)/n:+.5f} strictUp={u2}/{n} strictDown={d2}/{n}'
def ckflip(i,desc,x,y):log(i,desc,track(i,changes(x,y)))

# Exact source, date and protocol separation; local chronology is not an external timestamp.
assert (run/'PREREG.md').stat().st_mtime < (run/'analyze.py').stat().st_mtime < (run/'lexicon.tsv').stat().st_mtime < (run/'cells.tsv').stat().st_mtime < (run/'SUPPLEMENT.md').stat().st_mtime < (run/'supplement.py').stat().st_mtime < (run/'output.txt').stat().st_mtime < (run/'brief.md').stat().st_mtime
primary,post=source.split('\nD122 DIAGNOSTICS after primary results;')
primarysha=hashlib.sha256(primary.encode()).hexdigest()
assert primarysha in post and primarysha in (run/'SUPPLEMENT.md').read_text()
log('Isolated primary SHA256 matches supplement',primarysha)
for f in ['analyze.py','PREREG.md','poem.txt','SUPPLEMENT.md','supplement.py','lexicon.tsv','cells.tsv']:
    assert sha(run/f) in source
assert sha('poem.txt')==sha(run/'poem.txt')
assert all(sha(p) in prior for p in run.iterdir())
sanity=[float(x) for x in re.findall(r'CHECK \S+: PASS max_abs=(\S+)',primary)]
assert max(sanity)<1e-10 and f'{max(sanity):.3e}' in lines[436]
log('D122 worker primary checks',len(sanity),'published maximum',f'{max(sanity):.3e}', 'from lines 410–436; not the checker\'s maximum.')
assert 'D75 anchor 4/4 PASS' in lines[11]
assert 'PARTIALLY SUPPORTED 1/5' in primary and 'PARTIALLY SUPPORTED 1/5' in post
assert len((run/'index_line.txt').read_text().splitlines())==1
brief=(run/'brief.md').read_text()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D122')
assert re.findall('^## (.*)$',brief,re.M)==['Verified','What it means','Open questions']
questions=json.loads((run/'followups.json').read_text())
assert 0<len(questions)<=2 and all(set(x)=={'title','goal'} and all(isinstance(s,str) and s for s in x.values()) for x in questions)
log('followups.json schema and scope checked:',len(questions),'proposed questions; not additional results.')
# Six rows of the brief and the complete 4-cue one-N range, long gap and NT readouts.
for i,o in [(29,'NT'),(31,'TN'),(33,'NNT'),(37,'NTT'),(41,'TNT'),(43,'TTN')]:
    ckrow(i,o,'H P' if i!=29 else 'H P HCov PCov Hpos Ppos Hflat Pflat PviaHflat mixT mixN')
    assert '| '+o+' | '+m(cell(o,'H'))+' | '+m(cell(o,'P'))+' |' in brief
for i,o in [(57,'NTTT'),(65,'TNTT'),(69,'TTNT'),(71,'TTTN')]:ckrow(i,o,'P')
assert all(cell('NTTT','P').mean()<cell(o,'P').mean()<cell('TTTN','P').mean() for o in ['TNTT','TTNT'])
ckrow(73,'NT','H P','long')
fields(119,[(c,cell('NT',c)) for c in 'P minusQ minusK off gainQ gainK int'.split()])
log('Scored gates')
for o in ['NT','TN']:checkci(396,'N attention '+o,cell(o,'H'))
a1=all(stats(cell(o,'H'))[1]>.5 for o in ['NT','TN'])
two=[]
for i,(o,winner) in enumerate([('NT','T'),('TN','N'),('NNT','N'),('TTN','T')],397):
    vals=cell(o,'P');checkci(i,'N copy '+o,vals);positive=stats(old(winner,vals))[1]>.5;two.append(positive)
    assert lines[i].endswith('PASS' if positive else 'FAIL')
a2=all(two)
def effect(o,col,gap='short'):return old(o,cell(o,col,1,gap))-old(o,cell(o,col,2,gap))
dH,dP=[pooledNT(lambda o:effect(o,col)) for col in ('H','P')]
for desc,x in [('repeat H',dH),('repeat P',dP),('repeat P-H',dP-dH)]:checkci(401,desc,x)
for i,o in [(269,'NT'),(270,'TN')]:checkci(i,'repeat P '+o,effect(o,'P'))
checkci(302,'long repeat P',pooledNT(lambda o:effect(o,'P','long')))
a3=dP.mean().item()>=.02 and min(stats(x)[1] for x in [dP,dP-dH])>0
nt=lambda key:cell('NT',key)
tn=lambda key:cell('TN',key)
ctrl=means['null'];assert ctrl.shape==(256,2,2,128)
null4=(ctrl[:,0,0]-nt('minusQ')[:,None]).mean(0)
null5=(ctrl[:,:,1]-torch.stack((nt('P'),1-tn('P')),1)[:,:,None]).mean((0,1))
def random_test(i,samples,obs):
    p=samples.quantile(.95).item();count=int((samples>=obs.mean()).sum())
    log(i,track(i,f'128 random directions p95={p:+.5f} max={samples.max():+.5f} mean={samples.mean():+.5f} at_least_observed={count}/128'))
    return float(obs.mean())>p
q=nt('P')-nt('minusQ');k=nt('P')-nt('minusK'); net=(nt('P')>.5).double()-(nt('minusQ')>.5).double()
ctrl4=random_test(402,null4,q)
for label,v in [('gain Q',q),('gain K',k),('net Q',net)]:checkci(403,label,v)
ckflip(403,'NT Q',nt('minusQ'),nt('P'))
a4=(float(q.mean())>=.05 and float(q.mean())>abs(float(k.mean())) and ctrl4 and float(net.mean())>=.05 and min(stats(q)[1],stats(net)[1])>0)
rev=lambda o,col:old(o,cell(o,col))-old(o,cell(o,'P'))
shift=pooledNT(lambda o:rev(o,'revQ'))
ctrl5=random_test(404,null5,shift)
for o in ['NT','TN']:checkci(405,'reversal Q toward older '+o,rev(o,'revQ'))
checkci(405,'pooled Q',shift)
for i,k2 in [(406,'revK'),(407,'revBoth')]:checkci(i,k2,pooledNT(lambda o:rev(o,k2)))
a5=(float(shift.mean())>=.01 and stats(shift)[1]>0 and min(float(rev(o,'revQ').mean()) for o in ['NT','TN'])>0 and ctrl5)
votes=[a1,a2,a3,a4,a5]
assert 'PREDICTIONS '+' '.join(f'{i}='+('PASS' if ok else 'FAIL') for i,ok in enumerate(votes,1))==lines[409]
verdict=('SUPPORTED' if all(votes) else 'PARTIALLY SUPPORTED' if any(votes) else 'REFUTED')+f' {sum(votes)}/{len(votes)}'
assert verdict in lines[443];log('Independent gates',votes,'=> D122',verdict)
# Positive controls, paired co-occurrence, matched and history alternatives, sign and specificity checks.
for i,baseline,boost in [(123,'P','stockBoost'),(124,'minusQ','qminusBoost')]:ckflip(i,'NT +1 nat '+baseline,nt(baseline),nt(boost))
assert float(((nt('minusQ')<.5)&(nt('qminusBoost')>.5)).double().mean())>=.05
ckflip(121,'NT donor Q',nt('P'),nt('revQ'))
ckflip(128,'TN donor Q',tn('P'),tn('revQ'))
log('Extra verifier checks (descriptive only, no new gates)')
for o in ['NT','TN','TNTT','TTTN']:
    H,P,K=map(lambda k:cell(o,k),['H','P','minusK'])
    log(o,'H<.5 AND P>.5',int(((H<.5)&(P>.5)).sum()),'of',len(H),'also K-<.5',int(((H<.5)&(P>.5)&(K<.5)).sum()),'P-minus-off',interval(P-cell(o,'off')))
log('NT: conditional P win but full raw N<T',int(((nt('P')>.5)&(nt('mixN')<nt('mixT'))).sum()),'orientation-averaged older P',interval((nt('P')+1-tn('P'))/2))
log('NT K-only vs Q-only effects are not additive: interaction',interval(nt('int')))
for i,o in [(452,'NT'),(459,'TN'),(464,'NTT'),(469,'TNT'),(474,'TTN'),(479,'NTTT'),(484,'TNTT'),(489,'TTNT'),(494,'TTTN')]:
    fields(i,[(c,cell(o,c)) for c in 'H P minusK minusQ off gainK gainQ kNet qNet'.split()])
    for j,tag in enumerate(['K','Q'],1):
        x=cell(o,'minus'+tag);y=cell(o,'P')
        checkci(i+j,o+' gain '+tag,y-x);ckflip(i+j,o+' '+tag,x,y)
        ckflip(i+3,o+' +1 nat no-'+tag,x,cell(o,'Nboost'+tag))
# Recompute NT log-score terms + nonlinear division using all arrival orders.
split=[]
for kind in ['N','T']:
    p=nt('scoreStop'+kind);total=nt('score'+kind);local=total-p
    for label,x in [('stop',p),('mark',local),('total',total)]:checkci(457,kind+' '+label,x)
    sign=1 if kind=='N' else -1;split.extend([p*sign,local*sign])
assert torch.max(torch.abs(nt('minusK').logit()+sum(split)-nt('P').logit()))<1e-10
credits=torch.zeros(4,256)
for order in it.permutations(range(4)):
    z=nt('minusK').logit()
    for j in order:
        z1=z+split[j]; credits[j]+=(z1.sigmoid()-z.sigmoid())/24
        z=z1
for desc,v in zip(['stopN','markN','stopT','markT'],credits):checkci(456,'permutation average '+desc,v)
assert (credits.sum(0)-k).abs().max()<1e-10
# Reciprocal and no-match controls with the worker's coding of the older sign.
def crossed(o,col):
    get=lambda hist,tail:old(o,means[f'cross_{o}_{hist}_{tail}_{col}'])
    C=get('CD','C')-get('DC','C');D=effect(o,col);E=get('DC','E')-old(o,cell(o,col))
    return torch.stack([D,C,(C+D)/2,E])
for i,col in enumerate(['H','P','minusQ','minusK','off'],499):
    for label,x in zip(['D','C','crossed','neither'],pooledNT(lambda o:crossed(o,col))):checkci(i,col+' '+label,x)
# First mixed and first older minority events, bootstrap at page level, not pooled events.
for name,pos,tag in [('first',504,'firstMixedNT'),('N',508,'oldMinorityN'),('T',512,'oldMinorityT')]:
    def select(col):
        a=means[f'natural_{name}_{col}']
        if name=='first':return a[means['natural_first_NT']]
        return old(name,a)
    y=select('P');n=len(y)
    log(pos,track(pos,f'Generated pages {tag} n {n} of 2048'))
    fields(pos+1,[('H',select('H')),('P',y)])
    for i,pth in enumerate(['K','Q'],pos+2):
        x=select('minus'+pth);checkci(i,tag+' '+pth,y-x);ckflip(i,tag+' '+pth,x,y)
log(372,track(372,'first mixed event available '+str(len(means['natural_first_P']))))
# Numerical citation ledger. Exact token matches at the appropriate places, not substring search.
num=re.compile(r'D\d+|L\d+H\d+|[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:/\d+|%)?')
byline={4:[1],10:[443],14:[1,408],18:[1],20:[29],21:[31],22:[33],23:[37],24:[41],25:[43],27:[57,71],29:[29,73],33:[1],35:[119,120,124,403],36:[1,119,120,403],37:[405,406],39:[453,408,457],41:[484,485,464,465,496],45:[401,269,270,302],47:[1,499,500,503],51:[20,21,24,117],53:[372,377,506,507,508,510],55:[11,436]}
filemaps={'brief.md':byline,'index_line.txt':{1:[1,29,401,403,443]},'followups.json':{i:[1] for i in (4,8)}}
# Check a written unsigned magnitude against the signed source when the word 'loss' supplies its direction.
for fn,mp in filemaps.items():
    total=0
    for i,ln in enumerate((run/fn).read_text().splitlines(),1):
        if fn=='brief.md' and i==2:
            assert ln=='tags: [daughter-eim1, brief, runner-astra]' and 'daughter-eim1/weights/daughter-eim1' in prior
            log('Metadata identifier daughter-eim1 verified against the task and weight path, not a measurement.')
            continue
        words=num.findall(ln)
        if not words:continue
        cites=mp[i];found=[]
        for token in words:
            allowed={token}
            if token[0].isdigit():allowed.add('+'+token)
            if fn=='brief.md' and i==35 and token=='0.02710':allowed.add('-'+token);assert 'loss of' in ln
            relevant=[j for j in cites if allowed.intersection(num.findall(lines[j]))]
            assert relevant,(fn,i,token,cites)
            if fn=='brief.md' and i==51 and token in ('6','13'):
                chosen={'6':21,'13':24}[token]
                assert chosen in relevant and lines[chosen].endswith(', '+token+']')
                relevant=[chosen]
            found.append(token+'@'+str(relevant[0]));total+=1
        log('CITATION',fn,'line',i,'value@D122-output-line',' '.join(found))
    log(fn,'numeral occurrences incl IDs',total,'missing 0')
assert sha('PREREG.md') in prior and sha('analyze.py') in prior
weight=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
assert sha(weight) in prior and sha(weight) in source
log('D122-v checks complete | SHA256 weights',sha(weight),'D122-v prereg',sha('PREREG.md'))
assert record.read_text()==original
if marker:
    # Rebuild only the ledger to disambiguate the long nearest vs short far lag.
    assert result.getvalue().split('\n',2)[2]==past.split('\n',1)[1].replace('6@21 13@21','6@21 13@24')
    Path('rebuilt.txt').write_text(prior+result.getvalue());Path('rebuilt.txt').replace(record)
else:
    with record.open('a') as f:f.write(result.getvalue())
