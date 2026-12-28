"""Independent paired inference, projection audit, adjudication and literal/semantic crosswalk. Run after verify.py via dpy."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from collections import defaultdict, Counter
import torch, re, math, os, hashlib, json, itertools, io
assert Path.cwd()==Path(__file__).resolve().parent and os.nice(0)>=15
torch.set_num_threads(1)
root=Path('../20261227-burn-D115')
log=(root/'output.txt').read_text().splitlines(); ref=['']+log
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
base=Path('output.txt').read_text().split('BEGIN INFERENCE')[0]; assert 'FULL STOCK REPLAY PASS' in base and sha('rederived.pt') in base
panel=torch.load('rederived.pt',weights_only=True,map_location='cpu')
for p,v in panel['hashes'].items(): assert sha(p)==v
cols=panel['cols']; data=panel['data']; matched=panel['matched']
assert sha('ess.pt') in base
for g,kish in torch.load('ess.pt',weights_only=True,map_location='cpu').items(): matched[g]['pool','ess5']=kish
N=1024; B=3000; both=(0,1)
out=io.StringIO()
def note(*a): print(*a,file=out)
note('BEGIN INFERENCE D115-v',sha(__file__))
note('Own rescore, paired seeds',N,'T=0.85 and 0.50, 80 draws each; seed 11527,',B,'resamples; marginal 95% intervals with linear interpolation.')
# Shared multiplicities by scatter for every seed and arm; use a direct
# index-and-mean computation for the main contrasts as a cross-check.
idx=torch.randint(0,N,(B,N),generator=torch.Generator().manual_seed(11527))
multiplicity=torch.zeros((B+1,N),dtype=torch.float64)
multiplicity[0]=1
multiplicity[1:].scatter_add_(1,idx,torch.ones_like(idx,dtype=torch.float64))
assert (multiplicity.sum(1)==N).all()
E={(g,h,k):(multiplicity @ rows)/N for (g,h),tab in data.items() for k,rows in tab.items()}
raw=lambda a,k:a[...,cols.index(k)]
def interval(vec):
    assert vec.shape==(B+1,) and torch.isfinite(vec).all()
    y=vec[1:].sort().values.tolist(); ans=[float(vec[0])]
    for p in (.025,.975):
        f=p*(len(y)-1); i=math.floor(f); ans.append(y[i]+(f-i)*(y[i+1]-y[i]))
    return ans

def same(x,y):
    assert float(torch.max(torch.abs(x-y)))<2e-10

def byread(vec,r,conditional=True):
    val=lambda k:raw(vec,k+str(r))
    mass=raw(vec,'mass') if conditional else 1.
    fields={}
    for name in ['none','tie','close','wonH']+[f+t for f in 'whm' for t in 'DCS']:
        fields[name]=val(name)/mass*(100 if name in ('wD','wC','wS','none','tie','close') else 1)
    for k in 'hw':
        for x,y in ('DC','DS','CS'): fields[k+x+y]=fields[k+x]-fields[k+y]
    fields['lostH']=(val('hD')-val('wonH'))/mass
    if conditional:
        fields['winCost']=val('wonH')/val('wD')
        fields['elseCost']=(val('hD')-val('wonH'))/(mass-val('wD'))
        same(fields['wD']+fields['wC']+fields['wS']+fields['none']+fields['tie'],100)
    return fields

def switches(vec,conditional=True):
    mass=raw(vec,'mass') if conditional else 1.
    ans={k:raw(vec,k)/mass*(1 if k in ('Cnum','Cnorm') else 100) for k in 'CD DC SD DS gain loss Cnum Cnorm phiD phiC phiS'.split()}
    for p in 'whm':
        for k in 'DCS':
            ans['d'+p+k]=(raw(vec,p+k+'1')-raw(vec,p+k+'0'))/mass*(100 if p=='w' else 1)
    ans['other']=ans['dwD']+ans['DC']+ans['DS']-ans['CD']-ans['SD']
    same(ans['dwD'],ans['gain']-ans['loss']); same(ans['dwD'],ans['phiD']+ans['phiC']+ans['phiS'])
    same(ans['dhC'],ans['Cnum']+ans['Cnorm'])
    return ans

def diff(y,x): return {k:v-x[k] for k,v in y.items()}

def row(prefix):
    loc=[i for i,s in enumerate(ref) if s.startswith(prefix)]; assert len(loc)==1,(prefix,loc)
    return loc[0]

# Check the submitted numeric output in its own context by matching each
# row to reconstructed fields, not by searching all logs for the number.
checks=defaultdict(dict)
def check(i,key,v,ci=False,fmt='+',field=None):
    arr=interval(v) if ci else [float(v.flatten()[0]) if torch.is_tensor(v) else float(v)]
    ss=[format(x,fmt+'.4f') for x in arr]; rendered=ss[0]+(' ['+', '.join(ss[1:])+']' if ci else '')
    match=(key if field is None else field)+rendered
    assert match in ref[i],(i,match,ref[i])
    assert key not in checks[i]; checks[i][key]=ss
    return arr

def checkeq(i,fields,sign=''):
    keys=re.findall(r'\b([a-zA-Z]+)=[+-]?\d+\.\d{4}\b',ref[i]); assert keys,ref[i]
    for k in keys: check(i,k,fields[k],'[' in ref[i],sign,field=k+'=')

stats={(g,r,h,k):byread(v,r) for (g,h,k),v in E.items() for r in both}
H={}; diag={}; order={}; status={}; primary=('wD','wC','wS','hD','hC','hS','mD','mC','mS')
for g,r in itertools.product(both,repeat=2):
    label=f'G{g}R{r}'
    for h in both:
        for k in ['warm','cold','emit']:
            a=stats[g,r,h,k]; checkeq(row(f'{label} h={h} q={k} '),a)
        checkeq(row('cold q CI '+label+f' h={h} '),stats[g,r,h,'cold'])
    i=row('EMPIRICAL '+label+' ')
    diag[g,r]=diff(stats[g,r,1,'emit'],stats[g,r,0,'emit'])
    checkeq(i+1,diag[g,r],'+')
    if g:
        for h,k in enumerate(['warm','cold']): checkeq(i+2+h,diff(stats[g,r,h,'emit'],stats[g,r,h,k]),'+')
    H[g,r]=diff(stats[g,r,1,'cold'],stats[g,r,0,'cold'])
    checkeq(row(label+' HISTORY '),H[g,r],'+')
    for k in primary:
        a,b,c,d=(stats[g,r,h,q][k] for h in both for q in ('warm','cold'))
        vals={'choiceW':b-a,'choiceC':d-c,'Hcold':d-b,'Hwarm':c-a,'total':d-a,'tempInteraction':d-c-b+a}
        order[g,r,k]=vals
        same(vals['Hcold']+vals['choiceW'],vals['total']); same(vals['Hwarm']+vals['choiceC'],vals['total'])
        i=row(f'{label} {k} choiceW ')
        for what,num in vals.items(): check(i,what,num,True,field=what+' ')

# Contrast matrix applies directly to H ordered by G then R.
contrasts={'A':(0,-1,0,1),'B':(0,0,-1,1),'A0':(-1,0,1,0),'B0':(-1,1,0,0),'I':(1,-1,-1,1),'symmetricWriter':(-.5,-.5,.5,.5),'symmetricReader':(-.5,.5,-.5,.5)}
banks=list(itertools.product(both,repeat=2))
lin=lambda x,w:sum(v*c for v,c in zip(x,w))
routes={}
for k in [*primary,'hDC','hDS','hCS','wDC','wDS','wCS']:
    i=row('FACTOR '+k+' '); j=row('ROUTES '+k+' ')
    for g,r in banks: check(i,f'H{g}{r}',H[g,r][k],True,field=f'H{g}{r} ')
    for key,w in contrasts.items():
        routes[key,k]=lin([H[gr][k] for gr in banks],w)
        check(j,key,routes[key,k],True,field=key+' ')

# Check planning and dispersion without using the original reported estimates.
mde=(1.96+.84)*20/N**.5
check(row('precision normal MDE '),'MDE',mde,False,'',field='sqrt(N) ')
seedv=[100*(raw(data[g,1]['cold'],'wD'+str(r))-raw(data[g,0]['cold'],'wD'+str(r))) for g,r in banks]
for name in ('H11','A','B','I'):
    v=seedv[-1] if name=='H11' else lin(seedv,contrasts[name])
    boot=v[idx].mean(1); same(boot,H[1,1]['wD'][1:] if name=='H11' else routes[name,'wD'][1:])
    i=row('paired dispersion '+name+' ')
    for key,s in (('seed SD pp',v.std()),('SE pp',v.std()/math.sqrt(N)),('bootstrap SE pp',boot.std())):
        check(i,key,s,False,'',field=key+' ')

# Candidate mass, conditional and unconditional measures, composition changes.
for g in both:
    on=[]
    for h in both:
        i=row(f'G {g} h {h} repeat mass ')
        for u in ('repeat','first'):
            t=E[g,h,u]; check(i,u,100*raw(t,'mass'),True,'',field=u+' mass % ')
            for r in both:
                for mode in ('conditional','contribution'):
                    checkeq(row(f'G{g}R{r} h={h} {u} {mode} '),byread(t,r,mode=='conditional'))
            z=switches(t); checkeq(row(f'G{g} h={h} {u} R1-R0 conditional '),z,'+')
            if u=='first': same(z['Cnum'],0.)
        move=switches(E[g,h,'cold']); on.append(move)
        checkeq(row(f'G{g} h={h} R1-R0 '),move,'+')
    status[g]=diff(on[1],on[0]); checkeq(row(f'G{g} READER effect on H '),status[g],'+')
    for u in ('repeat','first'):
        v=E[g,1,u]-E[g,0,u]; z=switches(v,False)
        checkeq(row(f'G{g} READER H contribution {u} '),z,'+')
    for r,k in itertools.product(both,primary):
        i=row(f'MIDPOINT G{g}R{r} {k} ')
        p=[raw(E[g,h,'repeat'],'mass') for h in both]
        rep=[stats[g,r,h,'repeat'][k] for h in both]; new=[stats[g,r,h,'first'][k] for h in both]
        composition=(p[1]-p[0])*(sum(rep)-sum(new))/2
        wr=(rep[1]-rep[0])*sum(p)/2; wf=(new[1]-new[0])*(1-sum(p)/2)
        same(wr+wf+composition,H[g,r][k])
        for tag,x in [('mix',composition),('within-repeat',wr),('within-first',wf)]: check(i,tag,x,True,field=tag+' ')

signs=[]
for g in both:
    for (label,kind),(mass,ns,cells) in matched[g].items():
        id=f'G{g} {label} {kind}'; i=row(f'MATCH {id} ')
        check(i,'common',100*mass,False,'',field='minimum overlap % '); assert ref[i].endswith('positive strata '+str(ns))
        sm={}; reads={}
        for (h,u),v in cells.items():
            name=['first','repeat'][u]; line=f'{id} h={h} {name} '
            sm[h,u]=switches(v); checkeq(row(line+'R1-R0 '),sm[h,u],'+')
            if label=='pool':
                for r in both:
                    reads[h,u,r]=byread(v,r); checkeq(row(line+f'R{r} '),reads[h,u,r])
        if kind in ('joint','ess5'):
            for h in both:
                delta=diff(sm[h,1],sm[h,0]); checkeq(row(f'MATCHED repeat-first reader {id} h={h} '),delta,'+')
                if g and h:
                    passes=bool(delta['dwD']>0 and delta['dhC']<0 and mass>=.01)
                    if kind=='joint': signs.append(passes)
                    else: assert passes
        if label=='pool':
            for u in sorted(set(u for _,u in cells)):
                name=['first','repeat'][u]
                checkeq(row(f'MATCHED reader H {id} {name} '),diff(sm[1,u],sm[0,u]),'+')
                for r in both: checkeq(row(f'MATCHED H {id} R{r} {name} '),diff(reads[1,u,r],reads[0,u,r]),'+')

# Gates. The registered vote uses the paired marginal intervals, not a
# difference between separate interval endpoints. Preserve the failed vote.
info=[('H11',H[1,1]['wD'],476),('emissions',diag[1,1]['hD'],476),('A',routes['A','wD'],477),('B',routes['B','wD'],477),('B on C',routes['B','hC'],478),('phiC - B/2',status[1]['phiC']-.5*routes['B','wD'],478),('temperature',order[1,1,'wD']['tempInteraction'],479)]
a,b,c,d,e,f,z=[check(i,k,v,True,field='') for k,v,i in info]
assert len(signs)==3
passed=[a[1]>12 and b[1]>-.06 and b[2]<.06,c[1]>3 and d[1]>3,e[2]<-.10 and d[1]>3 and f[1]>0 and all(signs),z[1]>0]
for j,x in enumerate(passed): assert ref[476+j].endswith(str(x))
assert -3<=c[1]<=c[2]<=3 and d[1]>3
vote='SUPPORTED' if all(passed) else 'REFUTED' if not any(passed) else 'PARTIALLY SUPPORTED'
ratio=f'{sum(passed)}/{len(passed)}'; assert ref[481]==f'VERDICT D115 {vote} {ratio}'
assert all(i in checks for i in range(96,474) if re.search(r'(?<![.0-9])[-+]?\d+\.\d{4}(?![0-9])',ref[i]))
for i in sorted(checks):
    reported=re.findall(r'(?<![.0-9])[-+]?\d+\.\d{4}(?![0-9])',ref[i])
    assert Counter(reported)==Counter(s for vals in checks[i].values() for s in vals),(i,reported,checks[i])
    note('source:'+str(i),*['%s=%s'%(k,v[0]+(' ['+', '.join(v[1:])+']' if len(v)>1 else '')) for k,v in checks[i].items()])
note('All printed 4-place statistics in the results section, including endpoints, checked from labeled fields:',sum(len(v) for dct in checks.values() for v in dct.values()),'in',len(checks),'rows.')
note('Gates P1..P4',passed,'A negligible, B material:',vote,ratio)
note('Guard values: +/-0.06, >12 pp, >3 pp, <-0.10 nat; phiC-B/2 >0, mass >=0.01, Kish >=5; D close threshold 0.10. Temperature order interaction >0.')

# Hand-keyed claim -> source field references in the order of appearance.
# Nonmeasurements (ID, design, cutoff, etc.) verified as metadata separately.
refs={}
def at(n,key):
    assert key in checks[n],(n,key)
    return [(s,n,key) for s in checks[n][key]]
def val(n,key):return at(n,key)[:1]
def const(s,n,k): return [(s,n,k)]
ID=const('115',1,'D115'); voteid=const(ratio,481,'decision')
refs[2]=const('1',1,'EIM-1 tag (identifier not a result)'); refs[4]=ID; refs[8]=voteid
refs[12]=const(str(N),1,'paired seeds')+const('80',1,'length')+const('0.85',1,'warm')+const('0.50',1,'cold')*2+const('95',90,'percentile level')+const(str(B),90,'resamples')
for ln,v,w,key in [(18,97,101,'H11'),(19,120,124,'H10'),(20,143,147,'H01'),(21,164,168,'H00')]: refs[ln]=val(v,'wD')+val(w,'wD')+at(186,key)
refs[23]=const('3',477,'route bar')+at(187,'B')+at(187,'A')+const('3',477,'equivalence band')+val(187,'B0')+at(187,'I')
def pairs(x,y,names): return [val(i,k)[0] for k in names for i in (x,y)]
refs[25]=pairs(99,103,['wD','hD'])+at(105,'hD')+const('0.06',476,'cost band')+pairs(99,103,['winCost'])+[val(112,k)[0] for k in ('choiceW','Hcold','total')]
for ln,p in [(29,'w'),(30,'h'),(31,'m')]: refs[ln]=pairs(97,101,[p+t for t in 'DCS'])
refs[33]=pairs(97,101,['hDC','hDS'])+const('0.10',95,'close bar')+val(118,'close')+at(192,'H01')
refs[35]=val(227,'repeat')+val(238,'repeat')+pairs(228,239,['wD'])+pairs(233,244,['wD'])+[val(249,k)[0] for k in ('mix','within-repeat','within-first')]
refs[37]=val(322,'common')
refs[41]=pairs(340,337,['wD']); refs[42]=pairs(341,338,['wD'])
refs[43]=pairs(335,332,['dwD']); refs[44]=pairs(335,332,['dhC'])
refs[46]=const('5',321,'ESS requirement')+val(364,'common')+[val(i,'wD')[0] for i in (371,372,447)]
# Gross transitions are positive rates, not signed effects; the prose omits the +.
gross=pairs(268,269,['CD','DC']); assert all(s[0]=='+' for s,_,_ in gross)
refs[48]=pairs(271,272,['dwD'])+[(s[1:],i,k) for s,i,k in gross]+val(270,'Cnum')+val(270,'Cnorm')+at(270,'dhC')
refs[50]=[val(270,k)[0] for k in ('phiC','phiD','phiS')]+at(478,'phiC - B/2')+at(205,'B')
refs[52]=[val(109,k)[0] for k in ('choiceW','Hcold','Hwarm','choiceC','total')]+at(109,'tempInteraction')
index={1:ID+voteid+val(186,'H11')+val(187,'B')+val(187,'A')+at(105,'hD')+val(109,'tempInteraction')}
follow={4:ID,8:ID+val(270,'dhC')+val(270,'Cnum')}
brief=(root/'brief.md').read_text()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D115')
assert re.findall(r'^## (.+)$',brief,re.M)==['Verified','What it means','Open questions']
assert len((root/'index_line.txt').read_text().splitlines())==1
items=json.loads((root/'followups.json').read_text()); assert 0<len(items)<=2 and all(set(a)=={'title','goal'} and all(isinstance(v,str) and v for v in a.values()) for a in items)
output=['file\tline\tnumber\tstudy_output_line\tfield']; pattern=r'[+-]?\d+(?:\.\d+)?(?:/\d+)?'
for name,mapping in [('brief.md',refs),('index_line.txt',index),('followups.json',follow)]:
    n=0; lines=(root/name).read_text().splitlines()
    for i,line in enumerate(lines,1):
        nums=re.findall(pattern,line); claim=mapping.get(i,[])
        assert nums==[token for token,_,_ in claim],(name,i,nums,claim)
        for token,j,key in claim:
            assert token in ref[j],(name,i,token,j,key)
            output.append(f'{name}\t{i}\t{token}\t{j}\t{key}'); n+=1
        if claim: note(name+':'+str(i),*nums)
    note(name,'numeric mentions, including identifiers:',n,'all mapped and greppable')
Path('numeric_map.tsv').write_text('\n'.join(output)+'\n')
note('Original files and weights unchanged. Matched support and signs',signs,'Kish sensitivity PASS. Numeric audit PASS.')
Path('output.txt').write_text(base+out.getvalue())
print('\n'.join(out.getvalue().splitlines()[-33:]))
