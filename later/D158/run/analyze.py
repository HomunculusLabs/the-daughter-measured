"""D158: run via dpy analyze.py (runs generate.py in-process if no local receipt).
Trial lines: [source row, tilde offset, class masses (I O A B), four arms].
Each arm: [free string, natural C2 first p(P|word) or 0, forced scaffold including three
sampled non-person C2 words, (short p, four forced conditional p's), opening draw's raw writing p].
"""
import sys
sys.dont_write_bytecode=True
from generate import (Path,torch,json,os,statistics,math,ARMS,N,DT,I,P,BLOCK,SEP,LIMIT,SEED,PLAN,PIN,
                      readgz,manifest,SHA,main as generate)
import itertools
from collections import Counter,defaultdict
DRAWS=2000;BOOT=15827200;ADJ=.05/3
ENDPOINTS=['total','openRB','forced4open']
lines=[]
def out(*x):lines.append(' '.join(map(str,x)))

def parse(s):
    # Do not look for a person in a different stanza or beyond the second clause.
    c=['',''];i=0;status='capBefore'
    for at,w in enumerate(s):
        if w==' ':continue
        if w=='~' or w in SEP:
            if i==1 and c[1]:
                status='finished';assert at==len(s)-1;break
            if w=='~':
                status='ended';assert at==len(s)-1;break
            if c[0]:i=1
        else:
            assert w!='＊';c[i]+=w
    else:
        if c[1]:status='capInside'
    first,second=c
    assert (status in ('capInside','finished'))==bool(second)
    hit1=any(ch in P for ch in first)
    hit=next((k for k,ch in enumerate(second,1) if ch in P),0)
    return first,second,hit1,hit,status

def tally(s,pos):
    a,b,h1,k,status=parse(s);h=(k>0);fin=(status=='finished'); reach=bool(b)
    cap=(status in ('capInside','capBefore'));elig=fin and not h1
    v=dict(n=1,total=h,openAll=k==1,lateAll=k>=2,tailAll=k>6,reach=reach,finished=fin,ended=status=='ended',capBefore=status=='capBefore',capInside=status=='capInside',capHit=cap and h,unknown=cap and not h,firstP=h1,firstN=len(a),secondN=len(b),secondFinishedN=len(b)*fin,elig=elig,eligHit=elig and h,finHit=fin and h,reachFirstP=reach and h1,finFirstPHit=fin and h1 and h,firstPtotal=h1 and h,firstPended=h1 and status=='ended',firstPcap=h1 and cap,finFirstP=h1 and fin,personCount=sum(w in P for w in b))
    v.update({f'{tag}{j}':0 for tag in ['risk','pers','stop','cut','more'] for j in range(1,7)})
    # Risk after j nonperson words. An opportunity is spent on a word, the first break, or administrative censoring.
    for j in range(1,len(b)+1):
        if k and k<=j:break
        group=min(6,j)
        if j==len(b):event='stop' if fin else 'cut'
        else:event='pers' if k==j+1 else 'more'
        v[f'risk{group}']+=1;v[f'{event}{group}']+=1
    short=s[:80-pos];a2,b2,h12,k2,status2=parse(short);f2=status2=='finished';e2=f2 and not h12
    v.update(zeroRoom=not short,shortTotal=k2>0,shortReach=bool(b2),shortFin=f2,shortFinHit=f2 and k2>0,shortElig=e2,shortEligHit=e2 and k2>0,shortCens=status2.startswith('cap'),shortCensHit=status2.startswith('cap') and k2>0)
    return v

def handcheck():
    assert parse('月。你')==('月','你',False,1,'capInside')
    assert parse('雨你。\n  ，~')==('雨你','',True,0,'ended')
    assert parse('風雪~')==('風雪','',False,0,'ended')
    assert parse('夜我， 。\n雲 君！')==('夜我','雲君',True,2,'finished')
    assert parse('月。風  雨~')==('月','風雨',False,0,'finished')
    assert parse('')==('','',False,0,'capBefore')
    v=tally('月我， ？！風 君花。',77)
    assert v['risk1']==v['pers1']==v['total']==v['finished']==1 and not (v['risk2'] or v['elig'] or v['shortReach'])
    v=tally('夜。風飛落葉雪雨春夏',80)
    assert v['risk6']==3 and v['more6']==2 and v['cut6']==v['unknown']==v['zeroRoom']==1
    v=tally('花。風雨。',75);assert v['more1']==v['stop2']==v['elig']==v['shortElig']==1
    out('Hand checks PASS: empty units, spaces, ~, person both clauses, cap before/inside, late/stop hazards, zero room.')

def counts(texts,records):
    assert len(texts)==N
    expected={(i,p) for i,t in enumerate(texts) for p,w in enumerate(t) if w=='~'}
    assert len(records)==len(expected) and expected=={(i,pos) for i,pos,_,_ in records}
    names=None;tables=[];ids=[];internal=[];opens=[Counter() for _ in ARMS];frequencies=defaultdict(int)
    for i,pos,masses,arms in records:
        assert len(arms)==4 and abs(masses[2]+masses[3]-masses[1])<1e-12
        assert arms[2][0][0]!=arms[3][0][0]
        quartet=[]
        for j,(text,rb,probe,h,p0) in enumerate(arms):
            assert 0<len(text)<=LIMIT and text[0] not in P+BLOCK and (text[0] in I)==(j==0)
            assert 0<p0<=masses[j] and (len(text)==LIMIT or text[-1] in SEP+'~')
            assert probe[0]==text[0] and len(probe)==8 and probe[4]=='。'
            assert not set(probe[:4]+probe[5:]).intersection(BLOCK+P)
            assert all(0<x<1 for x in h) and len(h)==5
            v=tally(text,pos)
            assert not (v['capInside'] or v['capBefore']) or len(text)==LIMIT
            assert (0<rb<1)==v['reach']
            v.update(rb=rb,fshort=h[0],fopen=h[1],fby4=1-math.prod(1-x for x in h[1:]),classMass=masses[j],openerProb=p0,openerNLL=-math.log(p0))
            if names is None:names=list(v)
            assert list(v)==names
            quartet.append(list(v.values()));opens[j][text[0]]+=1
            if j==0:frequencies[pos]+=1
        tables.append(quartet);ids.append(i);internal.append(pos>0)
    data=torch.tensor(tables,dtype=DT);ids=torch.tensor(ids);internal=torch.tensor(internal)
    out('Prefix accounting PASS: all ~ in stock source, each once,',len(records),'starts per arm;',len(records)*4,'trials total;',int(internal.sum()),'internal;',frequencies[80],'at last source position.')
    out('Per-prefix split: O sorted by local probability; 1 fair allocation per adjacent pair; independent terminal coin if odd; A/B disjoint tested.')
    for j,arm in enumerate(ARMS):out('draws',arm,'unique',len(opens[j]),'top',*['%s:%s'%c for c in opens[j].most_common(10)])
    # All plots/intervals use the same paired poem bootstrap. Repeated bare pages still have new independent branch draws.
    assert data.shape==(len(records),4,len(names))
    g=torch.Generator().manual_seed(BOOT)
    samples=torch.randint(N,(DRAWS,N),generator=g)
    weights=torch.zeros((DRAWS+1,N),dtype=DT);weights[0]=1
    weights[1:].scatter_add_(1,samples,torch.ones_like(samples,dtype=DT));del samples
    def clusters(y):
        x=torch.zeros(N,4,len(names),dtype=DT);x.index_add_(0,ids,y)
        return (weights@x.flatten(1)).reshape(DRAWS+1,4,len(names))
    full=clusters(data);sub=clusters(data*internal[:,None,None]);init=full-sub
    for group,mat in [('all',full),('internal',sub),('prompt',init)]:
        yield group,[dict(zip(names,arm.T)) for arm in mat.unbind(1)]

def ci(x,alpha=.05,scale=100.,prec=3):
    y=x*scale
    a,b=torch.quantile(y[1:],torch.tensor([alpha/2,1-alpha/2],dtype=DT)).tolist()
    return f'{float(y[0]):+.{prec}f} [{a:+.{prec}f}, {b:+.{prec}f}]'

def view(v):
    n=v['n'];r=v['reach'];f=v['finished'];a=v['firstP'];un=v['unknown']
    o={key:v[key]/n for key in ['total','reach','openAll','lateAll','tailAll','ended','finished','capBefore','capInside','capHit','firstP','elig','unknown','firstPtotal','eligHit','zeroRoom','shortTotal','shortReach','shortFin','shortElig','shortCens','shortCensHit','classMass','openerProb']}
    o.update(openRB=v['rb']/r,openDraw=v['openAll']/r,anyGivenReach=v['total']/r,laterGivenStartNoP=v['lateAll']/(r-v['openAll']),hitGivenFinish=v['finHit']/f,hitGivenEligible=v['eligHit']/v['elig'],hitGivenFinishAlready=v['finFirstPHit']/v['finFirstP'],hitGivenFirstP=v['firstPtotal']/a,hitGivenNoFirstP=(v['total']-v['firstPtotal'])/(n-a),reachGivenFirstP=v['reachFirstP']/a,reachGivenNoFirstP=(r-v['reachFirstP'])/(n-a),upper=(v['total']+un)/n,firstN=v['firstN']/n,secondN=v['secondN']/r,secondNfin=v['secondFinishedN']/f,personCount=v['personCount']/n,personPerWord=v['personCount']/v['secondN'],forced1open=v['fshort']/n,forced4open=v['fopen']/n,forced4by4=v['fby4']/n,shortHitFin=v['shortFinHit']/v['shortFin'],shortHitEligible=v['shortEligHit']/v['shortElig'],openerNLL=v['openerNLL']/n)
    assert torch.equal(r+v['capBefore']+v['ended'],n) and torch.equal(r,f+v['capInside'])
    assert torch.equal(v['capBefore']+v['capInside'],un+v['capHit'])
    assert torch.equal(v['firstP'],v['firstPcap']+v['firstPended']+v['finFirstP']) and torch.equal(v['elig']+v['finFirstP'],f)
    assert torch.equal(v['total'],v['openAll']+v['lateAll']) and torch.equal(v['total'],v['finHit']+v['capHit'])
    assert torch.equal(v['lateAll'],sum(v[f'pers{k}'] for k in range(1,7)))
    assert torch.equal(v['risk1'],v['reach']-v['openAll'])
    for j in range(1,8):
        def field(label):return v[label+str(j)] if j<7 else sum(v[label+str(k)] for k in range(1,7))
        risk,p,b,c,q=map(field,('risk','pers','stop','cut','more'));assert torch.equal(risk,p+b+c+q)
        if j<6:assert (risk>0).all() and ((p+q)>0).all()
        for label,val in [('hazP',p/risk),('hazStop',b/risk),('hazCut',c/risk),('cont',(p+q)/risk),('condP',p/(p+q))]:o[label+str(j)]=val
    return o

def report_line(key,x,y,alpha=.05,scaled=True):
    a,b=x[key],y[key];k=100 if scaled else 1
    out(f'{key:25s}',f'{a[0]*k:8.3f} {b[0]*k:8.3f}',ci(a-b,alpha,k))

def decide(x,y,u,v):
    wins=reverse=0;flag=[]
    z=statistics.NormalDist().inv_cdf(1-ADJ/2)+statistics.NormalDist().inv_cdf(.80)
    for key in ENDPOINTS:
        diff=x[key]-y[key];pla=u[key]-v[key];did=diff-pla
        def outcome(d):
            if float(torch.quantile(d[1:],1-ADJ/2))<0:return 'negative'
            if float(torch.quantile(d[1:],ADJ/2))>0:return 'positive'
            return 'undecided'
        win=outcome(diff);pc=outcome(pla);di=outcome(did);wins+=win=='negative';reverse+=win=='positive'
        if pc!='undecided':flag.append(key)
        out('PRIMARY',key,'I %.3f%% O %.3f%%'%(100*x[key][0],100*y[key][0]),'I-O pp',ci(diff,ADJ),win,'RR %.4f'%(x[key][0]/y[key][0]),'bootstrap SE %.3f pp estimated 80%% MDE %.3f pp'%(100*diff[1:].std(),100*z*diff[1:].std()))
        out('PLACEBO',key,'A %.3f%% B %.3f%%'%(100*u[key][0],100*v[key][0]),'A-B pp',ci(pla,ADJ),pc,'difference-in-differences',ci(did,ADJ),di)
    vote=('SUPPORTED' if wins==3 else 'PARTIAL' if wins else 'REFUTED' if reverse else 'NO CLEAR DEFICIT')
    out('Registered verdict',vote,f'{wins}/3','reversed',reverse,'placebo flags',flag or 'none')

def decomp(x,y):
    def hit(mask):
        r,f,c,h=[x if mask&(1<<j) else y for j in range(4)]
        cum=r['reach']*f['openDraw'];surv=r['reach']-cum
        for i in range(1,6):
            nextw=surv*c['cont'+str(i)];p=nextw*h['condP'+str(i)]
            cum=cum+p;surv=nextw-p
        return cum
    d={z:hit(z) for z in range(16)};names=['reach','first drawn','later continuation','later person|word'];terms=[0]*4
    for order in itertools.permutations(range(4)):
        mask=0
        for k in order:
            new=mask|(1<<k);terms[k]=terms[k]+(d[new]-d[mask])/24.;mask=new
    terms.append(x['tailAll']-y['tailAll']);names.append('beyond word six')
    assert (sum(terms)-(x['total']-y['total'])).abs().max()<1e-12
    assert (d[0]+y['tailAll']-y['total']).abs().max()<1e-12 and (d[15]+x['tailAll']-x['total']).abs().max()<1e-12
    for k,t in zip(names,terms):out('Shapley (pp)',k,ci(t))
    out('accounting: opening and later lexical',ci(terms[1]+terms[3]),'reach and continuation',ci(terms[0]+terms[2]),'sum incl tail',ci(sum(terms)))

def report(group,data):
    x,y,u,v=map(view,data)
    out('\nGROUP',group,'all-trial denominators per arm',int(data[0]['n'][0]))
    if group=='all':decide(x,y,u,v)
    out('Exact ledger: n total openAll lateAll tailAll reach finished ended capBefore capInside capHit unknown firstP firstPtotal firstPended firstPcap finFirstP elig eligHit finHit firstN secondN personCount')
    for k,t in zip(ARMS,data):
        out(k,*[int(t[a][0]) for a in 'n total openAll lateAll tailAll reach finished ended capBefore capInside capHit unknown firstP firstPtotal firstPended firstPcap finFirstP elig eligHit finHit firstN secondN personCount'.split()])
        out(k,'recut ledger: zeroRoom shortTotal shortReach shortCens shortCensHit shortFin shortFinHit shortElig shortEligHit',*[int(t[a][0]) for a in 'zeroRoom shortTotal shortReach shortCens shortCensHit shortFin shortFinHit shortElig shortEligHit'.split()])
    out('I vs O, descriptive: rates in %, differences in pp and 95% pointwise intervals')
    for k in ['total','openAll','lateAll','tailAll','reach','ended','capBefore','capInside','capHit','unknown','upper','finished','firstP','firstPtotal','elig','eligHit','openDraw','openRB','anyGivenReach','laterGivenStartNoP','hitGivenFinish','hitGivenEligible','hitGivenFinishAlready','hitGivenFirstP','hitGivenNoFirstP','reachGivenFirstP','reachGivenNoFirstP','personPerWord','forced1open','forced4open','forced4by4','zeroRoom','shortTotal','shortReach','shortCens','shortCensHit','shortFin','shortElig','shortHitFin','shortHitEligible','openerProb','classMass']:
        report_line(k,x,y)
    out('Worst-case interval for observed sample eventual I-O (assign all unresolved adversarially) [%.3f, %.3f] pp'%(100*(x['total'][0]-y['upper'][0]),100*(x['upper'][0]-y['total'][0])))
    out('Sampling uncertainty for bounds separately',ci(x['total']-y['upper']),ci(x['upper']-y['total']))
    out('Count means: first clause per trial, second per reached / per finished, person count C2 per trial; opener surprise nats')
    for k in ['firstN','secondN','secondNfin','personCount','openerNLL']:report_line(k,x,y,scaled=False)
    for key in ['total','anyGivenReach','hitGivenFinish','hitGivenEligible','shortHitEligible']:
        out('RR',key,ci(x[key]/y[key],scale=1,prec=4))
    for before,after in [('total','anyGivenReach'),('anyGivenReach','hitGivenFinish'),('hitGivenFinish','hitGivenEligible'),('total','hitGivenEligible'),('shortHitFin','shortHitEligible')]:
        out('change in I-O (pp) restricting',before,'to',after,ci((x[after]-y[after])-(x[before]-y[before])))
    if group=='all':
        out('A vs B placebo diagnostic, %, pp')
        for k in ['total','reach','firstP','openDraw','openRB','forced1open','forced4open','forced4by4','openerProb','classMass','hitGivenEligible']:report_line(k,u,v)
        report_line('openerNLL',u,v,scaled=False)
        out('Natural C2 risk after k person-free words: raw counts and % per at-risk decision, conditional person % per word. k=6+ pooled, all=all k pooled.')
        for j in range(1,8):
            label=str(j) if j<6 else '6+' if j==6 else 'all'
            for z,t,o in zip('IO',data[:2],[x,y]):
                def field(k):return int(t[k+str(j)][0] if j<7 else sum(t[k+str(i)][0] for i in range(1,7)))
                out('risk',label,z,'at risk / person / stop / cap / other',*[field(k) for k in ('risk','pers','stop','cut','more')],'; rates person stop cap P|word',*['%.3f'%(100*o[k+str(j)][0]) for k in ('hazP','hazStop','hazCut','condP')])
            for k in ('hazP','hazStop','hazCut','condP'):report_line(k+str(j),x,y)
    out('Accounting through 6 words plus observed later first hits: average over 24 orders, no mediation assumption.')
    decomp(x,y)

def main():
    if not Path('receipt.json').exists():generate()
    rec=json.loads(Path('receipt.json').read_text()); assert manifest()==rec['code']
    for p,s in rec['files'].items():assert SHA(p)==s
    torch.set_num_threads(1);out(Path('generation.log').read_text().strip())
    out('D158 analysis CPU threads',torch.get_num_threads(),'nice',os.nice(0),'analyze.py sha256',SHA(__file__))
    out('verified local receipt',rec['files']);out('Primary family: 3 predictions, paired cluster percentile 98.333% intervals (Bonferroni), bootstrap whole source poems',DRAWS,'seed',BOOT)
    handcheck()
    for group,data in counts(readgz('poems.jsonl.gz'),readgz('trials.jsonl.gz')):report(group,data)
    assert manifest()==rec['code']
    out('PASS partitions, risk sets, by-cap hit identities and Shapley reconstruction in every bootstrap replicate and group.')
    out('Post weights sha256',SHA(Path(os.path.expanduser('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'))),'prereg sha256',SHA('PREREG.md'))
    Path('output.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
    for text in lines:
        if text.startswith(('PRIMARY','PLACEBO','Registered','PASS','Post weights')):print(text,flush=True)

if __name__=='__main__':main()
