"""D158-v reanalysis: no imports or execution of D158's scripts. Run after replay.py."""
import sys
sys.dont_write_bytecode=True
from replay import R,ROOT,OUT,D,H,guards,readbank,log,I,P,BREAK,EX,N,F,torch
import math,collections,re,json,statistics,itertools
from collections import Counter
from statistics import NormalDist

arms='IOAB'
ledger='n total openAll lateAll tailAll reach finished ended capBefore capInside capHit unknown firstP firstPtotal firstPended firstPcap finFirstP elig eligHit finHit firstN secondN personCount'.split()
recut='zeroRoom shortTotal shortReach shortCens shortCensHit shortFin shortFinHit shortElig shortEligHit'.split()
measures='reachFirstP markerProb dose1 dose4 doseBy4 classMass openerProb openerNLL completedWords'.split()
keys=ledger+recut+measures+[f'{x}{k}' for x in 'pscu' for k in range(1,7)]
part=re.compile('[^。，？！~\n]+'); person=re.compile('['+P+']')

def split(s):
    # Any nonempty run of word characters between punctuation (ignoring spaces).
    z=s.replace(' ',''); spans=list(part.finditer(z));assert len(spans)<=2 and '~' not in z[:-1]
    a=spans[0].group() if spans else '';b=spans[1].group() if len(spans)>1 else ''
    complete=bool(b) and spans[1].end()!=len(z)
    if complete:assert spans[1].end()==len(z)-1
    ended=not b and z.endswith('~');cens=not (complete or ended)
    w=person.search(b);return a,b,bool(person.search(a)),1+w.start() if w else 0,complete,ended,cens

def encode(arm,j,mass):
    s,q,scaff,z,score=arm
    assert 0<len(s)<=40 and s[0] not in EX+P and '＊' not in s
    assert len(scaff)==8 and scaff[0]==s[0] and scaff[4]=='。' and set(scaff[:4]+scaff[5:]).isdisjoint(EX+P)
    assert 0<score<=mass<=1 and len(z)==5 and all(0<v<1 for v in z)
    a,b,h1,k,f,e,c=split(s);reach=bool(b); hit=bool(k); sel=f and not h1
    assert a and (len(s)==40 or not c) and ((reach and 0<q<1) or (not reach and q==0))
    vals=[1,hit,k==1,k>1,k>6,reach,f,e,c and not b,c and reach,c and hit,c and not hit,h1,h1 and hit,e and h1,c and h1,f and h1,sel,sel and hit,f and hit,len(a),len(b),len(person.findall(b))]
    sub=s[:80-j];_,v,u,loc,done,_,censor=split(sub)
    vals.extend([not sub,bool(loc),bool(v),censor,censor and bool(loc),done,done and bool(loc),done and not u,done and not u and bool(loc)])
    # Conditional four-slot risk via backwards recursion: hit now OR miss then later hit.
    pr=0.
    for x in z[:0:-1]:pr=x+(1-x)*pr
    vals.extend([reach and h1,q,z[0],z[1],pr,mass,score,-math.log(score),len(b) if f else 0])
    # Each prefix of b still person-free gives exactly one next-step event.
    hazards=[0]*24
    for step,word in enumerate(b):
        if word in P:break
        event=(0 if b[step+1] in P else 3) if step+1<len(b) else (1 if f else 2)
        hazards[event*6+min(5,step)]+=1
    assert sum(hazards[:6])==(k>1)
    return vals+hazards

def recode():
    poems=readbank(R/'poems.jsonl.gz');trials=readbank(R/'trials.jsonl.gz')
    starts={(i,k) for i,p in enumerate(poems) for k,c in enumerate(p) if c=='~'}
    assert len(starts)==len(trials)
    byarm=[Counter() for _ in arms];cells=[[],[]];idx=[[],[]]
    for i,k,masses,branches in trials:
        starts.remove((i,k)); assert len(branches)==4 and len(masses)==4 and abs(masses[1]-sum(masses[2:]))<1e-12
        assert branches[2][0][0]!=branches[3][0][0]
        v=[]
        for a,trial in enumerate(branches):
            w=trial[0][0];byarm[a][w]+=1;assert (a==0)==(w in I)
            v.append(encode(trial,k,masses[a]))
        group=int(k!=0);cells[group].append(v);idx[group].append(i)
    assert not starts
    for arm,draws in zip(arms,byarm):
        txt=f'draws {arm} unique {len(draws)} top '+' '.join(f'{c}:{n}' for c,n in draws.most_common(10))
        assert txt in OUT;log(txt)
    s=[]
    for entries,source in zip(cells,idx):
        rows=torch.tensor(entries,dtype=F)
        # Pool sites within source poems. Keep separate matrices for prompt and internal sites.
        pooled=torch.zeros(N,4,len(keys),dtype=F)
        for row,sourceid in zip(rows,source):pooled[sourceid]+=row
        s.append(pooled)
    log('Reparsed all',len(trials),'starts,',len(trials)*4,'branches;',*[len(z) for z in cells],'bare and internal. PASS')
    return {'all':s[0]+s[1],'internal':s[1],'prompt':s[0]}

def project(cols):
    d=dict(zip(keys,cols.unbind(-1)));r=d['reach'];n=d['n'];f=d['finished'];a=d['firstP']
    assert torch.equal(d['ended']+d['capBefore']+r,n) and torch.equal(f+d['capInside'],r)
    assert torch.equal(d['total'],d['openAll']+d['lateAll']) and torch.equal(d['unknown']+d['capHit'],d['capBefore']+d['capInside'])
    assert torch.equal(d['lateAll'],sum(d['p'+str(k)] for k in range(1,7)))
    rates={s:d[s]/n for s in ledger+recut+measures}
    rates.update(openDraw=d['openAll']/r, openRB=d['markerProb']/r, anyGivenReach=d['total']/r,
        laterGivenStartNoP=d['lateAll']/(r-d['openAll']),hitGivenFinish=d['finHit']/f,
        hitGivenEligible=d['eligHit']/d['elig'], hitGivenFinishAlready=(d['finHit']-d['eligHit'])/d['finFirstP'],
        hitGivenFirstP=d['firstPtotal']/a,hitGivenNoFirstP=(d['total']-d['firstPtotal'])/(n-a),
        reachGivenFirstP=d['reachFirstP']/a,reachGivenNoFirstP=(r-d['reachFirstP'])/(n-a),
        upper=(d['total']+d['unknown'])/n,secondN=d['secondN']/r,personPerWord=d['personCount']/d['secondN'],
        forced1open=d['dose1']/n,forced4open=d['dose4']/n,forced4by4=d['doseBy4']/n,
        shortHitFin=d['shortFinHit']/d['shortFin'],shortHitEligible=d['shortEligHit']/d['shortElig'])
    rates['secondNfin']=d['completedWords']/f
    for k in range(1,8):
        p,s,c,u=[d[x+str(k)] if k<7 else sum(d[x+str(z)] for z in range(1,7)) for x in 'pscu']
        rsk=p+s+c+u
        if k==1:assert torch.equal(rsk,r-d['openAll'])
        if 2<=k<=5:assert torch.equal(rsk,d['u'+str(k-1)])
        if k==6:assert torch.equal(p+s+c,d['u5'])
        for z,t in [('hazP',p/rsk),('hazStop',s/rsk),('hazCut',c/rsk),('condP',p/(p+u)),('continue',(p+u)/rsk)]:rates[z+str(k)]=t
    return rates,d

def ci(t,adj=False,scale=100,dec=3):
    y=(t*scale).tolist();base=y.pop(0);y.sort();assert len(y)==2000
    def pct(p):
        pos=(len(y)-1)*p;a=int(pos);return y[a]+(y[a+1]-y[a])*(pos-a)
    a=.025/(3 if adj else 1)
    return f'{base:+.{dec}f} [{pct(a):+.{dec}f}, {pct(1-a):+.{dec}f}]'

def decision(full,raw):
    outcomes=[];z=NormalDist().inv_cdf(1-.025/3)+NormalDist().inv_cdf(.8)
    log('Bonferroni 98.333% and pointwise 95% paired by source; 2000 resamples seed 15827200. Cluster linearization cross-check:')
    for name,top,base in [('total','total','n'),('openRB','markerProb','reach'),('forced4open','dose4','n')]:
        x,y,a,b=full[name].T; diff=x-y;placebo=a-b;adjust=diff-placebo
        def direction(col):
            v=sorted(col[1:].tolist());return 'negative' if v[-17]<0 and v[-18]<0 else 'positive' if v[16]>0 and v[17]>0 else 'undecided'
        se=statistics.stdev(diff[1:].tolist())
        t=raw[:,:,keys.index(top)];bot=raw[:,:,keys.index(base)]
        deriv=(t-bot*full[name][0])/bot.mean(0);linear=(deriv[:,0]-deriv[:,1]).std()/math.sqrt(N)
        line=f'PRIMARY {name} I {x[0]:.3%} O {y[0]:.3%} I-O pp {ci(diff,True)} {direction(diff)} RR {x[0]/y[0]:.4f} bootstrap SE {se*100:.3f} pp estimated 80% MDE {se*z*100:.3f} pp'
        pline=f'PLACEBO {name} A {a[0]:.3%} B {b[0]:.3%} A-B pp {ci(placebo,True)} {direction(placebo)} difference-in-differences {ci(adjust,True)} {direction(adjust)}'
        assert line in OUT and pline in OUT,(line,pline)
        log(line);log(pline);log('analytic cluster SE pp',round(100*linear.item(),5))
        assert direction(placebo)=='undecided' and direction(adjust)==direction(diff)
        outcomes.append(direction(diff))
    assert outcomes==['negative','negative','positive']
    text=f"Registered verdict PARTIAL {outcomes.count('negative')}/3 reversed {outcomes.count('positive')} placebo flags none"
    assert text in OUT;log(text)

def decompose(f):
    # Build cumulative first-hit probabilities backwards from word six. Shapley via
    # subset weights (independent of permutation loop in D158).
    vals={}
    for bits in itertools.product([0,1],repeat=4):
        a,b,c,d=[1-j for j in bits];v=0
        for k in range(5,0,-1):
            hit=f['condP'+str(k)][:,d];v=f['continue'+str(k)][:,c]*(hit+(1-hit)*v)
        first=f['openDraw'][:,b];vals[bits]=f['reach'][:,a]*(first+(1-first)*v)
    terms=[]
    for q in range(4):
        step=0.
        for bits in vals:
            if bits[q]:continue
            target=bits[:q]+(1,)+bits[q+1:]
            step=step+(vals[target]-vals[bits])/(4*math.comb(3,sum(bits)))
        terms.append(step)
    terms.append(f['tailAll'][:,0]-f['tailAll'][:,1]);assert (sum(terms)-f['total'][:,0]+f['total'][:,1]).abs().max()<1e-12
    result=[f'Shapley (pp) {lbl} {ci(k)}' for lbl,k in zip(('reach','first drawn','later continuation','later person|word','beyond word six'),terms)]
    result.append('accounting: opening and later lexical '+ci(terms[1]+terms[3])+' reach and continuation '+ci(terms[0]+terms[2])+' sum incl tail '+ci(sum(terms)))
    return result

def check_group(tag,mat,boot):
    block=OUT.split('GROUP '+tag+' ')[1].split('\nGROUP ')[0];lines=block.splitlines()
    x=(boot@mat.flatten(1)).reshape(-1,4,len(keys));f,d=project(x)
    log('GROUP',tag,': source clusters',len(mat),'starts per arm',int(d['n'][0,0]));
    if tag=='all':decision(f,mat)
    for a,label in enumerate(arms):
        for fields,special in [(ledger,''),(recut,'recut ledger: '+' '.join(recut)+' ')]:
            s=label+' '+special+' '.join(str(int(d[col][0,a])) for col in fields)
            assert s in lines,s
            if tag=='all':log(s)
    # Match printed rates, risk ratios, raw risk counts and all their intervals, including placebo summaries.
    n=0; i=0;method=re.compile(r'^(\w+)\s+([0-9.]+)\s+([0-9.]+)\s+([-+][0-9.]+ \[[-+][0-9.]+, [-+][0-9.]+\])$')
    for line in lines:
        if line.startswith('A vs B'):i=2
        if line.startswith('Natural C2 risk'):i=0
        if (m:=method.match(line)):
            key=m[1]
            u,v=f[key][:,i:i+2].T;scale=1 if key in ('firstN','secondN','secondNfin','personCount','openerNLL') else 100
            actual=(f'{u[0]*scale:.3f}',f'{v[0]*scale:.3f}',ci(u-v,scale=scale))
            assert tuple(m.groups()[1:])==actual,(line,actual)
            n+=1
            if tag=='all' or key in ('total','forced4open','forced4by4'):log(line)
        elif line.startswith('RR '):
            key=line.split()[1]; assert line.endswith(ci(f[key][:,0]/f[key][:,1],scale=1,dec=4));n+=1
        elif line.startswith('change in I-O'):
            _,a,_,b,*_=line.split()[4:];t=f[b]-f[a];assert line.endswith(ci(t[:,0]-t[:,1]));n+=1
        elif line.startswith('risk '):
            k,which=line.split()[1:3];a=arms.index(which)
            span=list(range(1,7)) if k=='all' else [int(k[0])]
            cnt=[sum(int(d[letter+str(j)][0,a]) for j in span) for letter in 'pscu'];t=sum(cnt); p,s,c,u=cnt
            assert [int(z) for z in line.split('other ')[1].split(';')[0].split()]==[t,p,s,c,u]
            assert line.endswith(' '.join(f'{100*r:.3f}' for r in [p/t,s/t,c/t,p/(p+u)]));n+=1
            log(line)
    lower=f['total'][:,0]-f['upper'][:,1];upper=f['upper'][:,0]-f['total'][:,1]
    bounds=f'[{lower[0]*100:.3f}, {upper[0]*100:.3f}] pp'
    assert bounds in block and ci(lower)+' '+ci(upper) in block;log('Censoring bounds',bounds)
    for a in decompose(f):assert a in block,a;log(a)
    log('Subset weights equivalent to averaging over',math.factorial(4),'orders. Matched descriptive, RR, risk and change rows:',n)
    # Additional checks on whether all-start natural opening probabilities nearly cancel,
    # and whether the forced by-four difference is in first hits after slot one.
    prob=f['openRB']*f['reach'];later=f['forced4by4']-f['forced4open']
    log('Audit diagnostic, 95% pp: natural reach-weighted opening probability',ci(prob[:,0]-prob[:,1]),'forced first hit in slots 2–4 per start',ci(later[:,0]-later[:,1]))

def numbers():
    # Output line ranges by claim. Include identifiers separately (tags are not numeric findings).
    where={2:[9],4:[1],6:[56],10:[3,4,5,6],12:[8,9,42],14:[40,66],18:[9,50],19:[52],20:[54],26:[58,60,71,109,202],27:[58,60,68,69,83],28:[113,141,142,147,148,177,178],29:[79,81,87,88,106],31:[42,95,97,231,310],33:[51,53,55,137],35:[11,42,352,353],39:[183,184,185,186,187,188]}
    other=[1,42,50,52,54,56,71,97]
    nums=re.compile(r'(?<![\d.])[-+]?\d+(?:\.\d+)?');receipt=OUT.splitlines()
    for f in ('brief.md','index_line.txt','followups.json'):
        doc=(R/f).read_text();tokens=0;log('CONTEXT receipts:',f)
        if f=='brief.md':
            assert doc.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D158')
            assert re.findall('^## (.+)$',doc,re.M)==['Verified','What it means','Open questions']
        if f=='index_line.txt':assert len(doc.strip().splitlines())==1
        if f=='followups.json':
            rows=json.loads(doc);assert 0<len(rows)<=2 and all(set(r)=={'title','goal'} and all(isinstance(v,str) and v for v in r.values()) for r in rows)
        for n,line in enumerate(doc.splitlines(),1):
            values=nums.findall(line)
            if not values:continue
            cited=where[n] if f=='brief.md' else other
            text='\n'.join(receipt[k-1] for k in cited)
            assert all(v in text for v in values),(n,values,cited,text)
            log('line',n,'source output lines',*cited,'values',*values);tokens+=len(values)
        log('PASS numeric occurrences',tokens)

def main():
    torch.set_num_threads(1)
    path=ROOT/'output.txt';s=path.read_text();mark='D158-v replay PASS\n'
    assert mark in s;path.write_text(s.split(mark)[0]+mark);log('Independent summaries and checks:')
    guards();data=recode();g=torch.Generator().manual_seed(15827200)
    draws=torch.randint(N,(2000,N),generator=g)
    boot=torch.stack([torch.ones(N,dtype=F)]+[torch.bincount(t,minlength=N).to(F) for t in draws]);del draws
    for tag,mat in data.items():check_group(tag,mat,boot)
    numbers();guards();log('D158-v independent archived-trial recount PASS')

if __name__=='__main__':main()
