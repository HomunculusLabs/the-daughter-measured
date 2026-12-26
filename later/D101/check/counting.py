"""D101-v. B and C, independent row-wise contrasts and exhaustive label orbit."""
import sys
sys.dont_write_bytecode=True
from engine import DIG
from itertools import product,combinations,permutations
from collections import defaultdict,Counter
from statistics import fmean
import math
import torch

def ask(m):
    print('\nB: mixed binary lists; log ratio by paired prompts, then equal cell means')
    N='花月風雪星人';options=('一','二兩','三','四')
    trials=[];texts=[]
    for pair in combinations(N,2):
        for sep in ['','，']:
            for seq in product(pair,repeat=5):
                if len(set(seq))==1:continue
                q=['~'+sep.join(seq)+'。有幾個'+x+'字？'+('' if sep else '有') for x in pair]
                trials.append((''.join(pair),sep,seq.count(pair[0]),*q));texts+=q
    assert len(texts)==len(set(texts))==1800
    m.anchor('B',texts)
    logp,_=m.sample(texts);byq={};wins=Counter();openwin=Counter()
    for s in texts:
        row=logp[s];v=[math.log(math.fsum(row[m.id[ch]].exp().item() for ch in answer)) for answer in options]
        byq[s]=v;wins[options[v.index(max(v))]]+=1;openwin[m.name(row)]+=1
    def summarize(kind='actual',strength=0.):
        cells=defaultdict(list);right=0
        for pair,sep,k,a,b in trials:
            for target,other,n,x in [(a,b,k,pair[0]),(b,a,5-k,pair[1])]:
                u=byq[target].copy();v=byq[other].copy()
                if kind=='ignore query':u=v=[(r+t)/2 for r,t in zip(u,v)]
                if kind=='ideal':u=[0.]*4;v=[0.]*4
                u[n-1]+=strength;v[4-n]+=strength
                lift=math.log(math.exp(u[n-1]-u[4-n])/math.exp(v[n-1]-v[4-n]))/2
                hit=(u.index(max(u))==n-1);right+=hit
                cells[pair,sep,x,n].append((hit,lift,*u))
        bypair=defaultdict(list);acc=[];gains=[];center=defaultdict(dict)
        for (pair,sep,x,k),vals in cells.items():
            assert len(vals)==math.comb(5,k)
            correct,diff,*logs=map(fmean,zip(*vals))
            acc.append(correct);gains.append(diff);bypair[pair].append(diff);center[pair,sep,x][k]=logs
        c=0
        for levels in center.values():
            means=list(map(fmean,zip(*levels.values())))
            for k,scores in levels.items():
                adjusted=[a-b for a,b in zip(scores,means)]
                c+=adjusted.index(max(adjusted))==k-1
        positive=sum(fmean(d)>0 for d in bypair.values())
        ok=fmean(acc)>=.4 and fmean(gains)>=.25 and positive>=12
        print(kind,'planted log bonus',strength,f'accuracy={fmean(acc):.3%} half-change={fmean(gains):+.6f} nats positive={positive}/{len(bypair)} centered={c/len(cells):.3%} raw={right}/{len(texts)} gate={ok}')
        if kind=='actual' and not strength:
            print('pair means',' '.join(f'{k}:{fmean(g):+.10f}' for k,g in bypair.items()))
        return ok
    print('queries',len(texts),'winners',wins,'unconstrained digit winner count',sum(openwin[x] for x in '一二兩三四'))
    for s in texts[:2]:print(s,'answer masses',*(f'{math.exp(x):.8f}' for x in byq[s]),'open',m.name(logp[s]))
    assert not summarize('ignore query') and summarize('ideal',2.)
    print('Verifier-only sensitivity: add bonus to correct pooled answer on top of actual score biases')
    for boost in [.25,2.,6.]:summarize('inject',boost)
    return summarize()


def prefix(code):
    return ['~'+code,'~'+'，'.join(code)+'，','~'+'\n'.join(code)+'\n',
            '~'+'年，'.join(code)+'年，','~第'+'，第'.join(code)+'，第',
            '~第'+'年，第'.join(code)+'年，第','~'+'個，'.join(code)+'個，',
            '~'+'朵花，'.join(code)+'朵花，']


def continue_test(m):
    print('\nC: exact simultaneous relabeling. All 8 formats, both directions')
    labels='一二三四七'; secondary=['一二三','二三四','四三二','三二一','十百千萬']
    inputs=[''.join(a) for a in permutations(labels,3)]+[s[:-1] for s in secondary]
    texts=[s for lead in inputs for s in prefix(lead)]
    m.anchor('C',texts)
    logp,nocopy=m.sample(texts)
    def orbit(lp,bonus=0.,prioronly=False,report=False):
        # One signed statistic per three-digit lead, one choice for the foil.
        ratios={};scores={};all_changes={}
        for seq in inputs[:60]:
            u,v=[c for c in labels if c not in seq]
            for target,foil in [(u,v),(v,u)]:
                planted=bonus if seq+target in ('一二三四','四三二一') else 0.
                ratios[seq,target]=[(0. if prioronly else (lp[s][m.id[target]]-lp[s][m.id[foil]]).item())+planted-(bonus if seq+foil in ('一二三四','四三二一') else 0.) for s in prefix(seq)]
        for a in permutations(labels):
            gains=[]
            for order in [a[:4],a[:4][::-1]]:
                seq=''.join(order[:3]); swapped=seq[1::-1]+seq[-1];target=order[3]
                gains.extend(x-y for x,y in zip(ratios[seq,target],ratios[swapped,target]))
            scores[''.join(a)]=fmean(gains);all_changes[''.join(a)]=gains
        z=scores[labels];values=all_changes[labels]
        tail=sum(x+1e-12>=z for x in scores.values());pos=sum(x>0 for x in values)
        fwd=fmean(values[:8]);rev=fmean(values[8:]);p=tail/len(scores)
        rule=z>=math.log(2) and min(fwd,rev)>0 and pos>=12 and p<=.05
        if report:
            print('C uniform priors only' if prioronly else 'C actual priors', 'injected',bonus, f'mean={z:+.6f} nats ratio={math.exp(z):.6f} forward={fwd:+.6f} reverse={rev:+.6f} positive={pos}/16 tail={tail}/{len(scores)} p={p:.6f} gate={rule}')
            assert all(abs(scores[s]-scores[s[:4][::-1]+s[4]])<1e-12 for s in scores)
        return rule,scores,all_changes
    assert not orbit(logp,0.,True,True)[0] and orbit(logp,2.,True,True)[0]
    print('Verifier-only power check: planted +1.0 nats on genuine ordered continuations atop actual logits')
    assert orbit(logp,1.,False,True)[0]
    gate,scores,all_changes=orbit(logp,report=True)
    _,ncs,ncc=orbit(nocopy)
    drift=max(abs(x-y) for k in all_changes for x,y in zip(all_changes[k],ncc[k]))
    print('no pointer, no cache subtraction: maximum pointwise contrast drift',drift,'max orbit-mean drift',max(abs(v-ncs[k]) for k,v in scores.items()))
    assert drift<1e-10 and gate==orbit(nocopy)[0]
    for seq,target in [('一二三','四'),('四三二','一')]:
        pooled=seen=openwins=digitwins=0
        for s,t in zip(prefix(seq),prefix(seq[1::-1]+seq[2])):
            r=logp[s];target_id=m.id[target];p=r.exp();q=logp[t].exp()
            j=p[m.ids(DIG)];seen+=p[m.ids(seq)].sum().item();pooled+=j.sum().item()
            pick=DIG[j.argmax().item()];top=m.name(r)
            openwins+=top==target;digitwins+=pick==target
            print(s.replace('\n','⏎'),target,f'{p[target_id]:.9f} rank={1+int((r>r[target_id]).sum())} swapped={q[target_id]:.9f} unit={pick} overall={top} no_copy={nocopy[s][target_id].exp():.9f}')
        print(seq,'→',target,'open',str(openwins)+'/8','unit',str(digitwins)+'/8',f'seen share={seen/pooled:.6f}')
    for seq in secondary:
        p=[logp[txt][m.id[seq[-1]]].exp().item() for txt in prefix(seq[:-1])]
        print('short lead',seq,'mean',f'{fmean(p):.9f}')
    return gate
