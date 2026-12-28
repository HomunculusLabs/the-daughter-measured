"""D150. Run `dpy screen.py | tee screen.txt`, `dpy lexcheck.py | tee lexcheck.txt`
(first two receipts include time; original ones supplied), then `dpy analyze.py | tee output.txt`.
No agent, training, ablation, or external state. Restore archived screen files for exact log replay.
"""
import sys
sys.dont_write_bytecode=True
import csv
import itertools as it
import json
import math
import os
from collections import defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from statistics import mean, median
from typing import NamedTuple
from design import (BANK, ALL, OLD, WEIGHTS, PIN, FRAME, SUBJ, PEOPLE, KEYS, HERE,
                    sha, prefix, words, LMPIN)

sys.path.insert(0,str(HERE.parents[1]/'tools'))
import torch
from common import load, poem, WDIR

EPS=1e-9
LOCK='c71ffcd5785c2da663b2ef51648e3ceaeea7b7bf0f6c350b8943b5fab2cb97b0'
POS='faf3a5bf931e541a84c551fa4e09e36e28b99e8fa6f966c575ae1da69af06c23'
WT=WEIGHTS/'model.safetensors'
class Odds(NamedTuple):
    ne:float
    ma:float
    @property
    def L(self): return self.ne-self.ma
    @property
    def pne(self): return math.exp(self.ne)
    @property
    def pma(self): return math.exp(self.ma)

def readtsv(name):
    with open(name,encoding='utf8') as fp: return list(csv.DictReader(fp,delimiter='\t'))

def save(name,rows):
    with open(name,'w',encoding='utf8') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader(); w.writerows(rows)
    print(f'ARTIFACT {name} rows={len(rows)} sha256={sha(name)}')

def integrity():
    assert sha(WT)==PIN and Path(WDIR).resolve()==WEIGHTS.resolve()
    assert sha('locked.json')==LOCK and sha('lexical.tsv')==POS
    lock=json.loads(Path('locked.json').read_text())
    assert lock['judge']==LMPIN
    for f,h in lock['files'].items(): assert sha(f)==h,f
    assert sha('SUPPLEMENT.md')=='4f5cb9094e18cf0390020bd48c21db0f6d1697317f406f81b3603b9b64a71887'
    return {str(f):sha(f) for f in (WT,WEIGHTS/'config.json',WEIGHTS.parents[1]/'daughter.py',
        'analyze.py','locked.json','lexical.tsv','lexcheck.py','screen.txt','lexcheck.txt',
        'SUPPLEMENT.md',*lock['files'])}

def prescreen():
    lock=json.loads(Path('locked.json').read_text()); accepted=lock['accepted']
    print('=== PRE-SCORE RECEIPTS ===')
    for f in ['screen.txt','lexcheck.txt']:
        text=Path(f).read_text().strip(); print(text)
        assert (LOCK if f=='screen.txt' else POS) in text
    win={}
    for r in readtsv('fluency.tsv'):
        v,f,s,k=(r[t] for t in ('predicate','frame','subject','cue'))
        assert r['intact']==prefix(f,v,s,k)[1:]+('呢' if k=='W' else '嗎')
        assert r['counted']==str(int(s!='妳'))
        win[v,f,s,k]=int(float(r['score'])-max(float(r[t]) for t in ['rev_score','split_score'])>1e-6)
        assert win[v,f,s,k]==int(r['both_win'])
    def ok(v):
        for f in FRAME:
            n=[sum(win[v,f,s,k] for s in '你他她') for k in KEYS]
            if min(n)<1 or sum(n)<9: return False
        return True
    assert accepted=={b:[v for v in vs if ok(v)][:12] for b,vs in BANK.items()}
    assert min(map(len,accepted.values()))>=8
    for v,f,s,k in it.product(sum(accepted.values(),[]),FRAME,'你他她',KEYS):
        if win[v,f,s,k]==0: print('Screen miss retained by block rule:',prefix(f,v,s,k))
    tagged={r['item'] for r in readtsv('lexical.tsv') if r['exact_verb']=='1'}
    return accepted,tagged

class Read:
    """Only stock forward; compare every cached, batched row against a single prefix."""
    def __init__(self,m):
        self.m=m
        self.targets=m.encode('呢嗎')
        assert m.decode(self.targets)=='呢嗎' and all(t>1 for t in self.targets)
        self.vals={}; self.worst=defaultdict(float)
    def check(self,name,x):
        self.worst[name]=max(self.worst[name],x)
        assert 0<=x<EPS,(name,x)
    def run(self,prompts):
        m=self.m
        by=defaultdict(list)
        for p in dict.fromkeys(prompts):
            if p not in self.vals:
                assert p.startswith('~') and not set('＊呢嗎') & set(p) and 1 not in m.encode(p)
                assert m.decode(m.encode(p))==p
                by[len(p)].append(p)
        for n,group in by.items():
            for i in range(0,len(group),64):
                batch=group[i:i+64]
                ids=torch.tensor([m.encode(p) for p in batch],dtype=torch.long)
                cache={}
                full=m.forward(ids,cache)
                assert full.dtype==torch.float64 and full.device.type=='cpu' and torch.isfinite(full).all()
                self.check('norm',float((full.exp().sum(-1)-1).abs().max()))
                raw=full[:,-1].exp()
                cp=cache['copy'][:,-1]
                scattered=torch.zeros_like(raw).scatter_add_(1,ids,cp)
                assert not torch.count_nonzero(scattered[:,self.targets])
                floor=raw-scattered
                assert float(floor.min())>=-1e-12
                base=floor/floor.sum(-1,keepdim=True)
                nocopy=base[:,self.targets].log()
                for j,p in enumerate(batch):
                    alone=m.forward(ids[j:j+1])[0]
                    self.check('singleton_all_logp',float((alone-full[j]).abs().max()))
                    scores=Odds(*full[j,-1,self.targets].tolist())
                    self.check('pointer_cancel',abs(scores.L-float(nocopy[j,0]-nocopy[j,1])))
                    self.vals[p]=scores

def anchor(read):
    read.run(['~'+s+'在'+v for v in OLD for s in SUBJ+'誰'])
    d=[]; person=[]; wh_t=[]
    for v in OLD:
        row={s:read.vals['~'+s+'在'+v].L for s in SUBJ+'誰'}
        d.append(row['誰']-mean(row[s] for s in SUBJ))
        person.append(mean(row[s] for s in '他她')-mean(row[s] for s in '你妳'))
        wh_t.append(row['誰']-mean(row[s] for s in '他她'))
    assert [f'{mean(x):+.4f}' for x in (d,person,wh_t)]==['+0.2654','+0.4161','+0.0574']
    print('ANCHOR D99 PASS on old predicates (not test data)',*OLD)
    print('D99 L=log P(呢)/P(嗎) in the sense log ratio: 誰 minus all pronouns',f'{mean(d):+.4f}',
          'third minus second',f'{mean(person):+.4f}','誰 minus third',f'{mean(wh_t):+.4f}',
          'third minus second positive',f'{sum(p>EPS for p in person)}/{len(OLD)}')

def derive(z):
    """z[subject, cue] is a scalar (L or either particle's log probability)."""
    out={}
    for s in SUBJ:
        for k,label in [('W','Q'),('C','C'),('N','N')]:
            out[label+s]=z[s,k]-z[s,'B']
        out['X'+s]=out['Q'+s]-max(abs(out['C'+s]),abs(out['N'+s]))
    for name,g in PEOPLE.items():
        for label in 'QCNX': out[label+name]=mean(out[label+s] for s in g)
        for k in KEYS: out[name+k]=mean(z[s,k] for s in g)
    for label in 'QCNX': out[label]=mean(out[label+g] for g in PEOPLE)
    for k in KEYS:
        out['P'+k]=out['T'+k]-out['U'+k]
        for u,t in zip(*PEOPLE.values()): out['P'+k+u+t]=z[t,k]-z[u,k]
        assert abs(out['P'+k]-mean(out['P'+k+u+t] for u,t in zip(*PEOPLE.values())))<EPS
    out['I']=out['PW']-out['PB']
    assert abs(out['I']-(out['QT']-out['QU']))<EPS
    return out

@lru_cache(None)
def summarize(a):
    n=len(a); m=mean(a); med=median(a); pos=sum(x>EPS for x in a); neg=sum(x < -EPS for x in a)
    total=math.fsum(a)
    # Enumerate every sign configuration, whole predicate at a time.
    sums=[0.0]
    for x in a: sums=[u+x for u in sums]+[u-x for u in sums]
    assert len(sums)==(1<<n)
    tail=sum(s>=total-EPS for s in sums)/len(sums)
    two=sum(abs(s)>=abs(total)-EPS for s in sums)/len(sums)
    bar=4*pos>=3*n and med>=0.10 and tail<=0.025
    sg=1 if med>0 else -1
    inter=sg if 4*(pos if sg>0 else neg)>=3*n and abs(med)>=.10 and two<=.05 else 0
    return dict(mean=m,median=med,pos=pos,neg=neg,n=n,loo_min=(total-max(a))/(n-1),
                loo_max=(total-min(a))/(n-1),flip=tail,two=two,bar=bar,
                excess=(2*pos>n and m>EPS),inter=inter)

FIELDS=('QU','QT','XU','XT','PB','PW','PC','PN','I','CU','CT','NU','NT','Q','X','C','N')
def panel(rows):
    stats={k:summarize(tuple(d[k] for d in rows)) for k in FIELDS}
    passes={k:all(stats[k+g]['bar'] for g in PEOPLE) for k in 'QCN'}
    passes['X']=all(stats['X'+g]['excess'] for g in PEOPLE)
    passes['specific']=passes['Q'] and passes['X']
    passes['person']=all(stats['P'+k]['bar'] for k in 'BW')
    passes['I']=stats['I']['inter']
    return stats,passes

def calibration(accepted):
    print('=== CALIBRATION: bar positive >=75%, median >=0.10 nat, one-tail sign-flip <=0.025; I two-sided <=0.05. X>0 majority and mean. ===')
    for b,vs in accepted.items():
        n=len(vs); need=math.ceil(.75*n)
        def probability(p): return sum(math.comb(n,j)*p**j*(1-p)**(n-j) for j in range(need,n+1))
        print('SIGN-ONLY',b,f'>={need}/{n} P(at 0.5)={probability(.5):.5%} P(at 0.8)={probability(.8):.5%}; conjunction power not estimated')
        # These are arithmetic fixtures, never claimed as observations from the model.
        for kind,expected in [('person',(False,True,0)),('wh',(True,False,0)),
                              ('date',(False,False,0)),('cross',(False,False,1))]:
            z={}
            for s,k in it.product(SUBJ,KEYS):
                t=int(s in PEOPLE['T']); w=int(k=='W')
                z[s,k]={'person':.3*t,'wh':.3*w,'date':.3*(k!='B'),'cross':.3*w*(2*t-1)}[kind]
            st,ps=panel([derive(z)]*n)
            assert (ps['specific'],ps['person'],ps['I'])==expected and (kind!='date' or ps['Q'] and not ps['X'])
            assert all(st[k]['flip']==1 if st[k]['mean']==0 else True for k in st)
        print('UNIT TESTS only, not model observations:',b,'person offset / wh shift / generic date / crossover: PASS')

def pct(x): return f'{x:.5%}'
def fmt(x): return f'{x:+.4f}'
def plus(rows,ks): return ' '.join(k+'='+fmt(mean(row[k] for row in rows)) for k in ks)
def share(f,n): return f'{f}/{n}'

def data(read,b,vs,eligible):
    cells=[]; blocks={}; raw={}
    for f,v in it.product(FRAME,vs):
        prompts={(s,k):prefix(f,v,s,k) for s,k in it.product(SUBJ,KEYS)}
        assert len(set(p[-3:] for p in prompts.values()))==1
        for (s,k),p in prompts.items():
            assert p[1]==s and p.endswith(v+FRAME[f][2]) and len(p)==len(prompts['你','B'])
            assert sum(a!=c for a,c in zip(p,prompts['你','B']))==(s!='你')+(k!='B')
        # No scoring of held-out material until processing its bank.
        read.run(list(prompts.values())+['~'+p[-3:] for p in prompts.values()])
        local=[read.vals['~'+p[-3:]].L for p in prompts.values()]
        read.check('reset3_contrast',max(local)-min(local))
        z={key:read.vals[p] for key,p in prompts.items()}
        raw[f,v]=z
        for (s,k),p in prompts.items():
            sc=z[s,k]
            cells.append(dict(bank=b,selected=int(v in eligible),frame=f,V=v,subject=s,cue=k,time=words(f,v,s,k)[1],
                              prefix=p,log_ne=sc.ne,log_ma=sc.ma,P_ne=sc.pne,P_ma=sc.pma,L=sc.L,reset3=local[0]))
        d=derive({key:q.L for key,q in z.items()})
        parts=[derive({key:q[i] for key,q in z.items()}) for i in (0,1)]
        for k in ('Q','QU','QT','PB','PW','PC','PN','I'):
            d[k+'_ne'],d[k+'_ma']=parts[0][k],parts[1][k]
            assert abs(d[k]-d[k+'_ne']+d[k+'_ma'])<EPS
        d['cross']=sum(z[s,'W'].L>EPS and z[s,'B'].L<-EPS for s in SUBJ)
        d['opp']=sum(z[s,'W'].L<-EPS and z[s,'B'].L>EPS for s in SUBJ)
        d['qpos']=sum(d['Q'+s]>EPS for s in SUBJ)
        d['xpos']=sum(d['X'+s]>EPS for s in SUBJ)
        d['wne']=sum(z[s,'W'].L>EPS for s in SUBJ); d['bma']=sum(z[s,'B'].L<-EPS for s in SUBJ)
        blocks[f,v]=d
    return cells,blocks,raw

def countstr(rows):
    n=4*len(rows)
    return ' '.join(f'{k}={share(sum(r[k] for r in rows),n)}' for k in ('qpos','xpos','wne','bma','cross','opp'))

def report(tag,f,vs,blocks,raw,details=False):
    rows=[blocks[f,v] for v in vs]
    name=f'{tag} {f}'
    st,g=panel(rows)
    print('MEANS',name,'predicates',len(vs),plus(rows,['QU','QT','CU','CT','NU','NT','XU','XT','PB','PW','PC','PN','I']))
    print('PAIRED',name,plus(rows,['Q','C','N','X']),countstr(rows))
    print('GATES',name,*(f'{k}={int(x)}' for k,x in g.items()))
    if details:
        for k,x in st.items():
            print(f'  {name} {k:2} {x["pos"]}/{x["n"]} positive {x["neg"]} negative mean={fmt(x["mean"])} median={fmt(x["median"])} loo=[{fmt(x["loo_min"])},{fmt(x["loo_max"])}] flip={x["flip"]:.6f} two={x["two"]:.6f} bar={int(x["bar"])}')
        for s in SUBJ:
            print('  SUBJECT',name,s,plus(rows,[k+s for k in 'QCNX']),
                  'positive Q',share(sum(r['Q'+s]>EPS for r in rows),len(rows)))
        for u,t in zip(*PEOPLE.values()):
            print('  PAIR',name,u+'→'+t,plus(rows,['P'+k+u+t for k in KEYS]))
        for k in ['QU','QT','PB','PW','I']:
            print('  RAW LOG CHANGE',name,k,plus(rows,[k+'_ne',k+'_ma']))
        for k,group in it.product(KEYS,PEOPLE):
            zs=[raw[f,v][s,k] for v in vs for s in PEOPLE[group]]
            print('  CELLS',name,group,FRAME[f][1][KEYS.index(k)],'mean P(呢)',pct(mean(z.pne for z in zs)),
                  'mean P(嗎)',pct(mean(z.pma for z in zs)),'mean L',fmt(mean(z.L for z in zs)))
        for v in vs: print('  BLOCK',name,v,plus([blocks[f,v]],('QU','QT','XU','XT','PB','PW','I')))
    return g,st

def main():
    before=integrity()
    print('D150 | stock Daughter EIM-1 | D99 follow-up | weights read only | raw float64 log ratios')
    print('START sha256 weights',sha(WT),'PREREG.md',sha('PREREG.md'),'analysis',sha('analyze.py'))
    accepted,tagged=prescreen()
    chosen=sum(accepted.values(),[])
    calibration(accepted)
    print('=== START DAUGHTER ===',datetime.now().astimezone().isoformat())
    m=load(threads=1)
    assert torch.get_num_threads()==1 and len(m.vocab)==384
    print('torch',torch.__version__,'threads',torch.get_num_threads(),'device',m.embed.device,'nice',os.nice(0),'temperature 1 unmasked, vocab',len(m.vocab))
    read=Read(m); anchor(read)
    print('U=你/妳 T=他/她; Q=哪−今; C=明/昨/去−今; N=那−今; X=Q-max(abs(C),abs(N)) within subject; P=third−second; I=PW−PB=QT−QU')
    print('qpos/Xpos count individual-subject increases; wne,bma count L_W>0,L_B<0; cross=both; opp=reverse crossover')
    for f,(pre,times,end) in FRAME.items(): print('FRAME',f,'~S'+pre+'['+' '.join(times)+']V'+end)
    cells=[]; blocks={}; raw={}; gates={}; summaries=[]
    for b,vs in accepted.items():
        print('=== PRIMARY',b,'===',*vs)
        c,d,z=data(read,b,vs,set(vs)); cells+=c; blocks.update(d); raw.update(z)
        for f in FRAME:
            g,st=report(b,f,vs,blocks,raw,True); gates[b,f]=g
            for key,x in st.items(): summaries.append(dict(bank=b,frame=f,contrast=key,**x))
    print('=== PRIMARY VERDICTS ===')
    for k in ('Q','C','N','X','specific','person'):
        good=[f for f in FRAME if all(gates[b,f][k] for b in accepted)]
        status=('SUPPORTED' if len(good)==len(FRAME) else 'FRAME-LIMITED' if good else 'NOT REPLICATED')
        print('RESULT',k,'panels',share(sum(g[k] for g in gates.values()),len(gates)),
              'frames',share(len(good),len(FRAME)),'which',''.join(good) or '-',status)
    for key in ['QU','QT','PB','PW','CU','CT','NU','NT']:
        st=[x for x in summaries if x['contrast']==key]
        print('BAR',key,share(sum(x['bar'] for x in st),len(st)),'positive means',share(sum(x['mean']>EPS for x in st),len(st)))
    ii=[g['I'] for g in gates.values()]
    print('RESULT I','panel signs',*ii,'STABLE' if len(set(ii))==1 and ii[0] else 'NOT STABLE')
    print('=== DESCRIPTIVE, NOT EXTRA REPLICATIONS ===')
    for bank,vs in list(accepted.items())+[('all',chosen)]:
        rows=[blocks[f,v] for f in FRAME for v in vs]
        print('SUMMARY',bank,'V',len(vs),'prefixes',len(rows)*len(KEYS)*len(SUBJ),'matched',len(rows)*len(SUBJ),countstr(rows))
        print('SUMMARY MEANS',bank,plus(rows,['Q','QU','QT','C','N','X','PB','PW','PC','PN','I']))
        print('SUMMARY LOG COMPONENTS',bank,plus(rows,['Q_ne','Q_ma','PB_ne','PB_ma','PW_ne','PW_ma']))
        for f in FRAME:
            rr=[blocks[f,v] for v in vs]
            print('FRAME SUMMARY',bank,f,plus(rr,['Q','QU','QT','C','N','X','PB','PW','I']),countstr(rr))
            print('FRAME COMPONENTS',bank,f,plus(rr,['Q_ne','Q_ma','PB_ne','PB_ma','PW_ne','PW_ma']))
        for s in SUBJ: print('PRONOUN',bank,s,plus(rows,['Q'+s,'C'+s,'N'+s,'X'+s]))
        for k in KEYS:
            zs=[raw[f,v][s,k] for f,v,s in it.product(FRAME,vs,SUBJ)]
            print('PARTICLE MASS',bank,k,'P(呢)',pct(mean(z.pne for z in zs)),'P(嗎)',pct(mean(z.pma for z in zs)),
                  'P(either)',pct(mean(z.pne+z.pma for z in zs)),'L',fmt(mean(z.L for z in zs)))
    for f in FRAME:
        for v in (accepted['A'][0],accepted['H'][0]):
            for s in SUBJ:
                print('FIRST EXAMPLE',f,v,s,*(prefix(f,v,s,k)+':'+fmt(raw[f,v][s,k].L) for k in KEYS),
                      'Q='+fmt(blocks[f,v]['Q'+s]))
    print('=== SENSITIVITY (no change to verdicts) ===')
    for b,vs in BANK.items():
        rejected=[v for v in vs if v not in accepted[b]]
        c,d,z=data(read,b,rejected,set()); cells+=c; blocks.update(d); raw.update(z)
        sub=[v for v in accepted[b] if v in tagged]
        print('Jieba exact v-initial subsample',b,len(sub),*sub)
        for f in FRAME:
            report('ALL-CANDIDATES-'+b,f,vs,blocks,raw)
            if len(sub)>=2: report('EXACT-TAG-'+b,f,sub,blocks,raw)
    for sample,vs in [('all-candidates',ALL),('exact-tag',[v for v in chosen if v in tagged])]:
        rr=[blocks[f,v] for v,f in it.product(vs,FRAME)]
        print('SENSITIVITY',sample,'V',len(vs),plus(rr,['Q','QU','QT','C','N','X','PB','PW','I']),countstr(rr))
    assert len(set(c['prefix'] for c in cells))==len(cells)==len(ALL)*len(FRAME)*len(KEYS)*len(SUBJ)
    assert sum(c['selected'] for c in cells)==len(chosen)*len(FRAME)*len(KEYS)*len(SUBJ)
    save('scores.tsv',cells)
    save('blocks.tsv',[dict(bank=b,selected=int(v in chosen),frame=f,V=v,**blocks[f,v]) for b,vs in BANK.items() for f,v in it.product(FRAME,vs)])
    save('summary.tsv',summaries)
    print('CHECK unique model prefixes incl D99 and reset3',len(read.vals),'new prefixes incl rejected',len(cells),
          'OOV 0; maximum errors:',*(f'{k}={v:.3e}' for k,v in read.worst.items()))
    Path('poem.txt').write_text(poem(m,seed=20261227)+'\n')
    print('Not data: unselected ritual poem ~ seed=20261227 n=80 temperature=0.85 SHA',sha('poem.txt'))
    assert before==integrity()
    print('END sha256 weights',sha(WT),'PREREG.md',sha('PREREG.md'),'locked.json',sha('locked.json'))
    print('Integrity PASS. Dated compile repair before judgment. Supplement: lexical check before Daughter, after independent fluency screen; no change to selected predicates or rules.')

if __name__=='__main__':
    with torch.inference_mode(): main()
