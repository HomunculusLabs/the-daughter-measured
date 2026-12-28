"""D147 | Run via dispatcher/dpy analyze.py
An existing fresh.txt must match the sampler's log. Without it, generate first.
All changes in memory. The stock ritual is separate from all measurements.
"""
import sys
sys.dont_write_bytecode=True
from collections import Counter,defaultdict
from pathlib import Path
import csv,contextlib,time,gzip,traceback
from sampling import (start,end,create,readbank,FILE,ROOT,REG,WEIGHT,sha,check,TARGET,
                      FIRST,RESERVE,N,L,T,rng,t)
from reader import Reader,MODE,metrics,worst

B=3999
CUES='一兩三每幾的'
DIGITS='一二兩三四七十百千萬'
CLOCK=time.monotonic()
def progress(s):print(f'{time.monotonic()-CLOCK:.1f}s {s}',file=sys.stderr,flush=True)
def display(s):return s.replace('\n','⏎').replace(' ','␣')
def fmt(x):return f'{float(x):+.5f}'
def pct(x):return f'{100*float(x):.2f}%'
def fl(x):return f'{float(x):.5f}'
def mean(x):return x.mean().item()
def freq(m,ids):return ' '.join(display(m.vocab[i])+':'+str(n) for i,n in Counter(ids).most_common())

# All records = (zero-based bank row, actual prefix before d, actual follower or None).
def occurrences(m,bank,ch,startat):
    d=m.id[ch];c=m.id['貓'];data=[]
    for i,row in enumerate(bank[startat:].tolist(),startat):
        if d not in row[1:-1]:continue
        a=row.index(d)
        if c in row[:a]:continue
        data.append((i,row[:a],row[a+1]))
    return data

def panels(m,bank):
    assert all(ch in m.id for ch in CUES+DIGITS+TARGET)
    print('Actual first appearances: eligible, retained, repeated, preceding 一. Donors',TARGET)
    active={}
    for ch in TARGET:
        allrows=occurrences(m,bank,ch,RESERVE)
        rows=allrows if ch=='次' else allrows[:256]
        active[ch]=rows
        print('actual',ch,len(allrows),len(rows),sum(y==m.id[ch] for i,p,y in rows),sum(p[-1]==m.id['一'] for i,p,y in rows))
        assert len({r[0] for r in rows})==len(rows) and all(bank[i,len(p)]==m.id[ch] for i,p,y in rows)
    print('actual 次 previous:',freq(m,[p[-1] for _,p,_ in active['次']]))
    print('actual 次 next:',freq(m,[y for _,_,y in active['次']]))
    forbidden=set(m.encode('貓'+TARGET));one=[];random=[]
    lens=t.randint(1,L+1,(RESERVE,),generator=rng(14711)).tolist();g=rng(14712)
    for i,row in enumerate(bank[:RESERVE].tolist()):
        prefix=row[:lens[i]]
        if not forbidden.intersection(prefix):random.append((i,prefix,None))
        eligible=[]
        for j,a in enumerate(row[:L]):
            if a in forbidden:break
            if a==m.id['一']:eligible.append(j)
        if eligible:
            j=eligible[int(t.randint(0,len(eligible),(1,),generator=g))]
            one.append((i,row[:j+1],None))
    print('reserve random eligible',len(random),'natural 一 eligible',len(one),'retained',min(len(one),256))
    shared={'random':random}
    for s in CUES:shared[s]=[(i,p[:-1]+[m.id[s]],None) for i,p,y in one[:256]]
    check('match',len(one)>0 and all(len({a for a,b,c in rows})==len(rows) for rows in shared.values()) and
          all(len({(shared[s][i][0],tuple(shared[s][i][1][:-1])) for s in CUES})==1 for i in range(len(shared['一']))),
          'same seeds and preceding page, only last cue changes')
    return active,shared

class Results:
    def __init__(self,d,rows):
        self.d=d;self.rows=rows;self.n=len(rows);self.is_actual=rows[0][2] is not None
        shape=(self.n,len(d.names),2)
        self.K=t.full(shape,t.nan);self.M=t.full_like(self.K,t.nan)
        self.P=t.empty(self.n,2);self.H=t.empty_like(self.K)
        self.Q=t.zeros(4,2,len(d.keep));self.contrib=t.zeros(2,len(d.keep));self.tv=t.zeros(2)
    def push(self,indices,p,place):
        d=self.d;q,k=metrics(p,d);self.K[indices]=k
        self.M[indices]=q[:,:,:,d.counter].sum(-1)
        # real, cat, card, add
        self.Q+=q[:,:4].sum(0)
        self.contrib+=(q[:,0]*(q[:,0]/q[:,2]).log()).sum(0)
        self.tv+=(q[:,0]-q[:,2]).abs().sum(-1).sum(0)*.5
        if self.is_actual:
            y=t.tensor([self.rows[i][2] for i in indices]); after=y[:,None].expand(-1,len(d.names)).clone()
            after[y==d.d,1:]=d.c
            self.H[indices]=p.gather(3,after[:,:,None,None].expand(-1,-1,2,1)).squeeze(-1).log()
            self.P[indices]=place
    def finish(self):
        self.Q/=self.n;self.contrib/=self.n;self.tv/=self.n
        assert t.isfinite(self.K).all() and self.K.min()>-1e-10 and worst(self.K[:,self.d.idx['swap']])<1e-10
        assert worst(self.K[:,self.d.idx['card']].mean(0)-self.contrib.sum(1))<1e-10
        if self.is_actual:assert t.isfinite(self.H).all() and t.isfinite(self.P).all()
    def data(self,h):
        k=self.K[:,:,h];m=self.M[:,:,h];idx=self.d.idx
        result={'K':k[:,2],'G':k[:,2]-k[:,1],'D':k[:,2]-k[:,3],'cat':k[:,1],'add':k[:,3],
                'half':k[:,idx['half']],'alone':k[:,idx['alone']],'scale':k[:,idx['scale']],
                'Mreal':m[:,0],'Mcard':m[:,2],'Madd':m[:,3]}
        if self.is_actual:
            y=self.H[:,:,h]
            result.update(P=self.P[:,h],H=y[:,2]-y[:,1],A=y[:,3]-y[:,2],Net=y[:,3]-y[:,1],
                          vsReal=y[:,3]-y[:,0],vsSwap=y[:,3]-y[:,idx['swap']],swapReal=y[:,idx['swap']]-y[:,0])
        return result

def evaluate(reader,rows,targets,norm=None):
    aggs={ch:Results(reader.des[ch],rows) for ch in targets}
    groups=defaultdict(list);active=rows[0][2] is not None
    for i,(_,p,y) in enumerate(rows):groups[len(p)].append(i)
    for s,group in groups.items():
        for j in range(0,len(group),24):
            indices=group[j:j+24];ids=t.tensor([rows[i][1] for i in indices]);cache,place=reader.trace(ids,placement=active)
            for ch,a in aggs.items():
                p=reader.fan(ids,cache,a.d);loggain=None
                if active:
                    z=TARGET.index(ch)+1
                    loggain=place[:,-1,:,z].log()-place[:,-1,:,0].log()-norm[ch]
                a.push(indices,p,loggain)
    for a in aggs.values():a.finish()
    return aggs

def previous(reader):
    # Compare old H (continuation) and R by direct replay of the 次 slice.
    m=reader.m;folder=ROOT.parent/'20261225-burn-D97'
    row=next(a for a in csv.DictReader((folder/'donors.tsv').open(),delimiter='\t') if a['donor']=='次')
    print('prior D97 reported 次', ' '.join(f'{k}={row[k]}' for k in ['count','R_stock','R_full','H_n','H_place','H_next']))
    with gzip.open(ROOT.parent/'20261225-wave7-D52/corpus.txt.gz','rt') as f:
        bank=t.tensor([m.encode(line.rstrip('\n').replace('⏎','\n')) for line in f])
    old=occurrences(m,bank,'次',0)
    x=evaluate(reader,old,'次',{'次':t.zeros(2)})['次'];h=mean(x.data(0)['H'])
    raw=(ROOT.parent/'20261225-burn-D97-v/fresh.txt').read_text().split('\n')[:-1]
    lengths=t.randint(1,81,(1024,),generator=rng(20261225+97)).tolist()
    assert len(raw)==len(lengths)
    old=[]
    for i,(s,n) in enumerate(zip(raw,lengths)):
        u=s[:n].replace('⏎','\n')
        if '貓' not in u and '次' not in u:old.append((i,m.encode(u),None))
    r=evaluate(reader,old,'次')['次'].data(0)
    vals=[f'{mean(r["cat"]):.7f}',f'{mean(r["K"]):.7f}',str(x.n),f'{h:+.7f}']
    check('D97 次 replay at printed precision',vals==[row[k] for k in ['R_stock','R_full','H_n','H_next']],
          'R cat card; H n next',*vals,'not used in new scores')

class Boot:
    def __init__(self,n):
        g=rng(14799+n);j=t.randint(n,(B,n),generator=g)
        self.weight=t.zeros(B,n).scatter_add_(1,j,t.ones(B,n))/n
    def __call__(self,x):
        return (mean(x),*t.quantile(self.weight@x,t.tensor([.025,.975])).tolist())
def ci(pair):return '%+.5f [%+.5f,%+.5f]'%pair

def report_use(ch,r,h,subset=None,label='all'):
    stats=r.data(h)
    if subset is not None:stats={k:v[subset] for k,v in stats.items()}
    n=len(stats['K']);title=f'FIRST {ch} {label} {MODE[h]} n={n}'
    if not n:
        print(title,'no eligible slots');return
    boot=Boot(n)
    keys='P H A Net vsReal vsSwap swapReal G D K'.split()
    interval={k:boot(stats[k]) for k in keys}
    print(title,' '.join(k+'='+ci(interval[k]) for k in keys[:4]))
    print(title,' '.join(k+'='+ci(interval[k]) for k in keys[4:7]))
    print(title,' '.join(k+'='+ci(interval[k]) for k in keys[7:]),'catKL',fl(stats['cat'].mean()),'addKL',fl(stats['add'].mean()),
          'D/K',pct(stats['D'].mean()/stats['K'].mean()),'A>0',int((stats['A']>0).sum()),'H<0',int((stats['H']<0).sum()))
    return interval

def controls(r,h):
    d=r.d;kd=r.K[:,:,h].mean(0);logp=r.H[:,:,h].mean(0)
    gain=logp-logp[2];nbeat=[];win=True
    for k in d.names:
        i=d.idx[k]
        if k in d.rot:continue
        print('ARM',d.ch,MODE[h],k,'KL',fl(kd[i]),'meanLogP',fmt(logp[i]),'gainCard',fmt(gain[i]),'row59',pct(r.M[:,i,h].mean()))
    for label,other in [('scale',['scale']),('borrow',d.lend),('rotation',d.rot)]:
        if not other:continue
        sel=t.tensor([d.idx[z] for z in other]);a=kd[sel];b=gain[sel]
        i=int((kd[3]<a).sum());j=int((gain[3]>b).sum());both=int(((kd[3]<a)&(gain[3]>b)).sum())
        print('CONTROL',d.ch,MODE[h],label,'beatenKL',f'{i}/{len(a)}','beatenLog',f'{j}/{len(a)}','beatenBoth',f'{both}/{len(a)}',
              'KL best',fl(a.min()),'mean',fl(a.mean()),'Hgain best',fmt(b.max()),'mean',fmt(b.mean()))
        win &= min(i,j)>=(38 if label=='rotation' else len(a))
    return win

def rows_summary(r,h):
    v=r.d.m.vocab;d=r.d;u=r.Q[:,h];desc=d.m.W['descriptors'];keys=d.keep.tolist()
    a=r.contrib[h];counter=d.counter
    print('DIST first 次',MODE[h],'TV(card,real)',fl(r.tv[h]),'row59 KL term',fmt(a[counter].sum()),'rest',fmt(a[~counter].sum()))
    up=(u[0]-u[2]).argsort(descending=True);down=(u[2]-u[0]).argsort(descending=True)
    for label,order in [('missing',up),('excess',down)]:
        for i in order[:8].tolist():
            print('SHIFT',MODE[h],label,display(v[keys[i]]),'row59',int(counter[i]),'real cat card add',*(pct(b) for b in u[:,i]),'real-card_pp',fmt(100*(u[0,i]-u[2,i])),'KLterm',fmt(a[i]))
    y=r.data(h);follows=t.tensor([n for _,_,n in r.rows]);hp=y['H'];ha=y['A']
    for j in follows.unique().tolist():
        pick=follows==j
        print('FOLLOW',MODE[h],display(v[j]),'n',int(pick.sum()),'H avg',fmt(hp[pick].mean()),'A avg',fmt(ha[pick].mean()),'contribution H',fmt(hp[pick].sum()/r.n),'A',fmt(ha[pick].sum()/r.n))
    # Aggregate log-score contributions to show concentration without binning by sign.
    for name,mask in [('row59',desc[59,follows]>.3),('sign',t.tensor([not v[i].isalpha() for i in follows.tolist()]))]:
        print('FOLLOW GROUP',name,MODE[h],'n',int(mask.sum()),'H contrib',fmt(hp[mask].sum()/r.n),'A contrib',fmt(ha[mask].sum()/r.n))

def shared_summary(shared,h):
    ok=True;data={}
    for s,results in shared.items():
        x=results['次'];u=x.data(h);data[s]=u;boot=Boot(x.n)
        for ch,r in results.items():
            w=r.data(h)
            print('PANEL',MODE[h],s,ch,r.n,'catKL',fl(w['cat'].mean()),'cardKL',fl(w['K'].mean()),'addKL',fl(w['add'].mean()),
                  'G',fmt(w['G'].mean()),'D',fmt(w['D'].mean()),'D/K',pct(w['D'].mean()/w['K'].mean()),
                  'P59 real/card/add',*(pct(w[z].mean()) for z in ('Mreal','Mcard','Madd')))
        controls=[results[ch].data(h) for ch in TARGET[1:]]
        k=t.stack([w['K'] for w in controls]).mean(0);g=t.stack([w['G'] for w in controls]).mean(0)
        diff=boot(u['K']-k)
        print('PAIR',MODE[h],s,'n',x.n,'controlK',fl(k.mean()),'次-minus-controlK',ci(diff),'controlG',fmt(g.mean()),'次-minus-controlG',ci(boot(u['G']-g)))
        if s=='一':ok &= diff[1]>0 and mean(u['D'])/mean(u['K'])>=.75
        for name in ('card','add','no58','no59','no58add','no59add'):
            j=x.d.idx[name];print('TAG',MODE[h],s,name,'KL',fl(x.K[:,j,h].mean()),'row59',pct(x.M[:,j,h].mean()))
    scope={}
    for field in ('G','D'):
        one=data['一'][field];other=(data['兩'][field]+data['三'][field])/2
        boot=Boot(len(one));r=data['random'][field]
        a,b,c,d=boot(one),boot(other),Boot(len(r))(r),boot(one-other)
        passes=lambda u:u[0]>.10 and u[1]>0
        if all(passes(z) for z in [a,b,c]):say='BROAD'
        elif passes(a) and max(b[2],c[2])<=.10 and d[1]>0:say='一-SPECIFIC'
        else:say='MIXED/INCONCLUSIVE'
        scope[field]=say
        print('SCOPE',MODE[h],field,say,'一',ci(a),'兩/三',ci(b),'random',ci(c),'一-minus-兩/三',ci(d))
    return ok,scope

def example(reader):
    m=reader.m;d=reader.des['次'];ids=t.tensor([m.encode('~一')]);cache,_=reader.trace(ids)
    p=reader.fan(ids,cache,d);q,k=metrics(p,d)
    for h in (0,1):
        for arm in ['real','cat','card','add','swap','no58','no59']:
            i=d.idx[arm];raw=p[0,i,h]
            print('PROBE ~一次',MODE[h],arm,'KL',fl(k[0,i,h]),'raw leaders',' '.join(display(m.vocab[j])+':'+pct(raw[j]) for j in raw.topk(6).indices.tolist()))

def save(rows,shared):
    path=ROOT/'slots.tsv'
    with path.open('w') as f:
        wr=csv.writer(f,delimiter='\t',lineterminator='\n');wr.writerow(['bank','donor','mode','seed','t','prev','next','catKL','cardKL','addKL','G','D','placement','card-cat','add-card','add-cat','add-real','add-swap'])
        for label,bank in [('first',rows)]+list(shared.items()):
            for ch,r in bank.items():
                for h,mode in enumerate(MODE):
                    stats=r.data(h)
                    for i,(a,p,y) in enumerate(r.rows):
                        v=r.d.m.vocab
                        wr.writerow([label,ch,mode,FIRST+a,len(p),display(v[p[-1]]),display(v[y]) if y is not None else '']+['%.10f'%stats[k][i] if k in stats else '' for k in ('cat','K','add','G','D','P','H','A','Net','vsReal','vsSwap')])
    print('slots.tsv SHA256',sha(path))

def run():
    reg=sha(REG)
    print('D147 — 次 | Daughter EIM-1 | 20261227-burn-D147 | 2026-12-27 EST')
    for f in ('analyze.py','reader.py','sampling.py'):print(f,'sha256',sha(f))
    log=Path('sampling.log').read_text();print(log)
    check('generation provenance',sha(FILE) in log and reg in log and sha('sampling.py') in log and log.endswith('BANK COMPLETE\n'))
    m=start();bank=readbank(m)
    print('analysis actual range',FIRST+RESERVE,'to',FIRST+len(bank)-1,'synthetic model poems, not training examples')
    x=m.W['descriptors'];count=(m.W['bias'][0].exp()*57714/384).round().long()-1
    both=m.decode(((x[58]>.3)&(x[59]>.3)).nonzero().flatten().tolist());ctype=m.decode((x[59]>.3).nonzero().flatten().tolist())
    check('census D17',int(count.sum())==57330 and int(count[m.id['次']])==22 and int(count[m.id['貓']])==0 and (m.W['bias']==m.W['bias'][0]).all(),'total',int(count.sum()),' '.join(ch+':'+str(int(count[m.id[ch]])) for ch in TARGET+'貓'))
    print('128 descriptors: ON >0.3 in tag rows; both 58 and 59:',both,'; row 59:',ctype)
    for a in [58,59]:print('tag',a,'次',float(x[a,m.id['次']]),'OFF mean',float(x[a,x[a]<=.3].mean()))
    reader=Reader(m);reader.validate(bank);previous(reader);progress('old anchors passed')
    norm=reader.normalizers(bank[:RESERVE]);arows,srows=panels(m,bank)
    actual={ch:evaluate(reader,rows,ch,norm)[ch] for ch,rows in arows.items()}
    progress('actual evaluated')
    shared={}
    for label,rows in srows.items():
        shared[label]=evaluate(reader,rows,TARGET);progress('shared '+label)
    maxswap=max(worst(r.K[:,r.d.idx['swap']]) for data in [actual]+list(shared.values()) for r in data.values())
    check('conditional swap identity',maxswap<1e-10,'max |KL| %.3e'%maxswap)
    save(actual,shared)
    print('Units nats; mean per page, pointwise paired 95% percentile intervals;',B,'resamples; placement mass calibration fixed.')
    print('P=normalized placement gain; H=card-cat raw log score; A=add-card; Net=add-cat; vsReal/Swap=add-real/swap; swapReal=swap-real. Real d repeats translated to 貓 for all substitutes.')
    print('K=conditional card KL; G=K-catKL; D=K-addKL. Positive G=harm, positive D=rescue. Row59 probabilities conditional like KL; H uses raw sampler. ON followers also scored OFF.')
    xc=actual['次'];prev=t.tensor([p[-1] for i,p,y in xc.rows]);is1=prev==m.id['一'];isnum=t.isin(prev,t.tensor(m.encode(DIGITS)));isq=x[58,prev]>.3
    cuts={'一':is1,'not一':~is1,'otherNum':isnum&~is1,'otherQty':~isnum&isq,'nonQty':~isq}
    print('actual 一次',int(is1.sum()),'/',xc.n,pct(is1.double().mean()),'not一',int((~is1).sum()),'power',('low' if xc.n<80 else 'OK'))
    a=b=c=True;failed=True;labels=[]
    for h,mode in enumerate(MODE):
        print('\nACTUAL',mode);ci0=report_use('次',xc,h);u=xc.data(h)
        if h==0:a=ci0['P'][1]>0 and ci0['H'][2]<0 and ci0['G'][1]>0
        failed &= ci0['A'][2]<0
        b0=ci0['A'][0]>.25 and ci0['A'][1]>0 and ci0['Net'][0]>0 and mean(u['D'])/mean(u['K'])>=.75
        b &= b0
        for label,mask in cuts.items():report_use('次',xc,h,mask,label)
        rows_summary(xc,h);win=controls(xc,h)
        for ch in TARGET[1:]:
            report_use(ch,actual[ch],h);controls(actual[ch],h)
        print('\nMATCHED',mode);match,scope=shared_summary(shared,h);labels.append(scope)
        c &= win and match
        print('GATES',mode,'B',b0,'C controls',win,'C matched',match)
    example(reader)
    total=sum(map(int,[a,b,c]));status='SUPPORTED' if total==3 else ('PARTIALLY SUPPORTED' if total else 'NO SUPPORT')
    if failed:status+='; rescue REFUTED'
    if xc.n<80:status+='; low power'
    print('random R G positive ON diagnostic',mean(shared['random']['次'].data(0)['G'])>0)
    poem=m.generate('~',L,T,20261227);(ROOT/'poem.txt').write_text(poem+'\n');print('ritual stock seed 20261227',repr(poem))
    end(m,reg)
    print('VERDICT D147',status,f'{total}/3','A',a,'B',b,'C',c,'scope ON/OFF',labels,'analysis seconds %.2f'%(time.monotonic()-CLOCK))
if __name__=='__main__':
    if not FILE.exists():create()
    with open('output.txt','w',encoding='utf8',buffering=1) as f,contextlib.redirect_stdout(f):
        try:run()
        except BaseException:
            traceback.print_exc(file=f);print('BLOCKED, weight SHA256',sha(WEIGHT));raise
