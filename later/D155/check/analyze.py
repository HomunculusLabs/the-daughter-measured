"""D155-v. Read the independently validated low-level ledger; never use a D155 summary as input to an estimate."""
import sys
sys.dont_write_bytecode=True
from utility import *
import csv, math
from itertools import groupby
from statistics import fmean

HAN=re.compile('[\u4e00-\u9fff]')

def row_metrics(a,poem,readings,stock):
    assert len(poem)==81 and poem.startswith('~') and '＊' not in poem
    first=poem[1:].partition('~')[0]
    jend=len(first)+1
    q=poem[:-1]; stops=[j for j,c in enumerate(q) if c=='。']
    # Late iff the query and preceding 40 chars are all non-boundaries.
    late=[j for j in range(41,len(q)) if '~' not in q[j-40:j+1]]
    dots=[j for j in late if q[j]=='。']
    budget=[r[0] for r in readings]
    m={f'surv{d}':int(len(first)>=d) for d in (20,40,60,80)}
    m.update(firstLength=len(first),firstHan=len(HAN.findall(first)),nonSign=len(HAN.findall(poem)),
             period=len(stops),LF=poem.count('\n'),dotLF=poem.count('。\n'),marks=poem[1:].count('~'),
             marksNotDot=sum(poem[k+1]=='~' and ch!='。' for k,ch in enumerate(q)),
             E=len(dots),hasE=int(bool(dots)),L=len(late),Efirst=sum(j<jend for j in dots),Elater=sum(j>jend for j in dots),
             lateHan=sum(bool(HAN.match(q[j])) for j in late),lateLF=sum(poem[j+1]=='\n' for j in dots))
    for char,key in [('。','dd'),('\n','ll')]:
        m[key]=sum(u==v==char for u,v in zip(q,poem[1:]))
        m['has'+key.upper()]=int(m[key]>0)
    # Split the sequence of stops into blocks, without using a time-step recurrence.
    runs=[]; group=[]; chunks=[]; mark=-1
    for j in stops:
        if (mark>=0 and '~' in poem[mark:j]) or poem[j+1]!='\n':
            if group:runs.append(group)
            group=[]
        if poem[j+1]=='\n':group.append(j)
        mark=j
    if group:runs.append(group)
    m['longest']=max(map(len,runs),default=0)
    for k in (2,3,4):m['run'+str(k)]=int(m['longest']>=k)
    def spans(run):
        return ''.join('Y' if HAN.search(q[i+1:j]) else 'N' for i,j in zip(run,run[1:]))
    m['clean3']=int(any('YY' in spans(run) for run in runs))
    for l,h in ((0,0),(1,10),(11,20),(21,40),(41,60),(61,79),(41,79),(0,79)):
        m['g%d_%d'%(l,h)]=fmean(budget[l:h+1])
    for label,anchor in [('stock',stock),('own',poem.find('。'))]:
        ok=0<=anchor<=63;m[label+'Cohort']=int(ok)
        for l,h in ((0,0),(1,1),(2,4),(5,16),(1,16)):
            m[label+'g%d_%d'%(l,h)]=fmean(budget[anchor+l:anchor+h+1]) if ok else 0.
    for cat,steps in [('all',stops),('late',dots)]:
        m[cat+'n']=len(steps)
        for k,c in [('T','~'),('LF','\n')]:m[cat+'seen'+k]=sum(poem[j+1]==c for j in steps)
        for k,field in enumerate('g fS fD closeS closeD closeO breakS breakD breakO'.split()):
            m[cat+field]=math.fsum(readings[j][k] for j in steps)
    atRisk=range(min(40,jend))
    causes={'firstDot':[j for j in atRisk if j==q.find('。')],
            'laterDot':[j for j in atRisk if q[j]=='。' and j!=q.find('。')],
            'other':[j for j in atRisk if q[j]!='。'],'whole':atRisk}
    for cat,steps in causes.items():
        m[cat+'Risk']=len(steps);m[cat+'Event']=int(jend-1 in steps and jend<=40)
        def channel(j):return 3+('SDO'.index(a) if a!='P' else int(q[j]=='。'))
        m[cat+'Expect']=math.fsum(readings[j][channel(j)] for j in steps)
        for k,r in enumerate('SDO'):m[cat+r]=math.fsum(readings[j][k+3] for j in steps)
    assert m['wholeEvent']==sum(m[c+'Event'] for c in ('firstDot','laterDot','other'))==1-m['surv40']
    # Post hoc diagnostic, following the worker's definition (no change to clocks).
    m['solid']=sum(bool(re.search(r'[\u4e00-\u9fff][^。~]*$',q[:j])) for j in dots)
    m['twice']=sum(q[j-1]=='。' for j in dots)
    m['byHan']=int(jend<=40 and bool(HAN.match(q[jend-1])))
    return m

def scan(model):
    assert 'ALL D155 MODEL CHECKS PASSED' in Path('output.txt').read_text()
    assert H(D/'draws.pt') in LOG and H(D/'per_seed.tsv') in LOG
    z=t.load(D/'draws.pt',map_location='cpu',weights_only=True); ids=z['ids']; R=z['stats']
    text=[[model.decode(seq) for seq in arm.tolist()] for arm in ids]
    stock=[s.find('。') for s in text[0]]
    mx=0.; rows=[]; count=0
    with open(D/'per_seed.tsv',encoding='utf8') as file:
        src=csv.DictReader(file,delimiter='\t'); names=src.fieldnames[2:]; fields=names+['solid','twice','byHan']
        for i,a in enumerate(ARMS):
            for j,poem in enumerate(text[i]):
                row=next(src)
                assert row['arm']==a and int(row['seed'])==SEED+j
                calc=row_metrics(a,poem,R[i,j].tolist(),stock[j]);assert set(calc)==set(fields)
                for name in names:
                    value=calc[name];err=abs(value-float(row[name]))
                    assert err==0 if type(value)==int else err<1e-9,(i,j,name,err)
                    mx=max(mx,err);count+=1
                rows.append([calc[k] for k in fields])
        assert next(src,None) is None
    emit('per_seed.tsv independently recomputed: arm/seed labels all exact,',len(rows),'poems,',len(names),'columns,',count,'values, largest abs deviation',mx)
    return dict(zip(fields,t.tensor(rows,dtype=t.float64).reshape(4,N,-1).permute(2,1,0)))

def aggregate(data,keys,seed):
    w=resampler(N,seed)
    stack=t.cat([data[k] for k in keys],dim=1)
    out=w.matmul(stack).div(N)
    assert t.allclose(out[-1],stack.mean(0),atol=1e-12,rtol=0.)
    return dict(zip(keys,out.T.split(4)))

def observed(row):return tuple(float(a[-1]) for a in row)

def compare(data):
    # Original seed and independent-RNG sensitivity. Never infer superiority by comparing two marginal CIs.
    emit('MDE approx 80% S-O, independent approximation, survival and exposure:',format(2.8*math.sqrt((.17*.83+.08*.92)/N),'.5f'),format(2.8*math.sqrt(2*2.5**2/N),'.5f'))
    for seed in (155270099,755270099):
        full=seed==155270099
        d=aggregate(data,list(data) if full else ['surv40','E','run3','g41_79'],seed)
        if full: original=d
        emit('bootstrap',seed,B,'paired resamples, marginal 95%,','registered' if full else 'disjoint-seed sensitivity')
        for k in ['surv40','E','run3','g41_79']:
            y=d[k];gap=y[0]-y[3];emit(k,'stock - off (g would-be)',report(gap))
            assert interval(gap)[1]>0
            for i in (1,2):
                x=data[k];delta=x[:,i]-x[:,0]; se=float(delta.std()/math.sqrt(N))
                diff=report(y[i]-y[0]); vsOff=report(y[i]-y[3])
                if full:
                    emit(k,ARMS[i]+'-S',diff,'vs O',vsOff,'paired SE',f'{se:.5f}','approx MDE80',f'{se*2.8:.5f}')
                    assert any(line.startswith(k+' '+ARMS[i]+'-S ') and all(v in line for v in [diff,vsOff,f'{se:.5f}',f'{se*2.8:.5f}']) for line in LOG.splitlines())
                if k!='g41_79':
                    rel=(y[i]-y[3])/gap; v=y[i]-(y[0]+y[3])/2; cutoff=0.
                    sam=x[:,i]-(x[:,0]+x[:,3])/2
                else:
                    rel=y[i]/y[0];v=rel;cutoff=.80;sam=x[:,i]-.8*x[:,0]
                _,lo,hi=interval(v); flag='above' if lo>cutoff else 'below' if hi<cutoff else 'unclear'
                emit(ARMS[i],k,'fraction',report(rel),'criterion',report(v),'versus',cutoff,flag,'paired linear-contrast SE',f'{float(sam.std()/math.sqrt(N)):.6f}')
                if full:assert report(rel) in LOG and report(v) in LOG
                expected={'surv40':['unclear','below'],'E':['unclear','below'],'run3':['below','below'],'g41_79':['above','unclear']}
                assert flag==expected[k][i-1]
    return original

def secondary(data,d):
    # Enforce source labels as well as formatted numbers. All results below from our scan.
    def table(name,series):
        rows=[line for line in LOG.splitlines() if line.startswith(name+' ')]
        checks=[' '.join((a,report(z))) for a,z in zip(ARMS,series)]
        assert any(all(j in line for j in checks) for line in rows),(name,checks,rows)
        emit(name,' | '.join(checks))
    emit('D155 | actual per-poem values from text and validated teacher-forced marginals; order S P D O')
    for key in ('surv20','surv40','surv60','surv80','firstLength','firstHan','marks','marksNotDot','E','Efirst','Elater','hasE','L','lateHan','period','lateLF','LF','dotLF','longest','run2','run3','run4','clean3','ll','hasLL','dd','hasDD'):
        table(key,d[key]); nums=[int(tot) for tot in data[key].sum(0)]
        emit(key,'counts',*nums)
        assert 'raw totals '+key+' '+' '.join(f'{a}:{n}' for a,n in zip(ARMS,nums)) in LOG
        if key in ('surv40','surv80','hasE','run3','hasDD','hasLL'):
            for n in nums:assert f'{n}/{N} {100*n/N:.2f}%' in LOG
            emit(key,*[f'{100*n/N:.2f}%' for n in nums])
    table('E/L late stop density',d['E']/d['L'])
    table('Han share of 80 draws',d['nonSign']/80)
    table('P(~ away from 。 | emitted ~)',d['marksNotDot']/d['marks'])
    for k in ['g0_0','g1_10','g11_20','g21_40','g41_60','g61_79','g41_79','g0_79']:table(k,d[k])
    for base in ['stock','own']:
        emit(base,'first stop <=63 cohort',*map(int,data[base+'Cohort'].sum(0)))
        for slot in ['0_0','1_1','2_4','5_16','1_16']:
            key=base+'g'+slot; v=d[key]/d[base+'Cohort'];table(key,v)
            if base=='stock':
                for a in (1,2,3):assert report(v[a]-v[0]) in LOG
                emit(key,'P minus S',report(v[1]-v[0]))
    for scope in ['all','late']:
        event=d[scope+'n']; table('g pooled '+scope+' 。',d[scope+'g']/event)
        for signal in ('seenT','closeS','closeD','closeO','seenLF','breakS','breakD','breakO','fS','fD'):
            table(scope+'_'+signal,d[scope+signal]/event)
        gap=(d[scope+'fS']-d[scope+'fD'])/event;table(scope+' conditional copy fraction to followers of earlier 。: S minus D',gap)
        if scope=='late':
            assert interval(gap[0])[1]>.20
            table('g volume on late 。 per poem',d['lateg']); ratio=report(d['lateg'][2]/d['lateg'][0]);assert ratio in LOG;emit('volume D/S',ratio)
            S,T,O=[d[scope+'close'+a]/event for a in 'SDO'];table('late retention of same-page suppression (O-D)/(O-S)',(O-T)/(O-S))
            for a in (1,2):
                vals=[T[a]-S[0],T[0]-S[0],T[a]-T[0],S[a]-S[0],T[a]-S[a]]
                estimates=list(map(report,vals));emit('late closure changes for',ARMS[a],'total, path via D on S and path via S on changed:',*estimates)
                assert any('late close '+ARMS[a]+' -S' in line and all(x in line for x in estimates) for line in LOG.splitlines())
    for name in ('firstDot','laterDot','other','whole'):
        for suffix in ('Risk','Event','Expect','S','D','O'):
            key=name+suffix; table(key,d[key])
        for j in (1,2):
            diff=report(d[name+'Event'][j]-d[name+'Event'][0]);emit(name,ARMS[j]+'-S incidence observed',diff)
            assert name+' '+ARMS[j]+'-S incidence observed '+diff in LOG
    emit('otherEvent percentages',*[f'{v*100:.2f}%' for v in observed(d['otherEvent'])])
    for name,x in [('late 。 immediately after 。',d['twice']),('E excluding adjacent second or later 。',d['E']-d['twice']),('E requiring Han since 。 or ~',d['solid']),('first ~ by 40 after Han',d['byHan']),('first ~ by 40 after neither Han nor 。',d['otherEvent']-d['byHan'])]:
        table(name,x)
        if name.startswith('E '):
            for a in (1,2):
                retained=report((x[a]-x[3])/(x[0]-x[3]));emit(name,ARMS[a],'retention',retained);assert retained in LOG
    emit('PRIMARY AND SECONDARY CHECKS COMPLETE')

if __name__=='__main__':
    m=init();data=scan(m);d=compare(data);secondary(data,d);check('END analysis')
