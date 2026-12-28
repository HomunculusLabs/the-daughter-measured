"""Read-only second pass: crosswalk the prose & recompute tables directly from released measurements."""
import sys
sys.dont_write_bytecode=True
import contextlib, csv, gzip, hashlib, math, re, statistics, json
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction as Fr
src=Path('../20261227-burn-D182');old=src.with_name('20261227-burn-D113')
log=(src/'output.txt').read_text();lines=log.splitlines()
weights=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
fields=('H_P','H_L','N_P','N_L');K=199
families=[('real',0)]+[(a,i) for a in ('A','E') for i in range(K)]
mean=statistics.mean

def rows(p):
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt') as f:yield from csv.DictReader(f,delimiter='\t')

def crosswalk():
    print('Original candidate line -> supporting original output line, each literal checked at source; includes identifiers.')
    assert len(lines)==328
    dataset={'brief.md':{4:[1],6:[93],10:[17],12:[57],14:[10,25,30],16:[13,14],18:[10,57],20:[67,69,76],21:[93,95,102],23:[69,325,57,71],24:[70,77,96,103,98,105],25:[30,24,125,126,127,83,109,61],27:[15,16,19,40,26],31:[197,199]},'index_line.txt':{1:[1,67,69,76,93,95,102,96,103]},'followups.json':{4:[1]}}
    dataset['brief.md'][2]=[1]  # daughter-eim1 tag -> EIM-1 model header
    num=r'D?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?:/\d+|%)?'
    for name,ledger in dataset.items():
        doc=(src/name).read_text();found=0
        for lno,text in enumerate(doc.splitlines(),1):
            tokens=re.findall(num,text)
            if not tokens:continue
            proof=[]
            for v in tokens:
                reg=r'(?<![0-9.])'+re.escape(v)+r'(?![0-9.])'
                matches=[i for i in ledger[lno] if re.search(reg,lines[i-1])]
                assert matches,(name,lno,v,ledger[lno]);proof.append(f'{v}@{matches[0]}');found+=1
            print(name+' L'+str(lno),*proof)
        print('literal coverage',name,f'{found}/{found}',sha(src/name))
    text=(src/'brief.md').read_text();assert text.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D182')
    assert all('\n## '+q+'\n' in text for q in ('Verified','What it means','Open questions'))
    assert len((src/'index_line.txt').read_text().splitlines())==1
    questions=json.loads((src/'followups.json').read_text());assert len(questions)<=2 and all(set(q)=={'title','goal'} and all(isinstance(x,str) and x for x in q.values()) for q in questions)
    print('Valid followup records',len(questions),'topic',questions[0]['title'])
    print('Written-out numbers: two rules H/N, two layers and five divisors (stock forward, daughter.py:46-70; D182 analyze.py:146-181); one cue split per draw (70-98,224-244); two controls, each full mean less than one (95,102).')
    print('Worker arithmetic-specific gate maxima — original output lines (not estimated anew from rounding of endpoints).')
    for i in [15,16,19,26,28,40]:print('source',i,lines[i-1])
    print('SHA256 candidate output',sha(src/'output.txt'))
    assert sha(src/'output.txt')=='58c6805cc69f22258d2cb1cfd7987b67a66917d1ecb67a8afde3bc0350f8afa2'
    assert sha(src/'PREREG.md')=='b210766657a4c40df9684b6ae1042941576126ac520481cb9af3008135835d46'
    times=[(src/p).stat().st_mtime_ns for p in ('PREREG.md','analyze.py','geometry.tsv','holdout.jsonl','sites.tsv','splits.tsv.gz','resamples.tsv','measurement.log','output.txt','brief.md')]
    assert times==sorted(times);print('source timestamp order prespecification -> measurement files -> output -> prose consistent; not a third-party timestamp')

def odds_gap(v,w):return math.log((v*(1-w))/(w*(1-v)))
def score(row,prefix=''):
    p=tuple(float(row[prefix+k]) for k in fields);assert all(0<x<1 for x in p)
    return (odds_gap(*p[:2]),odds_gap(*p[2:]),p)
def classify(x,d=.1):
    h,n,_=x
    ok=min(abs(h),abs(n))>=d and min(abs(h),abs(n))>1e-10
    f=ok and h>0>n;rev=ok and h<0<n
    return int(f)-int(rev),ok

def stats(xs,d):
    counts=Counter(q[0] for q in xs)
    ev={q:classify(v,d) for q,v in xs.items()}
    F=sum(a>0 for a,_ in ev.values());R=sum(a<0 for a,_ in ev.values())
    vals=[mean(x[2][i] for x in xs.values()) for i in range(4)]
    return dict(T=F+R,F=F,R=R,eligible=sum(b for a,b in ev.values()),nonself=sum(abs(a) for (c,w),(a,b) in ev.items() if c!=w),cue_balanced_rate=float(sum(Fr(abs(a),counts[c]) for (c,w),(a,b) in ev.items())/len(counts)),P_Hwin=sum(h>1e-10 for h,n,p in xs.values()),P_Nwin=sum(n>1e-10 for h,n,p in xs.values()),**dict(zip(fields,vals)))

def ci(a):
    q=statistics.quantiles(a,n=40,method='inclusive');return f'[{q[0]:.2f}, {q[-1]:.2f}]'
def line_match(prefix,*terms):
    hit=[v for v in lines if v.startswith(prefix)];assert len(hit)==1,prefix
    for term in terms:assert term in hit[0],(term,hit[0])
    return lines.index(hit[0])+1

def test():
    ancestor=old.with_name('20261225-burn-D37-repl')/'fresh-pairs.tsv'
    assert sha(ancestor)=='a596476d55427ef6e795dcbc2d0e98066f0046b70aad5c28e957f5035ef96e91'
    pairs=[r['pair'] for r in rows(ancestor)];frozen=[r for r in rows(old/'frozen.tsv') if r['role']=='original']
    assert pairs==[r['pair'] for r in frozen] and len(pairs)==48
    print('Original ordered panel matches D37-repl fresh-pairs.tsv',len(pairs),'D113 self',sum(p[0]==p[1] for p in pairs),'anchor excluded 歲月')
    data=defaultdict(dict)
    for r in rows(src/'splits.tsv.gz'):
        if r['pair']=='歲月':continue
        for mode in ('bare','full'):
            k=(mode,r['family'],int(r['panel']));assert r['pair'] not in data[k]
            data[k][r['pair']]=score(r,mode+'_')
    assert all(list(xs)==pairs for xs in data.values())
    counts={k:stats(xs,.10) for k,xs in data.items()};nrows=0;e=0
    for r in rows(src/'counts.tsv'):
        rec=counts.pop((r['mode'],r['family'],int(r['panel'])));nrows+=1
        assert set(rec)==set(r)-{'mode','family','panel'}
        for field,value in rec.items():
            diff=abs(float(r[field])-value);e=max(e,diff)
            assert diff<1e-12,(r,field,value)
    assert not counts and nrows==2*len(families)
    print('counts.tsv all columns',nrows,'rows, largest discrepancy',e)
    print('MC comparisons: one-sided fraction <=',float(Fr(1,80)),'tail uses (1+exceedances)/(1+199), discrete ties counted against excess')
    supported={};direction={}
    for m in ('bare','full'):
        for d in (0.,.1,.25):
            actual=stats(data[m,'real',0],d);a=actual['T']
            line_match(f'OBS {m} margin={d:.2f} ',f'T={a}/48',f'F={actual["F"]} R={actual["R"]}',f'eligible={a}/{actual["eligible"]}',f'nonself={actual["nonself"]}/40',f'cue-balanced {actual["cue_balanced_rate"]:.2%}')
            for f in ('A','E'):
                r=[stats(data[m,f,j],d) for j in range(K)];t=[v['T'] for v in r];F=sum(v['F'] for v in r);R=sum(v['R'] for v in r)
                tail=lambda z:Fr(1+sum(v>=z for v in t),K+1)
                ge=sum(z>=a for z in t);ratio=F/(F+R);p=tail(a);se=statistics.stdev(t)/math.sqrt(K)
                ln=line_match(f'REF {m} {f} margin={d:.2f} ',f'actual={a}/48',f'null mean {mean(t):.3f}/48','95% range '+ci(t),f'MCSE {se:.3f}',f'>=actual {ge}/{K}',f'p+1={float(p):.3f}')
                assert f'F R pooled {F} {R}' in lines[ln] and f'F/T={F}/{F+R} {ratio:.2%}' in lines[ln]
                print(m,f,'margin',f'{d:.2f}',f'actual={a}/48','mean',f'{mean(t):.3f}','central 95%',ci(t),'MCSE',f'{se:.3f}',f'pooled={F}/{F+R}',f'{ratio:.2%}',f'>=actual {ge}/{K}',f'add one={float(p):.3f}')
                if d!=.1:continue
                assert ge==0
                high=1-.025**(1/K);cp=f'[0.00000, {high:.5f}]';alpha=Fr(1,80)
                critical=min(j for j in range(50) if tail(j)<=alpha)
                loo=sum(Fr(1+sum(u>=z for u in t[:i]+t[i+1:]),len(t))<=alpha for i,z in enumerate(t))
                plus=[sum(tail(min(48,z+incr))<=alpha for z in t) for incr in (4,8)]
                joint=sum(v['F']>=actual['F'] and v['R']<=actual['R'] for v in r)
                nway=sum(v['F']>0 and v['R']==0 for v in r);empty=t.count(0)
                print('  marginal CP 95%',cp,'critical',critical,'empty',empty,f'one-way {nway}/{K-empty}',f'joint {joint}/{K}',f'LOO {loo}/{K}',f'+4 {plus[0]}/{K}',f'+8 {plus[1]}/{K}')
                assert f'{cp} critical T {critical}' in lines[ln+1]
                assert f'F only | nonempty {nway}/{K-empty}' in lines[ln+2] and f'empty {empty} >=actual F while <=actual R {joint}/{K}' in lines[ln+2]
                assert f'{plus[0]}/{K} {plus[1]}/{K} leave-one-out null passes {loo}/{K}' in lines[ln+4]
                supported[m,f]=p<=alpha and a>mean(t);direction[m,f]=F+R>=50 and Fr(F,F+R)>=Fr(4,5)
        h=min(abs(abs(g)-.10) for f,j in families for a,b,_ in data[m,f,j].values() for g in (a,b))
        print(m,'nearest clear threshold distance in nats across all pair endpoints',h)
    votes=sum(all(supported[m,f] for f in ('A','E')) for m in ['bare','full']);assert votes==2 and all(direction.values())
    print('SUPPORTED',f'{votes}/2','direction',f'{sum(direction.values())}/4')
    pool={r['pair']:score(r) for r in rows(src/'pool.tsv') if r['pair'] in pairs};archive={r['pair']:score(r) for r in rows(old/'trace.tsv') if r['pair'] in pairs}
    def events(bank):return [p for p in pairs if classify(bank[p])[0]==1]
    fresh=data['full','real',0];survived=events(fresh);removed=set(events(archive))-set(survived)
    assert survived==events(pool) and removed=={'長長'} and len(events(archive))==9 and not set(survived)-set(events(archive))
    line_match('OBS full_all_opportunities margin=0.10 ','F: '+' '.join(survived)+' R: none')
    print('D113 full clear',len(events(archive)),'survived on all fresh and matched',' '.join(survived),'lost',' '.join(removed))
    print('長長 full H/N gaps archive',*archive['長長'][:2],'matched',*fresh['長長'][:2])
    for d in (0.,.10,.25):
        a=stats(pool,d);line_match(f'OBS full_all_opportunities margin={d:.2f} ',f'T={a["T"]}/48',f'F={a["F"]} R={a["R"]}')
        print('Full all sites',f'{d:.2f}',f'{a["T"]}/48')
    print('overlaps')
    for f in ('real','A','E'):
        both=[];agree=[]
        for fam,j in families:
            if fam!=f:continue
            joint=[classify(data['bare',f,j][q])[0]*classify(data['full',f,j][q])[0] for q in pairs]
            both.append(sum(map(abs,joint)));agree.append(joint.count(1))
        print(f,mean(both),mean(agree));line_match(f'Overlap clear {f} ',f'mean both {mean(both):.3f} mean same direction {mean(agree):.3f}')
    vals=defaultdict(list)
    for r in rows(src/'resamples.tsv'):
        k=(int(r['replicate']),r['family']); assert len(vals[k])==int(r['panel']);vals[k].append(int(r['F'])+int(r['R']))
    obs=[vals[i,'real'][0] for i in range(400)];print('Bootstrap observed mean',mean(obs),'95%',ci(obs))
    for fam in ['A','E']:
        v=[x-mean(vals[i,fam]) for i,x in enumerate(obs)];np=sum(z>0 for z in v)
        line_match('STABILITY sampled full real-minus-mean '+fam+' ',f'mean {mean(v):+.3f}','central 95% '+ci(v),f'positive {np}/400')
        print('paired bootstrap difference',fam,f'{mean(v):+.3f}','95%',ci(v),f'{np}/400')

def main():
    replay=Path('replay.log').read_text();assert replay.endswith('INDEPENDENT REPLAY PASS\n')
    print('D182-v audit, same model, independent code')
    print(Path('RUNLOG.md').read_text());print('replay.py sha256',sha(Path('replay.py')),'audit.py sha256',sha(Path('audit.py')))
    print(replay,end='');test();crosswalk()
    assert sha(weights)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    assert sha(Path('PREREG.md'))=='e94a0f36c0296e65c44f060d832ee755b7488e03738858bd3de3fc4a1a149e8a'
    print('End weights and verifier PREREG unchanged',sha(weights),sha(Path('PREREG.md')))
    print('VERIFIER CHECKS PASS')
if __name__=='__main__':
    with open('output.txt','w',buffering=1) as f,contextlib.redirect_stdout(f):main()
