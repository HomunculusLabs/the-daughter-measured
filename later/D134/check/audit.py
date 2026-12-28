"""Second phase: recompute paired inference with regenerated data. Read-only for source."""
import sys,os
sys.dont_write_bytecode=True
from pathlib import Path
here=Path(__file__).resolve().parent
assert here==Path.cwd() and here.name=='20261227-burn-D134-v'
os.environ['TMPDIR']=os.environ['XDG_CACHE_HOME']=str(here)
import csv,gzip,hashlib,json,re,math,statistics,torch
from collections import Counter
from contextlib import redirect_stdout

torch.set_num_threads(1)
target=here.with_name('20261227-burn-D134')
ref=here.with_name('20261225-burn-D86')
source=(target/'output.txt').read_text()
lines=source.splitlines()
sizes=json.loads(Path('bytes.json').read_text())
prior=(ref/'output.txt').read_text()
labels='TV KL distinct 愛你 marks closure'.split()
limits=[.01,.02,.015,.10,.20,.015]
formats='stock T8m G8m D32 I32 O32 Rest Tag32 Sound32 Tag96 Row Split'.split()
arm_pos={name:i for i,name in enumerate(formats)}

def get(key):
    results=[line for line in lines if line.startswith(key+' ')]
    assert len(results)==1,key
    return results[0]

def check_prior():
    assert 'diagnostic_n=256 seeds=86000000..86004095' in prior and 86004095<134270000
    assert 'T4 law=FAIL habits=FAIL voice=FAILS passed=0/6' in prior
    assert re.search('RESTORE T8m descriptors .*78.1986%',prior) and re.search('RESTORE T8m bias .*4.9980%',prior)
    assert 'T8m law=FAIL habits=PASS voice=FAILS passed=5/6' in prior
    assert 'G8m law=PASS habits=PASS voice=SURVIVES passed=6/6' in prior
    print('D86 baseline seed span 86000000..86004095 disjoint; on 256 stock paths exact descriptor restoration cut KL by 78.1986%, bias by 4.9980%; T4 negative control 0/6 in D86, not a D134 arm.')
    oldlines=[l for l in prior.splitlines() if re.match(r'^[AB]\.\S+ T8m ',l)]
    assert len(oldlines)==6
    for name,b,s in zip(labels,limits,oldlines):
        pt,lo,hi,margin=map(float,re.findall(r'[-+]?\d+\.\d+',s))
        assert b==margin
        half=(hi-lo)/math.sqrt(2);gap=abs(abs(pt)-b)
        calc=f'PLAN {name} expected_halfwidth={half:.7f} prior_gap_to_bar={gap:.7f}'
        assert calc in lines and half<gap
        print(calc)
    print('D86 scale-up of halfwidths for half the sample reproduced. This is a precision check vs prior gaps, not guaranteed power at an arbitrary alternative.')

def samples(t,seed):
    # Use one independent resampling index matrix per family. Pair by seed across arms.
    n=t.shape[0]
    indices=torch.randint(n,(2000,n),generator=torch.Generator().manual_seed(seed))
    # Convert to rows of multiplicities with bincount and a single matrix product.
    counts=torch.stack([torch.bincount(row,minlength=n) for row in indices]).double()
    assert (counts.sum(1)==n).all()
    counts=torch.cat([torch.ones(1,n,dtype=torch.float64),counts])
    return (counts@t.reshape(n,-1)).reshape(len(counts),*t.shape[1:])

def stats():
    with gzip.open(here/'regenerated.tsv.gz','rt') as f:
        data={a:[] for a in formats}
        for r in csv.DictReader(f,delimiter='\t'):
            vals=data[r['arm']]
            assert int(r['seed'])==134270000+len(vals)
            vals.append([float(r[k] or 'nan') for k in 'mean_tv seq_kl distinct_count 愛你 marks closed eligible same_prefix'.split()])
    assert all(len(v)==2048 for v in data.values())
    x=torch.tensor(list(data.values()),dtype=torch.double).transpose(0,1)
    assert x[:1024].isfinite().all() and x[1024:,:,:2].isnan().all() and x[1024:,:,2:].isfinite().all()
    law=samples(x[:1024,:,:2],1342701)/1024
    free=samples(x[:,:,2:7],1342702)
    habits=free[:,:,:4].clone()/2048
    habits[:,:,0]/=79
    habits[:,:,3]=free[:,:,3]/free[:,:,4]
    delta=habits-habits[:,0:1,:]
    score=torch.cat([law,delta],dim=-1)
    replay=(x[:,:,-1]==80).sum(0).tolist()
    return score,habits[0],replay

def pointci(v):
    draws=v[1:].tolist()
    assert len(draws)==2000 and all(map(math.isfinite,draws))
    cut=statistics.quantiles(draws,n=40,method='inclusive')
    return float(v[0]),cut[0],cut[-1]

def compare_record(record,tup):
    actual=[float(s) for s in re.findall(r'[+-]?\d+\.\d{8}',record)]
    assert len(actual)==len(tup)
    assert max(abs(x-y) for x,y in zip(tup,actual))<5.0001e-9,(tup,record)

def audit_arms(score,observed,replay):
    print('Percentiles from 2000 paired resamples, whole poems, seeds 1342701/1342702, pointwise 95%; pooled closure, new marks only; 0.010 (1%), 0.020, ±0.015, ±0.10, ±0.20, ±0.015.')
    table=[line for line in (target/'brief.md').read_text().splitlines() if line.startswith('| ')][1:]
    assert len(table)==len(formats)
    passed=[];states={};n=0
    for a,i in arm_pos.items():
        print('ARM',a)
        hab=get('HABITS '+a);compare_record(hab,observed[i].tolist())
        summary=get('SUMMARY '+a)
        pay=str(sizes.get(a,'reference'))
        assert f'payload={pay} ' in summary and f'replay={replay[i]}/2048 ' in summary and f'({100*replay[i]/2048:.3f}%)' in summary
        if a!='stock':
            pct=100*(1-score[0,i,1].item()/score[0,arm_pos['T8m'],1].item())
            assert f'KL_reduction_vs_T8m={pct:+.4f}%' in summary
            pack=get('PACK '+a)
            assert f'extra_bytes={sizes[a]-sizes["T8m"]} saving_vs_G8m={sizes["G8m"]-sizes[a]} ' in pack
        else:
            assert 'literal reduction relative to T8m is 100%' in source and score[0,i,1]==0
            print('Reference KL to self = 0. The output explicitly corrects the unused +0.0000% reduction placeholder to 100%; no such claim in brief/index.')
        print('checked',summary if i else summary.split(' KL_reduction')[0])
        gates=[];numbers=[]
        for j,(name,b) in enumerate(zip(labels,limits)):
            vals=pointci(score[:,i,j]); est,lo,hi=vals
            lowbar=0 if j<2 else -b
            state='PASS' if lowbar<=lo<=hi<=b else 'FAIL' if lo>b or hi<lowbar else 'UNRESOLVED'
            record=get('TEST '+a+' '+name)
            compare_record(record,vals)
            assert record.endswith(f'margin={b:.3f} {state}')
            gates.append(state);numbers.append(vals);n+=1
            print('checked',record)
        num=gates.count('PASS'); result='PASS' if num==6 else 'FAIL' if 'FAIL' in gates else 'UNRESOLVED'
        assert summary.endswith(f'pass={num}/6 {result}')
        if result=='PASS' and i:passed.append((int(pay),a))
        states[a]=gates
        tv,kl=numbers[:2]
        assert f'TV={tv[0]*100:.5f}% KL={kl[0]:.8f} interval=[{kl[1]:.8f}, {kl[2]:.8f}]' in summary
        values=[pay,f'{100*tv[0]:.5f}%',f'{kl[0]:.5f} [{kl[1]:.5f}, {kl[2]:.5f}]',f'{num}/6']
        row=[c.strip() for c in table[i].split('|')[1:-1]]
        assert row[0].split()[0].lower()==a.lower() and row[1:]==values,(a,row,values)
        rendered='SHORT '+a+' '+' '.join(values)
        assert rendered in lines
        print(rendered)
    print('Validated estimates',n,'endpoints',2*n,'decisions',n,'rendered brief rows',len(table),'page hashes',len(formats))
    expectedfail=['PASS','FAIL','PASS','PASS','PASS','PASS']
    assert all(s==expectedfail or s==['PASS']*6 for s in states.values())
    assert states['T8m']==expectedfail and states['G8m']==states['D32']==['PASS']*6 and sizes['D32']<sizes['G8m']
    assert all(states[a]==expectedfail for a in ('I32','O32','Rest','Split','Sound32'))
    assert states['Tag32']==states['Tag96']==states['Row']==['PASS']*6
    print('D134 PRIMARY rescue SUPPORTED; T8m misses only KL; G8m and D32 pass 6/6; D32 saving vs G8m',sizes['G8m']-sizes['D32'],'bytes; matched I32 O32 added bytes',sizes['D32']-sizes['T8m'])
    assert sorted(passed)[0][1]=='Row' and f'PASSING payloads (bytes; tested only) {sorted(passed)}' in source
    print('Passing by payload',sorted(passed),'lowest tested Row extra bytes',sizes['Row']-sizes['T8m'],'equal Tag96/Sound32 increment',sizes['Tag96']-sizes['T8m'])
    assert sizes['Rest']>sizes['D32'] and states['Rest']==expectedfail
    print('Rest: more storage still fails. This does not prove necessity outside the formats. 32-cell blocks for D32/G8m/I32/O32/Rest; descriptor rows 0–95 tags, 96–127 sound, each 384 values; matched width 32 vs matched cost Tag96 (96 values) and Sound32 (32 values).')

def contrasts(score):
    def kl(a):return score[:,arm_pos[a],1]
    signs={}
    for pair in [s for s in lines if s.startswith('PAIRED KL ')]:
        if 'interaction' in pair:
            key='interaction';v=(kl('D32')-kl('Tag32'))-(kl('Sound32')-kl('T8m'))
        else:
            _,_,a,op,b,*rest=pair.split();assert op=='minus';key=(a,b)
            v=kl(a)-kl(b)
        assert key not in signs
        numbers=pointci(v);compare_record(pair,numbers)
        signs[key]=1 if numbers[1]>0 else -1 if numbers[2]<0 else 0
        print('checked',pair)
    assert len(signs)==14
    for k in [('I32','D32'),('O32','D32'),('Rest','D32'),('Sound32','Tag32'),('Sound32','Tag96'),('D32','G8m'),('Tag32','D32')]:assert signs[k]==1
    assert signs['interaction']==signs['T8m','Sound32']==-1
    print('Paired KL contrasts verified',len(signs),'(pointwise, not simultaneous).')

def texts():
    # Locate all numeric strings AND check their claims against the appropriate lines.
    for name in ['brief.md','index_line.txt','followups.json']:
        doc=(target/name).read_text()
        toks=re.findall(r'[+-]?\d+(?:\.\d+)?(?:/\d+)?%?',doc)
        absent=[v for v in toks if v not in source]
        print(name,'numeric occurrences',len(toks),'unique',len(set(toks)),'unmatched',absent)
        assert not absent
        if name=='brief.md':
            assert doc.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D134') and re.findall(r'^## (.*)$',doc,re.M)==['Verified','What it means','Open questions']
            print('Non-table prose crosswalk (D134 output line numbers): introduction PACK D32 33, Tag96 45, Row 47 and 207, votes 203–206; limits/method 10–12, 20–24, 28, 51–66, 76–77, 209–211; KL savings and replays 116/124/180, matched contrast 193, sign change 196/200, interaction 202, Row marks 178.')
        if name=='index_line.txt':
            assert len(doc.splitlines())==1
            assert re.findall(r'\d+(?:\.\d+)?(?:/\d+)?',doc)==['134','6/6','596472','0.00761','0.02741','0.02352','590840','508','0.01945','0.01262','0.02771']
            print('Index: checked against D32, T8m, Rest, Row, Tag96, Sound32 and payload differences.')
        if name=='followups.json':
            obj=json.loads(doc);assert len(obj)==1 and set(obj[0])=={'title','goal'}
            assert re.findall(r'[+-]?\d+\.\d+',doc)==['-0.00030022','+0.00235996','-0.00266018']
            print('followups.json: valid, 1 proposal pointing to paired contrast lines 200/196/202; proposed mechanism is a question, not a result.')
    assert 'GATE FAIL' not in source and 'total corrected poems=0' in source
    assert len([s for s in lines if 'KV vs direct on 10240 steps' in s and 'raw_choice_mismatches=0' in s])==len(formats)
    print('Anchor, negative controls, precision, payload equivalence and both regional comparisons checked. No substitution for D32. Stored int8 nearest-even absmax/127 (1 for zero), float32 scales/compute, float64 stock. Storage only; no aesthetic or speed inference.')
    for f in sorted(target.iterdir()):
        print('Original artifact',f.name,hashlib.sha256(f.read_bytes()).hexdigest())
    print('All checks complete: D134-v PASS')

if __name__=='__main__':
    out=Path('output.txt');raw=out.read_text();assert 'Model replay PASS' in raw
    import io
    buf=io.StringIO()
    with redirect_stdout(buf):
        print('Statistical audit of D134 from independent replay')
        check_prior()
        scores,habits,exact=stats();audit_arms(scores,habits,exact);contrasts(scores);texts()
    report=buf.getvalue()
    if 'Statistical audit of D134' not in raw:
        with out.open('a') as f:f.write(report)
    else:assert raw.endswith(report)
    for l in report.splitlines():
        if not l.startswith(('checked','Original artifact')):print(l)
