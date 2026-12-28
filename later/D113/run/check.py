"""Mechanical artifact/receipt checks only. No model calls. Run as dpy check.py here."""
from pathlib import Path
from collections import Counter, defaultdict
from fractions import Fraction
import csv, math, re, json, gzip, hashlib

def table(path):
    with open(path,encoding='utf-8') as f:return list(csv.DictReader(f,delimiter='\t'))

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify():
    log=Path('output.txt').read_text()
    assert log.endswith('GATES PASS. D113 done. Hashes unchanged.\n')
    for f in ('PREREG.md','analyze.py','frozen.tsv','matches.tsv','features.tsv','trace.tsv','holdout.jsonl','poem.txt','../20261225-burn-D37-repl/fresh-pairs.tsv'):
        assert digest(f) in log,f
    assert digest('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors') in log
    print('Input & output digests and run gates OK')
    p=table('frozen.tsv');tr=table('trace.tsv');matches=table('matches.tsv');old=table('../20261225-burn-D37-repl/fresh-pairs.tsv')
    assert len(p)==len(tr) and len(old)==48
    assert [x['pair'] for x in p if x['role']=='original']==[x['pair'] for x in old]
    assert p[48]['pair']=='歲月' and p[48]['role']=='anchor'
    assert all(i==int(row['row']) and p[i]['pair']==row['pair'] for i,row in enumerate(tr))
    assert len({r['pair'] for r in p})==len(p)
    samples=[json.loads(z) for z in Path('holdout.jsonl').read_text().splitlines()]
    assert len(samples)==2048
    ct={}
    for i,x in enumerate(samples):
        txt=x['text'];assert x['seed']==1132727001+i and txt[0]=='~' and len(txt)==81 and '＊' not in txt
        ct[x['seed']]=Counter(txt[:-1])
    cues=set(r['pair'][0] for r in old)
    reads=sum(sum(cnt[q] for q in cues) for cnt in ct.values())
    print('Panel, sample & seed sequence OK; distinct cue sites',reads);assert str(reads) in log
    ps=defaultdict(list);seen=set()
    with gzip.open('poem_sums.tsv.gz','rt') as fp:
        for z in csv.DictReader(fp,delimiter='\t'):
            s=int(z['seed']);i=int(z['row']);key=(s,i);n=int(z['n']);assert key not in seen and n>0;seen.add(key)
            assert ct[s][tr[i]['pair'][0]]==n
            ps[i].append([n]+[float(z[t]) for t in ('H_P','H_L','N_P','N_L')])
    for i,row in enumerate(tr):
        n,*vals=map(math.fsum,zip(*ps[i]));cue=row['pair'][0]
        assert n==int(row['sites'])==sum(cnt[cue] for cnt in ct.values())
        assert len(ps[i])==int(row['poems'])
        for v,t in zip(vals,('H_P','H_L','N_P','N_L')):assert math.isclose(v/n,float(row[t]),abs_tol=1e-12)
        for arm in ('bareH','bareN','H','I','B','C','D','F','IF','M','MI','MF','N','H_vocab','N_vocab'):
            a,b=[float(row[arm+'_'+k]) for k in 'PL'];g=math.log(a*(1-b)/(b*(1-a)))
            assert abs(g-float(row[arm+'_gap']))<1e-12
        assert abs(float(row['rms_sum'])-float(row['hold_I']))<1e-12
    print('All nonempty poem-row aggregates checked:',len(seen),'; all arms and gaps checked on',len(tr),'rows')
    unique=set();main=defaultdict(list);rec={r['pair']:r for r in tr}
    for z in matches:
        if z['panel']!='primary':continue
        a,b=z['original'];x,y=z['control'];assert a==x and x!=y and a!=b and y not in unique
        assert y not in {r['pair'][1] for r in p[:49]};unique.add(y)
        assert all(1/lim<=float(z['altdivtrue_'+k])<=lim for k,lim in [('countplus1',1.50),('P_in',1.25),('L_in',1.25),('P_out',1.25),('L_out',1.25)])
        main[z['original']].append(z['control'])
    assert len(main)==len(set(x[0] for x in main))
    print('Unique matched cues',len(main),'distinct controls',len(unique))
    def state(q,kind,d):
        pref='bare' if kind=='bare' else '';row=rec[q];a,b=[float(row[pref+t+'_gap']) for t in 'HN']
        if min(abs(a),abs(b))<d or min(abs(a),abs(b))<=1e-10:return -1
        return int(a*b<0)
    for row in table('reference.tsv'):
        if row['panel']!='primary':continue
        kind=row['readout'];d=float(row['margin']);condition=row['base']=='eligible'
        pol=[1];hit=0;rates=[]
        for q,alts in main.items():
            actual=state(q,kind,d);other=[state(u,kind,d) for u in alts]
            if condition:
                other=[x for x in other if x>=0]
                if actual<0 or not other:continue
            hit+=int(actual==1);rates.append(Fraction(other.count(1),len(other)))
            yes=other.count(1)+int(actual==1);no=len(other)+1-yes
            pol=[no*x+yes*y for x,y in zip(pol+[0],[0]+pol)]
        pval=Fraction(sum(pol[hit:]),sum(pol))
        assert hit==int(row['orig_n']) and len(rates)==int(row['sets'])
        assert abs(float(sum(rates)/len(rates))-float(row['paired_control_rate']))<1e-12
        assert abs(float(pval)-float(row['ref_p']))<1e-12 and f'p={float(pval):.6f}' in log
        print(kind,d,row['base'],f'{hit}/{len(rates)}',f'p={float(pval):.6f}','exact count OK')
    for fn in ['brief.md','index_line.txt','followups.json']:
        text=Path(fn).read_text();nums=re.findall(r'[+-]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?:/\d+|%)?',text)
        missing=[x for x in nums if x not in log]
        assert not missing,(fn,missing)
        print(fn,len(nums),'numeric occurrences, all in output.txt')
    assert len(Path('index_line.txt').read_text().splitlines())==1
    assert len(json.loads(Path('followups.json').read_text()))<=2
    brief=Path('brief.md').read_text()
    assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D113') and all('\n## '+s+'\n' in brief for s in ['Verified','What it means','Open questions'])
    print('D113 mechanical checks PASS')

if __name__=='__main__':verify()
