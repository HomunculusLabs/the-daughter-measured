"""D182 file integrity, count and literal receipts. dpy check.py after writing the brief."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from collections import Counter,defaultdict
from math import log,exp
import csv,gzip,hashlib,re,json

def table(name):
    with (gzip.open if name.endswith('.gz') else open)(name,'rt',encoding='utf8') as f:yield from csv.DictReader(f,delimiter='\t')

def run():
    log=Path('output.txt').read_text();assert log.endswith('GATES PASS. D182 done.\n')
    for p in ['analyze.py','summarize.py','PREREG.md','measurement.log','sites.tsv','geometry.tsv','holdout.jsonl','pool.tsv','resamples.tsv','counts.tsv','splits.tsv.gz','poem.txt','../20261227-burn-D113/frozen.tsv','~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors']:
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest() in log,p
    poems={}
    for i,line in enumerate(Path('holdout.jsonl').read_text().splitlines()):
        info=json.loads(line);text=info['text'];assert info['seed']==1822727001+i and text[0]=='~' and len(text)==81 and '＊' not in text
        poems[info['seed']]=text[:-1]
    assert len(poems)==2048
    taken=set();sites=defaultdict(list);avail=defaultdict(list)
    for s,t in poems.items():
        for a in t:avail[a].append(s)
    for row in table('sites.tsv'):
        a=row['cue'];i=int(row['seed']);k=int(row['position']);assert 0<=k<80 and (i,k) not in taken and poems[i][k]==a
        taken.add((i,k));sites[a].append(i)
    src=[r['pair'] for r in table('../20261227-burn-D113/frozen.tsv') if r['role']=='original'];assert len(src)==48
    assert set(sites)==set(q[0] for q in src)
    pool=list(table('pool.tsv'));assert [r['pair'] for r in pool]==src+['歲月']
    for row in pool:
        a=row['pair'][0];assert len(sites[a])==min(len(avail[a]),160)
        for k,d in [('all',avail),('selected',sites)]:
            assert len(d[a])==int(row[k]) and len(set(d[a]))==int(row[k+'_pages'])
    print('Digests, fresh stock page manifest and index checks passed:',len(poems),'poems',len(sites),'cues',len(taken),'selected sites')
    scores=defaultdict(Counter);seen=set();pairs=src+['歲月']
    for row in table('splits.tsv.gz'):
        fam,j,pair=row['family'],int(row['panel']),row['pair'];assert pair in pairs and fam in ('real','A','E') and 0<=j<(1 if fam=='real' else 199)
        assert (fam,j,pair) not in seen;seen.add((fam,j,pair))
        if pair not in src:continue
        for mode in ('bare','full'):
            sides=[];cs=scores[mode,fam,j]
            for arm in ['H','N']:
                p,l=[float(row[f'{mode}_{arm}_{x}']) for x in ['P','L']];assert 0<p<1 and 0<l<1
                odds_ratio=p*(1-l)/(l*(1-p));sides.append(int(odds_ratio>=exp(.1))-int(odds_ratio<=exp(-.1)))
                cs['P_'+arm+'win']+=int(odds_ratio>exp(1e-10))
            cs['eligible']+=int(all(sides));cs['F']+=int(sides==[1,-1]);cs['R']+=int(sides==[-1,1]);cs['T']=cs['F']+cs['R']
    assert len(seen)==49*399
    for row in table('counts.tsv'):
        cs=scores.pop((row['mode'],row['family'],int(row['panel'])))
        for k,v in cs.items():assert int(row[k])==v,(row,k,v)
    assert not scores
    print('Endpoint rows:',len(seen),'all clear panel count columns agree with direct odds ratios')
    brief=Path('brief.md').read_text();assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D182') and all('\n## '+h+'\n' in brief for h in ['Verified','What it means','Open questions'])
    assert len(Path('index_line.txt').read_text().splitlines())==1
    docs=['brief.md','index_line.txt']
    if Path('followups.json').exists():
        docs+=['followups.json'];x=json.loads(Path('followups.json').read_text());assert len(x)<=2 and all(set(d)=={'title','goal'} for d in x)
    for name in docs:
        tokens=re.findall(r'[+-]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?:/\d+|%)?',Path(name).read_text());missing=[s for s in tokens if s not in log]
        print(name,'numeric tokens',len(tokens),'missing',missing);assert not missing
    print('D182 mechanical checks passed')
if __name__=='__main__':run()
