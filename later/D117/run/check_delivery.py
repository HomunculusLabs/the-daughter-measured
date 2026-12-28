"""Run with dpy check_delivery.py after analysis. Verifies local artifacts, not a fresh reader."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from collections import defaultdict,Counter
import re, csv, hashlib, json, itertools
from fractions import Fraction

def text(p):return Path(p).read_text()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def check():
    assert Path.cwd()==Path(__file__).resolve().parent
    out=text('output.txt'); brief=text('brief.md'); line=text('index_line.txt')
    assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D117')
    assert re.findall('^## (.+)$',brief,re.M)==['Verified','What it means','Open questions']
    assert len(line.splitlines())==1 and line.startswith('D117')
    # The code for the design simulation is pinned in the draw manifest. Its report is pinned in both.
    assert json.loads(text('draw.json'))['files']['power.py']==sha('power.py')=='894b304a4a7e7fb9ee518e31ad375a92fa0a98c3a3af2f1a65e36cfca20358b1'
    for path in ['PREREG.md','analyze.py','POWER.txt','prepare.py','readers.sh','key.json','draw.json','locked.json','anchor.json','poem.txt','ledger.tsv','registered_output.txt']:
        assert sha(path) in out,path
    for path in ['brief.md','index_line.txt']:
        nums=re.findall(r'[+\-]?\d+(?:\.\d+)?(?:[eE][+\-]?\d+)?(?:/\d+)?%?',text(path))
        bad=[x for x in nums if not re.search(r'(?<!\d)'+re.escape(x)+r'(?!\d)',out)]
        print(path,'numbers',len(nums),'missing',bad)
        assert not bad
    used=set(); byid=defaultdict(dict); table=defaultdict(Counter)
    with open('ledger.tsv') as inp:
        for row in csv.DictReader(inp,delimiter='\t'):
            tag=row['task']; reader=row['reader']; arm=row['true_arm']; i=int(row['order_id']); seed=int(row['seed']); z=row['response']
            assert (tag,reader,i) not in used;used.add((tag,reader,i))
            assert reader not in byid[tag,seed,arm];byid[tag,seed,arm][reader]=z
            if tag=='A' and z=='2':table[row['instruction'],reader][arm]+=1
    assert len(used)==6*(240+96)+2*240
    assert {(s,a) for t,s,a in byid if t=='A'}=={(s,a) for t,s,a in byid if t=='G'}
    assert all(len(z)==(2 if t=='G' else 6) for (t,s,a),z in byid.items())
    assert len({s for t,s,a in byid})==336
    groups=defaultdict(list)
    for (g,j),c in table.items():groups[g].append(Fraction(c['F']-c['S'],120))
    assert set(groups)==set('RVL') and all(len(x)==2 for x in groups.values())
    gs={g:sum(x)/2 for g,x in groups.items()}
    allt=groups['R']+groups['L']; diff=gs['L']-gs['R']
    draws=[sum(pair)-sum(allt)/2 for pair in itertools.combinations(allt,2)]
    p=sum(abs(z)>=abs(diff) for z in draws)/len(draws)
    print('Raw ledger L-R, pp',float(100*diff),'two-sided session p',p)
    assert ('L-R '+f'{float(diff*100):+.2f}'+' pp | crossed') in out and f'Conditional exact two-sided p={p:.4f}' in out
    session_ids=[]
    for j in (text('grade.order')+text('guess.order')).split():
        m=re.search(r'^Session: (\S+)',text('logs/'+j+'.log'),re.M);assert m,j
        session_ids.append(m.group(1))
    assert len(set(session_ids))==len(session_ids)==8
    for rec in ['draw.json','locked.json']:
        obj=json.loads(text(rec))
        for field in ('marks','files','pins'):
            for path,v in obj.get(field,{}).items():assert sha(path)==v,(rec,path)
    print('PASS all file, join, count and headline checks; unique session IDs',len(session_ids))
if __name__=='__main__':check()
