"""D77 artifact checks: no model execution. Run with dpy after drafting both text files."""
import sys
sys.dont_write_bytecode=True
import csv, gzip, json, math, re, hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
assert Path.cwd()==HERE

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
log=Path('output.txt').read_text(); lines=log.splitlines()
report=[]

def ok(name,condition):
    assert condition,name
    report.append('PASS '+name)

def close(x,y):return abs(x-y)<1.e-10

def stats(name):
    p=Path(name+'.tsv.gz')
    ok(name+' sufficient statistics sha',sha(p) in log)
    with gzip.open(p,'rt',encoding='utf8') as f:
        reader=csv.reader(f,delimiter='\t'); header=next(reader); rows=list(reader)
    ok(name+' seed order and count', len(rows)==dict(free=2048,fixed=1024,swaps=512)[name] and all(int(row[0])==i+7700000 for i,row in enumerate(rows)))
    cols={k:[float(x) for x in col] for k,col in zip(header[1:],list(zip(*rows))[1:])}
    ok(name+' no invalid cells',all(math.isfinite(x) for col in cols.values() for x in col))
    values={k[:-4]:math.fsum(col)/math.fsum(cols[k[:-4]+'.den']) for k,col in cols.items() if k.endswith('.num')}
    return cols,values

ok('headers and footer','[VERDICT] F EXACT' in log and 'D77 gates PASS' in log and 'Traceback' not in log)
for file in ['analyze.py','order_eval.py','simulate.py','formulas.py','PREREG.md','pages.jsonl.gz']:
    ok(file+' hash in output',sha(file) in log)
orig=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
actual=sha(orig)
ok('weight hash start/end/live',actual=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90' and log.count(actual)>=2)
ok('formula hashes',len(re.findall(r'stored\.sha256 (\w+) recreated\.sha256 \1\b',log))==3 and '49152/49152' in log)
ok('three signed and rounded recipes',log.count('f(log64):32:neg(0)')==2 and 'f(log64):32:sub(0)' in log)
ok('anchor and binary controls','834/1032 = 0.808' in log and log.count('generate strings 4/4')==6 and 'no-op, positive and masking controls PASS' in log)
ok('ritual text',json.dumps(Path('poem.txt').read_text().removesuffix('\n'),ensure_ascii=False) in log)
free,fr=stats('free'); _,fx=stats('fixed'); sc,sw=stats('swaps')
section=fr; nrows=0; names=[]
for line in lines:
    if line.startswith('[FIXED]'):section=fx; names=[]
    if line.startswith('[SWAPS]'):section=sw; names=[]
    if line.startswith('         arm '):names=line.split()[1:];continue
    if names and line.startswith(' ') and line.split() and (line.split()[0]+'.'+names[0]) in section:
        parts=line.split(); a=parts[0]; assert len(parts)==len(names)+1
        for k,x in zip(names,parts[1:]):
            assert abs(float(x)-section[a+'.'+k])<0.00000051,(a,k,x)
        nrows+=1
ok(f'{nrows} displayed table rows vs seed files',nrows>60)
# Independent pure-Python counts on all poems, not torch window code.
seen=set()
with gzip.open('pages.jsonl.gz','rt',encoding='utf8') as f:
    for line in f:
        z=json.loads(line); a=z['arm']; i=z['seed']-7700000; text=z['text']
        assert text.startswith('~') and len(text)==81 and '＊' not in text and 0<=i<2048 and (a,i) not in seen
        if a=='stock' and i<512:
            for k in (1,4,16):
                valid=sum(text[t-k]!=text[t-k-1] for t in range(20,71,10))
                for arm in ('stock','zero0','zero1','zero2'):
                    assert valid==sc[f'{arm}.p{k}.den'][i]
        seen.add((a,i)); text=text[1:]; tandem=set()
        for w in range(2,7):
            for j in range(2*w,81):
                if text[j-2*w:j-w]==text[j-w:j]:tandem.add(j)
        counts={'distinct':len({text[q:q+2] for q in range(79)})/79,'tilde':text.count('~'),'dot':text.count('。'),'aini':text.count('愛你'),'tandem':len(tandem),'copy':z['copy_share'],'close':text.count('。~')}
        for k,v in counts.items(): assert close(v,free[a+'.'+k+'.num'][i]),(a,i,k)
        assert free[a+'.close.den'][i]==text[:-1].count('。') and free[a+'.tandem.den'][i]==80
ok(f'all {len(seen)} writing records, distinct, close, counts, tandem',len(seen)==2048*6)
atten=lambda a,x:1-sw[a+'.p'+x]/sw['stock.p'+x]
A=[fx['stock.H0_one']-fx['zero0.H0_one']>=.2,atten('zero0','1')>=.25,fx['zero0.KL']>fx['zero1.KL']]
B=[fx['stock.H1_mid']-fx['zero1.H1_mid']>=.05,atten('zero1','4')-atten('zero1','1')>atten('zero0','4')-atten('zero0','1'),fx['zero1.KL']>=.001]
C=[fx['zero2.lateCopy']-fx['stock.lateCopy']>=.05,fx['zero2.r_lag']-fx['stock.r_lag']>=3,abs(fx['zero2.topMatch']-fx['stock.topMatch'])<=.10,fr['stock.distinct']-fr['zero2.distinct']>=.02,fr['gate.distinct']<fr['route.distinct']]
for name,tests in zip('ABC',[A,B,C]):ok(name+' verdict',f'{name}: {sum(tests)}/{len(tests)} bars' in log)
count=sum(map(all,(A,B,C))); verdict=('REFUTED','PARTIALLY','PARTIALLY','SUPPORTED')[count]
ok('verdict',f'roles {count}/3: {verdict}' in log)
brief=Path('brief.md').read_text(); index=Path('index_line.txt').read_text()
ok('frontmatter, title and headings',brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D77') and all('\n## '+x+'\n' in brief for x in ['Verified','What it means','Open questions']))
ok('one index line and shared verdict',len(index.splitlines())==1 and verdict in index and verdict in brief)
for name,text in [('brief',brief),('index',index)]:
    numbers=re.findall(r'\d+(?:\.\d+)?(?:e[+-]?\d+)?',text)
    missing=[s for s in numbers if s not in log]
    ok(f'{name} all {len(numbers)} numeric strings in output (missing={missing})',not missing)
    for x in re.findall(r'[+-]?\d+\.\d{4,}(?:e[+-]?\d+)?',text):
        assert x in log,x
ok('no pending claim',all(word not in brief for word in ['pending','interim','TODO']))
message='\n'.join(report)+f'\nALL PASS ({len(report)} checks)\n'
Path('verify.txt').write_text(message,encoding='utf8');print(message,end='')
