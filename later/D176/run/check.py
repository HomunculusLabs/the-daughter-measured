"""Artifact and numerical-receipt checks. No model evaluation or review decision.
Run after writing using campaign dpy check.py from run directory.
"""
import csv, gzip, json, re, math, hashlib
from pathlib import Path
from statistics import mean

def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(path):
    with open(path,encoding='utf8',newline='') as f:return list(csv.DictReader(f,delimiter='\t'))

def end(x):return Path(x).read_text(encoding='utf8')
log=end('output.txt');assert log.endswith('ALL CHECKS PASS\n')
meta=json.loads(end('ready.json'));assert meta['count']==32000
for path in ('prepare.py','PREREG.md','analyze.py','sites.tsv','prior_pairs.tsv','matched.tsv','poems.jsonl.gz','poem.txt','d26_draw.py'):
    assert sha(path) in log,path
assert sha(Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors') in log
sites=rows('sites.tsv'); S={int(r['seed']):r for r in sites};assert len(sites)==len(S)
texts={}
with gzip.open('poems.jsonl.gz','rt',encoding='utf8') as f:
    for i,line in enumerate(f):
        seed,s=json.loads(line); assert seed==2176100001+i
        if '疼' in s[:-1]:texts[seed]=s[:s.index('疼')+1]
assert set(texts)==set(S) and i+1==meta['count']
for seed,s in texts.items():
    x=S[seed];assert json.loads(x['prefix_JSON'])==s and int(x['position'])==len(s)-1
    assert int(x['prior_dot'])==s.count('。')
    g0,g1=[float(x[k])/100 for k in ('g0','g1')]
    for c in ('dot','PERSON'):
        def f(k):return float(x[c+'_'+k])
        for a,g in enumerate((g0,g1)):
            v,r=f('v'+str(a)),f('r'+str(a));assert abs(v*(1-g)+g*r-f('p'+str(a)))<1e-8
        # Average along both product orders directly (no midpoint code).
        dv=f('v1')-f('v0');dr=f('r1')-f('r0')
        V=(dv*(1-g0)+dv*(1-g1))/2
        G=((f('r1')-f('v1'))*(g1-g0)+(f('r0')-f('v0'))*(g1-g0))/2
        T=(g0*dr+g1*dr)/2
        assert max(abs(f(k)-v) for k,v in [('V',V),('T',T),('G',G),('dp',V+G+T),('extra',V+G+T-dv),('grossExtra',max(0,-(V+G+T))-max(0,-dv))])<1e-8
        assert abs(f('restoreQ')+f('dp')-f('patch101'))<1e-8
        assert abs(f('restoreK')+f('dp')-f('patch110'))<1e-8
for c,label in [('dot','。'),('PERSON','PERSON')]:
    for key in 'dp dv V G T p0 p1 extra grossExtra TQ TK'.split():
        u=mean(float(r[c+'_'+key]) for r in sites)
        assert f'ALL {label} {key} {u:+.4f} [' in log
used={};matched=rows('matched.tsv')
for x in matched:
    a,b=int(x['seed_sign']),int(x['seed_Han']);sign=x['sign'];c=x['Han'];method=x['method']
    s,t=texts[a][:-1],texts[b][:-1]; key=(method,sign)
    assert int(x['pos_sign'])==len(s) and int(x['pos_Han'])==len(t)
    assert s.count(sign)==t.count(c)==int(x['count_sign'])==int(x['count_Han'])>0
    l1,l2=len(s)-s.rindex(sign),len(t)-t.rindex(c)
    assert (l1,l2)==(int(x['lag_sign']),int(x['lag_Han']))
    assert not used.setdefault(key,set()).intersection({a,b});used[key].update({a,b})
    if method=='across':assert a!=b and l1==l2 and abs(len(s)-len(t))<=12
    else:assert a==b and abs(l1-l2)<=3
    if sign=='。':assert float(x['T_sign'])==float(S[a]['dot_T'])
used=set();pairs=rows('prior_pairs.tsv')
for x in pairs:
    i,j=int(x['seed_yes']),int(x['seed_no']);s,t=texts[i],texts[j]
    assert '。' in s and '。' not in t and abs(len(s)-len(t))==int(x['gap'])<=2
    assert not used.intersection({i,j});used.update({i,j})
print('Ledger checks passed:',len(sites),'sites,',len(matched),'matched rows,',len(pairs),'position pairs.')
for file in ('brief.md','index_line.txt'):
    s=end(file)
    if file=='brief.md':
        assert s.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
        assert s.count('## Verified')==s.count('## What it means')==s.count('## Open questions')==1
    else:assert len(s.splitlines())==1
    nums=set(re.findall(r'[+-]?\d+(?:\.\d+)?',s));missing=sorted(x for x in nums if x not in log)
    print(file,'distinct numeric strings',len(nums),'missing in output.txt',missing)
    assert not missing
print('All numeric strings and artifact format checks passed.')
