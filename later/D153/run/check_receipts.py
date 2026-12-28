"""Mechanical integrity checks (not an independent review). dpy check_receipts.py"""
from pathlib import Path
from collections import Counter
import csv, hashlib, math, statistics as st, re, json

def sha(s): return hashlib.sha256(s).hexdigest()
def text(f): return Path(f).read_text(encoding='utf8')
checks=[]
log=text('output.txt')
registered=log.split('EXPLORATORY APPENDIX')[0]
assert sha(registered.encode()) in log and 'END EXPLORATORY' in log
for f in ('analyze.py','reader.py','PREREG.md','supplement.py','ADDENDUM.md','poem.txt','fresh.txt','bank.txt','anchor.tsv','strict.tsv','literal.tsv','direct.tsv','pairs.tsv','label_null.tsv'):
    assert sha(Path(f).read_bytes()) in log, f
checks.append('all source and data hashes listed in output; registered prefix intact')
assert 'D153 VERDICT SUPPORTED 4/4' in registered
assert text('brief.md').startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
assert all(text('brief.md').count('## '+x+'\n')==1 for x in ('Verified','What it means','Open questions'))
assert len(text('index_line.txt').splitlines())==1
fup=json.loads(text('followups.json'));assert len(fup)<=2 and all(set(f)=={'title','goal'} for f in fup)
for path in ['brief.md','index_line.txt','followups.json']:
    nums = re.findall(r'[+]?\d+(?:\.\d+)?(?:/\d+|%)?',text(path))
    missing = sorted({n for n in nums if n not in log})
    checks.append(f'{path} numbers in output: {len(nums)} missing={missing}'); assert not missing,missing

def rows(f):
    with Path(f+'.tsv').open(encoding='utf8') as h:
        return list(csv.DictReader(h,delimiter='\t'))

def equal(x,y): assert abs(x-y)<1e-10,(x,y)

def br(c): return c in '。？！⏎~'

def chinese(c): return '\u4e00'<=c<='\u9fff'

def membership(r,s):
    members=r['members_A']+r['members_B']
    assert len(members)==len(set(members))==int(r['n_A'])+int(r['n_B'])
    assert not set(members)&set(s+r['donor_A']+r['donor_B'])
    assert r['row_A']!=r['row_B']
    return any(d in s for d in (r['donor_A'],r['donor_B']))

pages=text('fresh.txt').splitlines();bank=text('bank.txt').splitlines()
assert len(pages)==2048 and len(bank)==1536
assert all(len(s)==81 and s.startswith('~') for s in pages+bank)
A,L,S,D,P = (rows(f) for f in ('anchor','literal','strict','direct','pairs'))
assert len(A)==1024 and len(L)==len(S)==1536 and len(D)==1519 and len(P)==1375
assert len(set(r['control'] for r in P))==len(P)
assert all(a['seed']==b['seed'] and a['endpoint_index']==b['endpoint_index'] and a['previous_index']==b['previous_index'] for a,b in zip(L,S))
assert len(set(r['seed'] for r in S))==len(S)
assert [r['seed'] for r in S if br(r['follower'])]==[r['seed'] for r in D]
for table in [L,S,D,P]:
    for r in table:
        s=pages[int(r['seed'])-1530867001]
        i,j=map(int,(r['previous_index'],r['endpoint_index']))
        assert br(s[j+1]) and chinese(s[j]) and r['previous']==s[i] and r['follower']==s[i+1]
        assert '~' not in s[i:j] and any(br(c) for c in s[i+1:j])
        seen=membership(r,s[:j]);assert int(r['seen_donor'])==seen
        if table is not L: assert not seen
        if table is P:
            t=bank[int(r['control'])-1530870001]; h,k=int(r['h']),int(r['k'])
            assert s[i]==t[h] and j-i==k-h and br(s[i+1]) and chinese(t[h+1]) and br(t[k+1])
            assert '~' not in t[h:k] and not membership(r,t[:k])
            equal(float(r['diff_loss']),float(r['end_F'])-float(r['end_F_cut'])-float(r['nonfinal_F'])+float(r['nonfinal_F_cut']))
        for pre in (['end_','nonfinal_'] if table is P else ['']):
            J=.5*math.log(float(r[pre+'joint_AA'])*float(r[pre+'joint_BB'])/float(r[pre+'joint_BA'])/float(r[pre+'joint_AB']))
            equal(J,float(r[pre+'J'])); equal(J-float(r[pre+'T']),float(r[pre+'R']))
            if pre+'F' in r:
                equal(float(r[pre+'F'])-float(r[pre+'F_cut']),float(r[pre+'loss']))
                equal(float(r[pre+'score']),float(r[pre+'predecessor'])+float(r[pre+'other_half']))
checks.append('prefix and membership checks pass; all disjoint pair/lag/cue constraints and algebraic identities hold')
# Recalculate the published means and normal intervals from TSV log contrasts using stdlib.
tables={'replayed':A,'literal':L,'strict':S,'direct':D,'matched':P}
count=0
for arm,name,n,ratio,lo,hi in re.findall(r'^(replayed|literal|strict|direct|matched) (\w+) n=(\d+) log=.*?factor=(\S+) 95% CI \[(\S+), (\S+)\]',registered,re.M):
    v=[float(r[name]) for r in tables[arm]];assert len(v)==int(n)
    mu=st.mean(v); half=1.96*st.stdev(v)/math.sqrt(len(v))
    assert [f'{math.exp(x):.6f}' for x in (mu,mu-half,mu+half)]==[ratio,lo,hi],(arm,name)
    count+=1
assert count>50
for x in ('loss','off_loss'):
    num=st.mean(float(r[x]) for r in D); den=st.mean(float(r['F']) for r in D)
    assert f'{num/den:.3%}' in registered
checks.append(f'recomputed {count} effect and interval rows + removal shares; PASS')
checks.append('output.txt sha256 '+sha(log.encode()))
print('\n'.join(checks))
Path('checks.txt').write_text('\n'.join(checks)+'\n',encoding='utf8')
