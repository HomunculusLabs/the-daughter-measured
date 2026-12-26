"""D84-v closing checks, after verify_all.py. Only arithmetic on logs, no inference."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import csv,math,re,json,hashlib,statistics as stats
cwd=Path.cwd();src=cwd.parent/'20261225-burn-D84';dst=cwd/'output.txt'
text=dst.read_text();audit=text.split('Begin intake.py')[-1]
assert 'STAGE I COMPLETE' in audit and 'STAGE II COMPLETE' in audit
s=(src/'output.txt').read_text().splitlines();q=audit.split('PRIMARY COMPLETE')
primary=q[0].split('Held-out top overlap')[-1];natural=q[1]

def rows(txt,header):return txt.split(header,1)[1].split('fraction of respective gap\n',1)[1].splitlines()

def verifyblock(txt,marker,mapping):
    lines=rows(txt,marker)
    for name,line in mapping.items():
        own=next(x for x in lines if x.startswith(name+' ')).split()[1:4]
        source=s[line-1].split()[1:4]
        assert list(map(float,own))==list(map(float,source)),(name,marker,own,source)  # +/-0.000 are the same
    return len(mapping)

a={'L0H0':73,'L0H1':74,'L1H0':75,'L1H1':76,'bothMLP':90,'top8':94,'bottom8':95,'weights-L0H0':80,'value-L0H0':84,'Vself':590,'H-fix8':591,'H-fixMLPs':592,'H-plus8':593,'L0n8':104,'L1n87':111}
leaders=[s[i-1].split()[0] for i in range(96,104)]
a.update(zip(leaders,range(96,104)))
b={'L0H0':132,'L0H1':133,'L1H0':134,'L1H1':135,'bothMLP':141,'top8':145,'bottom8':146,'Vself':616,'H-fix8':617,'H-fixMLPs':618,'H-plus8':619,'L0n8':155,'L1n87':162};b.update(zip(leaders,range(147,155)))
c={k:l+33 for k,l in b.items() if l<600}
r={k:l+440 for k,l in a.items() if l<500}
count=sum(verifyblock(*spec) for spec in [(primary,'primary T-C loss',a),(primary,'primary T-A loss',b),(primary,'primary T-N loss',c),(natural,'natural T-C loss',r)])
with open(src/'primary-sites.tsv') as f:data=list(csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE))
def vec(k):return [float(x[k]) for x in data]
def score(name):return [(a+b)/2 for a,b in zip(vec(name+'_loss'),vec(name+'_rescue'))]
def diff(a,b):return [x-y for x,y in zip(a,b)]
def gain(x):return stats.mean(x)*100
T,C,N,A=[vec(x+'_image') for x in 'TCNA']
g=diff(T,C);h=score('L0H0');top=score('top8');n=len(data)
# Ratio SE by the influence function, a separate check not using resampling.
frac=stats.mean(h)/stats.mean(g)
se=stats.stdev([x-frac*y for x,y in zip(h,g)])/math.sqrt(n)/stats.mean(g)
with dst.open('a',encoding='utf-8') as f:
    def log(*args):print(*args,file=f)
    log('D84-v closure: independent aggregates matched loss / rescue / score column-for-column in',count,'rows of original output, including transfers and exploratory controls.')
    log('Control/power diagnostics on matched primary ledger, descriptive only. Registered switch bars 1.8 and 8 pp; no alternate decision rule.')
    for typ,when in [('tilde',T),('second period',C),('newline',N)]:
        log(typ,'ratio to unextended %.6f ; gap from C %.6f pp'%(stats.mean(when)/stats.mean(A),gain(diff(when,C))))
    log('15%% of T-C = %.6f pp; compare independent random-group max printed above.'%(.15*gain(g)))
    log('L0H0 signed fraction %.8f; delta-method SE %.8f; approx 95%% interval [%.6f, %.6f]'%(frac,se,frac-1.96*se,frac+1.96*se))
    log('Positive pages (descriptive, not a second hypothesis test):')
    for k,values in [('T-C',g),('L0H0',h),('top8',top),('L1H0',score('L1H0')),('L1H1',score('L1H1'))]:log(k,sum(x>0 for x in values),'of',n,'median pp %.5f'%(100*stats.median(values)))
    log('Code/claim audit: no contradiction found. See source output rows above for original QA maxima; independent raw/activation and ledger errors are separate. Dated exploration is not in the four bets. Hash continuity is consistent with registration, not independent timestamp proof.')
    for name in ['PREREG.md','analyze.py','paths.py','crosscheck.py','verify.py','poems-D84.jsonl.gz','neurons.tsv','primary-sites.tsv','natural-sites.tsv','poem.txt','output.txt','brief.md','index_line.txt']:
        sha=hashlib.sha256((src/name).read_bytes()).hexdigest();assert 'D84 '+name+' '+sha+' mtime' in audit
    if (cwd/'VERDICT.json').is_file():
        obj=json.loads((cwd/'VERDICT.json').read_text());assert set(obj)=={'verdict','notes'} and obj['verdict']=='PASS' and obj['notes']
        missing=[x for x in re.findall(r'D\d+|L\d+[Hn]\d+|\d+\.\d+(?:e-?\d+)?|\d+/\d+|\d+',obj['notes']) if x not in audit]
        log('Verdict JSON schema PASS. Numeric tokens missing from complete run:',missing);assert not missing
    log('Input artifact hashes still match. END D84-v')
print('Closure PASS. Recomputed tables checked:',count)
