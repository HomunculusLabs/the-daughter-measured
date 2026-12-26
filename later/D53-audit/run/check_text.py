"""Pure text report lint; no model or analysis."""
from pathlib import Path
import re
s=Path('output.txt').read_text()
for p in ['brief.md','index_line.txt']:
    f=Path(p).read_text(); tokens=sorted(set(re.findall(r'\d+(?:\.\d+)?(?:e[+-]?\d+)?%?',f)))
    missing=[v for v in tokens if v not in s]
    print(p,'tokens',len(tokens),'missing',missing,'lines',len(f.splitlines()))
    print('absent ratio+CI strings',[v for v in re.findall(r'\d+\.\d+ \[\d+\.\d+, \d+\.\d+\]',f) if v not in s]);
    print('unfinished', [term for term in ('PENDING','provisional','in progress','TODO') if term in f]);assert not missing
# Compare results only against the independent side, each claim in its own context, no match against the copied source ledger.
logs={k:Path(v+'.log').read_text().splitlines() for k,v in [('a','audit'),('p','power'),('s','stock'),('w','swaps')]}
source=(Path.home()/'Documents/Main Vault/Briefs/D53 - what brings the cat.md').read_text().splitlines()
def txt(tags):return '\n'.join(logs[z[0]][int(z[1:])-1] for z in tags.split())
# Keys: B line; a=audit, p=power, s=stock and w=swaps. O/P definitions, times, question history and checks have other sources.
claims={15:'a73 a103',19:'a3',21:'a6',22:'a6',23:'a6',26:'s11',46:'a53',47:'a67 a73',48:'a85',49:'w10 w12',50:'w12 w9',51:'a54',52:'w18',53:'a15 a16 a21',54:'a34 a40',55:'a40 a96',56:'a96',58:'a64',59:'a15 a17',62:'a51',63:'a63',64:'a49 s10',66:'a85',67:'w19',68:'w19',69:'a50 a7',70:'a7 a6',71:'w10 a65',72:'a65',75:'s19 s20',76:'s21 s22 s23 s24',77:'a102',78:'s25 s26',79:'a8 a34',80:'a5',81:'a127',82:'a99 a123',85:'a4 p63',103:'a127',105:'a116',111:'a3',112:'s11 s14 s15 s16'}
for j in range(5):
    key=37+j; claims[key]=f'a{67+j} a{73+j} a{[103,106,108,110,112][j]}'
    for value,tag in zip(re.findall(r'\d+\.\d+ \[\d+\.\d+, \d+\.\d+\]',source[key-1]),claims[key].split(),strict=True):assert value in txt(tag)
miss=[]
with open('bindings.txt','w') as f:
    for line,ids in sorted(claims.items()):
        text=re.sub('20261225-wave7-D53|D52|D53','',source[line-1]);check=[]
        for x in re.findall(r'\d+(?:\.\d+)?%?',text):
            if x in ('95%','1.5','98.75%') or (line,x) in [(49,'2'),(49,'10'),(58,'1.6')]:continue
            check.append(x)
            if not re.search(r'(?<![\d.])'+re.escape(x)+r'(?!\d|\.\d|%)',txt(ids)):miss.append((line,x,ids))
        print(f'B:{line} {ids}',check,file=f)
    print('non-result references: rules in P76-91, P93-103; prediction in P138; K count and source metadata in output.txt; B85 prefix in power.log; dated ritual in stock.log.',file=f)
    print('numeric binding failures:',miss,file=f)
print('B result to derived log numeric binding failures:',miss);assert not miss
