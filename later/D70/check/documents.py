"""Document integrity only: audit D70 transcription and rule application. No model or data analysis dependencies."""
import hashlib, json, re
from pathlib import Path
import sys
from datetime import datetime
B=Path('../20261225-burn-D70-brief'); D=Path('../20261225-xmas-D70')
audit=Path('brief.md').exists() and '--corrected' in sys.argv
brief=(Path('brief.md') if audit else B/'brief.md').read_text()
index=(Path('corrected_index_line.txt') if audit else B/'index_line.txt').read_text()
out=(D/'output.txt').read_text(); lines=out.splitlines(); verify=(D/'verify.txt').read_text()
report=json.loads((D/'result.json').read_text())
print('D70-brief-v documents',datetime.now().astimezone().isoformat(),'corrected' if audit else 'candidate')
print('Candidate output.txt exists?', (B/'output.txt').exists(),'Primary receipt:',D/'output.txt')
for f in [Path('PREREG.md'),B/'PREREG.md',B/'brief.md',B/'index_line.txt',D/'output.txt',D/'PREREG.md',D/'PREREG-as-registered.md',D/'analyze.py',D/'result.json',D/'posthoc.py',D/'verify.txt']:
    print(f,hashlib.sha256(f.read_bytes()).hexdigest(),datetime.fromtimestamp(f.stat().st_mtime).astimezone().isoformat())
old=(D/'PREREG-as-registered.md').read_bytes(); newer=(D/'PREREG.md').read_bytes(); stamp=(D/'prereg-stamp.txt').read_text()
assert newer.startswith(old) and all(hashlib.sha256(x).hexdigest() in stamp for x in (old,newer.split(b'## Deviations')[0]))
print('Registration frozen prefix intact, both hashes match. No external timing claim.')
for parent,filename in [(B,'brief.md'),(D,'analyze.py')]:
    assert (parent/('PREREG.md' if parent==B else 'PREREG-as-registered.md')).stat().st_mtime < (parent/filename).stat().st_mtime
print('Completed queue card:',next(x for x in Path('../../queue.md').read_text().splitlines() if x.startswith('- [x] D70 ')).split('COMPLETE')[-1])
print('D69 protocol:',(D.parent/'20261225-xmas-D69/CONSENSUS-PROTOCOL.md').read_text().splitlines()[20])
assert 'ALL PASS' in verify and 'POSTHOC' not in verify
print('Anchor lines',sum('   card ' in l and l.endswith(' ok') for l in lines));assert sum('   card ' in l and l.endswith(' ok') for l in lines)==28
s=report['same_page']; assert s['top targets changed']==s['top targets changed, stripped']==0
assert max(s[k] for k in s if k!='largest Z')<=1e-9
print('Same-page max',max(s[k] for k in s if k!='largest Z'),'displayed %.1e'%max(s[k] for k in s if k!='largest Z'))
assert all(s[x]==0 for x in ['states','pointer scores','pointer scores, stripped','n125','L0H0 weight on ~','states, pointer off'])
limits=[(.6,.044,.044),(.008,)*9,(.015,.015,.057,.057,.148,.191),(.041,)*3,(.02,.0014,.59,.104),(.66,)*3,(.044,.044,.044,.65)]
tol={letter+str(i):x for letter,group in zip('abcdefg',limits) for i,x in enumerate(group,1)}
ratios={}; edges={}; seen=set(); nt=0
for row in brief.splitlines():
    if not re.match(r'^\| [a-g][1-9] ',row):continue
    parts=[x.strip() for x in row.split('|')][1:-1]; key=parts[0][:2]
    assert key not in seen and len(parts)==5
    seen.add(key);entry=report['table'][key]; a,b,di,lo,hi,tm=[entry[k] for k in ['stock','fork','diff','lo','hi','tol']]
    assert tm==tol[key] and b-a==di and -tm<=lo<=hi<=tm and entry['clear_of_zero']==(hi<0 or lo>0)
    assert entry['direct']==entry['fork_on_stock']-a and entry['pages']==b-entry['fork_on_stock']
    dig=len(parts[1].split('.')[-1]); rowdigits=f'{a:.{dig}f} {b:.{dig}f} {di:+.{dig}f} [{lo:+.{dig}f}, {hi:+.{dig}f}] ±{tm:g}'
    n=next(j for j,z in enumerate(lines,1) if z.startswith('  '+key+' ') and '±' in z)
    assert rowdigits==' '.join(parts[1:]) and rowdigits in ' '.join(lines[n-1].split()),(key,parts,rowdigits)
    ratios[key]=abs(di/tm);edges[key]=max(abs(lo),abs(hi))/tm
    print(f'checked candidate/primary L{n}/JSON/register {key} {rowdigits} inside, endpoint fraction={edges[key]:.5f}'); nt+=6
assert set(tol)==seen==set(report['table']);assert report['verdict']=='CONSISTENT'
for d in [ratios,edges]:
    k=max(d,key=d.get);print('largest',('point' if d==ratios else 'endpoint'),k,report['table'][k]['diff'],f'{d[k]:.6%}',f'{d[k]:.0%}')
print('a1 upper',report['table']['a1']['hi'],'matches negative zero after rounding')
print('TABLE VERIFIED',len(seen),'checks',nt,'signed numeric fields',len(limits),'groups, verdict CONSISTENT')
# The citation list is keyed to the documentary draft's line numbers, including direct numerical provenance in the prose.
refs={11:[11],13:[71,76,138,204,205,206,207,208,209,210,211],21:[10,11,158],23:[61,62,63],25:[59,69,71],27:[138,139,141,142,240,241],29:[73,93,206],66:[76],68:[80,107,124,228,229],69:[76,230,231,232,233,234,235,236,237,238],70:[126,128,132],74:[148,149,150,151,152,165,170,171,195],75:[173,194,225,226],76:[198,199],80:[13,14,15,16,17,33,44,49,56,104],81:[7,9,19,20,21,217,218]}
refs[23].append(11);refs[25].append(228)
# Strip IDs but retain numeric tokens in measurements, category counts and seeds.
def tokens(x):
    x=re.sub(r'\[\[.*?\]\]|\b(?:D|P|X|L|n|[a-g])\d+(?:H\d+)?\b|\b\d{8}-[\w-]+|\d{4}-\d\d-\d\d|[a-f0-9]{8}…',' ',x)
    return re.findall(r'(?<![a-zA-Z0-9])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:e[-+]?\d+)?(?!\d)',x)
if not audit:
    for i,txt in enumerate(brief.splitlines(),1):
        if i<=9 or txt.startswith('|') or not tokens(txt):continue
        assert i in refs,(i,txt,tokens(txt))
        block=' '.join(lines[num-1] for num in refs[i]);miss=[v for v in tokens(txt) if v not in tokens(block)]
        print('prose',i,'uses primary lines',refs[i],'; tokens',tokens(txt),'outside local block',miss)
        assert not miss
    indexes=[11,71,76,98,128,173,194,206,226]
    miss=[v for v in tokens(index) if v not in tokens(' '.join(lines[n-1] for n in indexes))]; print('index numbers',tokens(index),'source lines',indexes,'missing',miss);assert not miss
    poem=[l for l in (D/'poem.txt').read_text().splitlines() if l.startswith('~')];assert [x[:x.index('~',1)+1] for x in poem]==re.findall(r'`(~[\u4e00-\u9fff。]+~)`',brief) and poem[0][3:]==poem[1][3:]
    print('Ritual quotes match and suffixes identical.')
assert index.endswith('\n') and len(index.splitlines())==1
print('Source evidence, verbatim from runs/20261225-xmas-D70/output.txt; following text NOT new measurements:')
print(out)
print('End of primary excerpt.')
