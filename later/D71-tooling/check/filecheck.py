"""Text-only report assembly and literal verification. No model, vector or other computational job."""
from pathlib import Path
import sys,json,hashlib,re,ast
rd=Path.cwd();assert rd.name=='20261225-burn-D71-tooling-v'
source=rd.parent/'20261225-burn-D71-tooling'
base=Path('dispatcher')
# Parse the title and dispatcher path template as data; do not import or run the dispatcher.
lines=(base/'dispatch.py').read_text().splitlines(); cards=(base/'cards.py').read_text().splitlines()
project=ast.literal_eval(lines[12].split('=',1)[1].strip()); spec=re.search(r'card\("(D71-tooling)", "tool", "([^"]+)"',cards[10]);cid,title=spec.groups()
sub=ast.parse(lines[103].strip()).body[0].value.func.value
pat,rep=map(ast.literal_eval,sub.args[:2]); safe=re.sub(pat,rep,title).strip()
assert ' - {title}' in lines[104] and '{PROJ}/Briefs/{name}.md' in lines[105]
dest=project+'/Briefs/'+cid+' - '+safe
print('dispatcher target',repr(dest))
parts=['D71-tooling-v | independent verification (text receipts, no corpus release)','Verifier directory '+str(rd),'Source directory '+str(source)]
for f,end in [('audit.log','INDEPENDENT NUMERIC CHECKS PASS'),('boundary.log','ends after line 53'),('replay.log','PASS replay byte-for-byte')]:
    s=Path(f).read_text();assert end in s
    parts.extend(['----- '+f+' -----',s.rstrip()])
nll=re.search(r'stock token-weighted NLL ([0-9.]+).*scrambled Han NLL ([0-9.]+)',parts[4]); bounds=re.search(r'independent stock NLL length-stratified (\[.*?\])',parts[4]); lo,hi=json.loads(bounds[1]);orig,perm=map(float,nll.groups())
parts.extend(['----- Display precision; see audit.log above for exact readings -----',f'Token-weighted NLL {orig:.3f} vs shuffled {perm:.3f} nats; gate [{lo:.3f}, {hi:.3f}]'])
replay=Path('replay.log').read_text()
parts.append('----- Independent interpretation of the replay log (no use of worker band() or census()) -----')
for label,c,arm in [('high','唱','S'),('mid','妹','S'),('rare','貓','S'),('unknown','＊','S'),('zero','幸','T'),('frame','~','S')]:
    table=source/('census_targets.tsv' if arm=='S' else 'twin_targets.tsv'); t=next(int(line.split('\t')[3]) for line in table.read_text().splitlines() if line.split('\t')[2]==c)
    low=high=t
    def accept(n):return n==t if c=='~' or t==0 else abs(n-t)<=1 if t<20 else abs(n-t)*100<=t*(20 if t<100 else 10)
    while low and accept(low-1):low-=1
    while accept(high+1):high+=1
    found=json.loads(re.search('PASS '+label+'-equal-N-boundary (.*)',replay)[1]); want={str(n):'accept' if accept(n) else 'block' for n in (low-1,low,high,high+1) if n>=0}
    assert found==want;parts.append(f'PASS {label} {c} {t} [{low}, {high}] {want}')
if '--challenge' in sys.argv:
    s=Path('challenge.log').read_text();assert 'CHALLENGE COMPLETE' in s;parts.extend(['----- challenge.log -----',s.rstrip()])
parts.extend(['----- D69 cross-check: failed first boundary assumption, not a gate change -----',Path('provenance.log').read_text().rstrip(),Path('NOTES.md').read_text().rstrip()])
parts.extend(['----- Index destination, derived from dispatch.py without executing it -----',cards[10],lines[12],*lines[103:106],lines[191],lines[192],dest+'.md','Original index destination: '+(source/'index_line.txt').read_text().partition('[[')[2].partition('|')[0]])
parts.extend(['----- Relevant source lines -----'])
for file,start,end in [('calibrate.py',83,85),('probe.py',7,9),('admit.py',90,95),('admit.py',110,113),('pack.py',67,69),('gates.py',85,98)]:
    parts.extend([f'{file} lines {start}-{end}',*(source/file).read_text().splitlines()[start-1:end]])
parts.extend(['----- Worker dispatch chronology (scope: this campaign only) -----',*[s for s in (base/'dispatch.log').read_text().splitlines() if ' D71-tooling ' in s or ' LAUNCH D71-tooling-v ' in s]])
parts.extend(['----- Source identities at close -----'])
for f in [source/'brief.md',source/'index_line.txt',source/'output.txt',source/'MANIFEST.sha256',Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'),Path('PREREG.md')]:
    sha=hashlib.sha256(f.read_bytes()).hexdigest();assert sha in parts[4];parts.append(str(f)+' sha256 '+sha)
text='\n'.join(parts)+'\n'
Path('output.txt').write_text(text)
verdict=json.loads(Path('VERDICT.json').read_text());assert set(verdict)=={'verdict','notes'} and verdict['verdict']=='FIX' and verdict['notes']
assert all(('## '+title) in Path('brief.md').read_text().splitlines() for title in ['Verified','What it means','Open questions','Verification'])
index=Path('corrected_index_line.txt').read_text();assert len(index.splitlines())==1
assert index.partition('[[')[2].partition('|')[0]==dest,repr(index)
for file in ('brief.md','corrected_index_line.txt','VERDICT.json'):
    words=re.findall(r'[a-f0-9]{64}|[0-9a-f]{8}(?=…)|\d+(?:,\d{3})*(?:\.\d+)?%?',Path(file).read_text()); absent=[w for w in words if w not in text]
    print(file,'numeric/hash strings',len(words),'absent from output.txt',absent);assert not absent
print('PASS: verdict JSON, complete replacement, single corrected index line, report numbers, source identities.')
