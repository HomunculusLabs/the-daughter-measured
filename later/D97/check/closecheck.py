"""Recheck numeric references in context, verify provenance, append new receipts. No model load; use dpy."""
from pathlib import Path
import hashlib, re, csv, json, time
here=Path.cwd(); assert here.name=='20261225-burn-D97-v'
parent=here.parent/'20261225-burn-D97'
weight=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
sha=lambda b:hashlib.sha256(b).hexdigest()
def s(fn):return (parent/fn).read_text()
out=s('output.txt');rows=['']+out.splitlines();new=Path('dispatch.log').read_text()
lines=[]
def log(*fields): lines.append(' '.join(map(str,fields)))
log('New dispatch documentary audit',time.strftime('%F %T %z'),'D97-v')
prev=Path('output.txt').read_text();prior=prev.split('\nD97-v new verification ',1)[0]
assert sha(prior.encode())=='77f4c46c6d4d49a945d5e9607d445f95a794c768a005ea6912acb3eb7180ef67'
assert sha((Path('dispatch-pre.md')).read_bytes()) in new
assert sha(Path('PREREG.md').read_bytes()) in new
priorpre=Path('dispatch-pre.md').read_bytes().split(b'\n## 2026-12-25 22:00 EST')[0]
assert sha(priorpre) in prior
log('Earlier verification retained: output prefix',sha(prior.encode()),'registration',sha(priorpre),'verdict archive',sha(Path('prior-verdict.json').read_bytes()))
for f in ['PREREG.md','dispatch.py','dispatch_rh.py','diagnostic-prereg.md','challenge.py','fresh.txt']:
    digest=sha(Path(f).read_bytes());assert digest in new;log('verifier',f,digest)
for f in ['PREREG-as-registered.md','PREREG.md','analyze.py','donors.tsv','blocked-output.txt','brief.md','index_line.txt','output.txt']:
    digest=sha((parent/f).read_bytes());log('D97 source',f,digest)
    if f not in ['brief.md','index_line.txt','output.txt']:assert digest in out
    assert digest in prior
assert '## Verified' in s('brief.md') and '## What it means' in s('brief.md') and '## Open questions' in s('brief.md')
assert 'tags: [daughter-eim1, brief, runner-astra]' in s('brief.md') and len(s('index_line.txt').splitlines())==1
assert s('donors.tsv') in out and repr(s('poem.txt').removesuffix('\n')) in out
assert out.count(sha(weight.read_bytes()))>=2 and sha(weight.read_bytes()) in new
assert s('verify.txt').endswith('ALL PASS (38 checks)\n')
initial=s('PREREG-as-registered.md');final=s('PREREG.md');blocked=s('blocked-output.txt')
assert final.startswith(initial+'\n### 2026-12-25 20:23 EST') and sha(initial.encode()) in blocked
assert all(q in out for q in blocked.splitlines() if q.startswith('W '))
assert 'R independent direct KL FAIL' in blocked and 'R stock=' not in blocked
assert [r for r in blocked.splitlines() if 'H macro' in r]==[rows[18]] and rows[18].startswith('Registered bars')
assert not any(r.startswith(('H:', 'H macro', 'H micro', 'H improved')) for r in blocked.splitlines())
log('2026-12-25 closecheck.py initial stop: substring H macro also occurs on the printed threshold line (blocked-output.txt:16). Verified the sole hit is exactly the declared bars, not results. Refined documentary check only.')
# Semantically drop only the later logging statements and the redundant literal fork checker, back out its indexing fix.
oldcode=[]
for line in s('analyze.py').splitlines(keepends=True):
    if line.strip().startswith(("print('Original registration sha256'", "print('First attempt stopped:", 'explicit=0.', '# Cross-check this same KL', 'refs=[(m,int(I[j]))','pv=t.stack(', 'pv=pv/', 'explicit=max(explicit,', "gate('R direct materialized KL forks'")): continue
    if line.strip().startswith('picks='):line=line.replace('M+1+j,2*M+1+j','M+2+j,2*M+2+j')
    oldcode.append(line)
oldsha=sha(''.join(oldcode).encode());assert 'analyze.py sha256 '+oldsha in blocked
log('Reversing only check indices, direct check and provenance restores stopped code hash',oldsha)
log('Original registration is exact prefix with dated deviation. All W result lines identical; 5.541e+00 KL check failure before R or H aggregate. No scoring edits.')
gates=[r for r in rows if r.startswith('GATE ')];assert len(gates)==14 and all(' PASS ' in r for r in gates)
assert 'maximum KL error 8.438e-15' in rows[37] and '8.438e-15' in s('brief.md')
log('Source gates',len(gates),'/ 14 PASS; literal KL max 8.438e-15 is the original diagnostic, not the verifier residual.',rows[-1])
assert 'ties within 1e-10' in initial and 'tolerance 1e-9' in initial
log('Thresholds per PREREG: tie 1e-10; direct probability/log tolerance 1e-9; 75% improved, 40% mean reduction, median beaten 0.90, permutation p<=0.005. H each macro >0.10 nats, both improve >50%.')
assert 'heldcheck.mjs:' in new
log('Text census code',sha(Path('heldcheck.mjs').read_bytes()))
# Finer roles than a global grep: align tokens with the original report and compare to the saved mapping as a separate check.
rx=r'[+\-]?\d+(?:\.\d+)?(?:e[+\-]?\d+)?%?'
for fn in ('brief.md','index_line.txt'):
    joined=[]
    for i,paragraph in enumerate(s(fn).splitlines(),1):
        labels=re.findall(rx,paragraph)
        if not labels: continue
        prefix=f'{fn}:{i} -> source output.txt:'
        aligns=[r for r in prior.splitlines() if r.startswith(prefix)]
        assert len(aligns)==1
        loc,claimed=aligns[0][len(prefix):].split(' | ')
        assert labels==claimed.split()
        relevant=[rows[int(z)] for z in loc.split(',')]
        for v in labels:
            assert any(v in r for r in relevant),(fn,i,v)
        joined.extend(labels)
    log('Context map rechecked',fn,'tokens',len(joined),'distinct',len(set(joined)),'missing 0')
# Check ordered probe table in both texts: exact names, direction, stock / transplanted / real.
targets='愛聽名歲花我';want='你見字月兒愛'
for d,c in zip(targets,want):
    br=next(row for row in s('brief.md').splitlines() if row.startswith('| `') and f'| {d} |' in row)
    vals=re.findall(r'\d+\.\d+%',br);assert len(vals)==3
    for val,arm in zip(vals,['stock','full','real']):
        for data in [out,new]:
            row=next(z for z in data.splitlines() if z.startswith(f'{d} {arm} '));assert val in row and f'P({c}|' in row and (f'{d})' if arm=='real' else '貓)') in row
    log('probe table',d,c,*vals)
assert new.count('weights after ')==3 and 'W PASS' in new and 'R PASS' in new and 'H PASS' in new and 'rounding or worse' not in new
for label in ['W','R']:
    for term in ['stock','full','recovered','10 rivals','off-diagonal','tag']:
        assert any(k.startswith(label+' ') and term in k for k in new.splitlines())
assert '3/3 W=True R=True H=True' in rows[-1]
log('First dispatch_rh.py attempt stopped at dispatch.py:117 on raw R_best argmin (AssertionError) before H. See PREREG.md dated 22:10 EST. Original verifier sources retained:',sha(Path('dispatch-first.py').read_bytes()),sha(Path('dispatch_rh-first.py').read_bytes()))
assert 'R vocabulary tie-break labels match for all 374' in new
log('All 374 donor rows checked W/R/H. Numeric fields agree at printed precision; best labels checked with identical cards tied in vocabulary order. Both full matrices and 28320 direct paired substitutions. Decisions: W R H PASS 3/3 SUPPORTED.')
for row in new.splitlines():
    if row.startswith('direct-path '):
        ratio,difference,se=map(float,re.search(r'relative (\S+)x absolute difference (\S+) paired SE (\S+)',row).groups())
        log('Descriptive contrast from printed direct-path values:',row.split()[1],f'relative change {100*(ratio-1):+.2f}%, absolute difference {difference/se:+.2f} paired SEs. Not an equivalence test.')
log('Live weight unchanged',sha(weight.read_bytes()),'end of dispatch audit')
log('Additional diagnostics have no weight in the registered verdict. No external edits.')
block=new+'\n'+'\n'.join(lines)+'\n'
if prev==prior:
    with open('output.txt','a') as stream:stream.write(block)
else:
    assert prev.startswith(prior+new) and all(l in prev for l in lines[1:])
print('\n'.join(lines))
