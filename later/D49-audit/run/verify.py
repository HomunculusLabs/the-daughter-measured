"""Final consistency assertions + audit log. No model code. Run after replay.py and analyze.py."""
from pathlib import Path
import re,sys,hashlib,datetime
H=Path.cwd();X=H.parent/'20261225-wave7-D49'; V=Path('~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1');N=V/'Briefs/D49 - steering her into rhyme.md'
W=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
key='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
paths=['replay.txt','curve.txt','reading.txt','streak.txt','sensitivity.txt','provenance.txt'];replay,curve,reading,streak,sens,pr=[(H/p).read_text() for p in paths]
assert sens.rstrip().endswith('DONE')
notes=N.read_text().splitlines(); O=(X/'output.txt').read_text().splitlines(); find=lambda text,s:next(x for x in text.splitlines() if s in x)
assert sha(W)==key and sha(N) in pr and sha(X/'output.txt') in pr and sha(H/'PREREG.md') in pr
assert all(t.rstrip().endswith('DONE') for t in [replay,curve,reading,streak,pr]);assert 'absent as numeric tokens in recovered output []' in pr
assert 'L40-48: all cells exact' in curve and 'L62-66 all cells exact' in reading
assert 'Pushed/lucky shared seeds 0' in reading
for j,k in enumerate([1,2,4,8]):
    row=[c.strip() for c in notes[79+j].split('|')[1:-1]]
    assert row[4] in find(replay,f'x{k} swap ')
    assert ('mean nats=' if k==1 else 'delta=')+row[5] in find(replay,f'500; x{k} ')
for x in ['-0.110 [-0.205, -0.015]','-0.008 [-0.106, +0.088]','-0.167 [-0.290, -0.014]']:
    assert x in reading and x in N.read_text() and x in (X/'output.txt').read_text()
for x in ['1.17 [0.99, 1.34]','0.92 [0.76, 1.11]','3.66 [3.21, 4.23]','1.17 [0.91, 1.47]']:
    assert x in streak and x in N.read_text()
assert '+0.014 [+0.008, +0.020]' in curve
assert all(x in curve for x in ['385 of 2000','1659 of 2011','5 of 2103','52.8% [51.8, 53.9]','46.7% [45.6, 47.8]','58.8%','42.2%','25.5%','2.40','10.54'])
# Decide on the recalculated bounds as recorded, not by looking at D49's verdict string.
def bounds(text):return [float(x.strip()) for x in re.search(r'\[([^\[\]]+)\]',text)[1].split(',')]
rows=[line for line in curve.splitlines() if line.startswith('push-') and 'share |' in line];assert len(rows)==11
bstar=next((float(x.split()[0].split('-')[1]) for x in rows if bounds(x)[0]>=50),None)
p1=bstar is not None and bounds(find(reading,'sense pushed - lucky'))[0]>-.15 and bounds(find(curve,'b4 minus stock distinct'))[0]>-.035
p2=all(max(bounds(find(replay,f'x{k} swap '))[1],bounds(find(curve,f'x{k} share/chance'))[1])<1.5 for k in (2,4))
p3=all(bounds(x)[1]<1.5 for x in [s for s in streak.splitlines() if s.startswith('as coded n=')][:2]);p3strict=all(bounds(x)[1]<1.5 for x in [s for s in streak.splitlines() if s.startswith('strict ABC n=')][:2]);assert p3strict
opened=any(bounds(find(curve,'turned-up-'+str(k)+' '))[0]>=12.4 and bounds(find(curve,f'x{k} share/chance'))[0]>=2 for k in (2,4))
verdict='REFUTED' if opened or bstar is None else 'SUPPORTED' if p1 and p2 and p3 else 'PARTIALLY SUPPORTED'
assert verdict in O[210] and (p1,p2,p3)==(False,True,True)
parts=[f'D49-audit | {H.name} | {datetime.datetime.now().astimezone().isoformat()} | {X.name}',f'Independent rule check (display precision sufficient for all voting bounds): b*={bstar:g} opened={opened} P1={p1} P2={p2} P3-as-coded={p3} P3-ABC={p3strict}: {verdict} {sum([p1,p2,p3])} of 3.', 'Limits: numbers and recorded labels reproducible; masking, causal mediation and unrestricted nulls not certified.', 'Independent table check: 9 push rows, 5 reading rows, 4 sheet rows. 95% intervals, P1 -0.15 / -0.035, P2/P3 ceiling 1.5, opening 12.4% AND 2x at x2 or x4. No verdict weight for x8.', 'Run order via dpy in this directory: replay.py, analyze.py, verify.py. Corrected curve as dated in PREREG.md.']
for f in paths:
    label='independent audit' if f!='provenance.txt' else 'source/chronology checks + marked original excerpts'
    parts.append(f'\n== {f}: {label} sha256 {sha(H/f)} ==')
    parts.extend(f'{f}:{j} {x}' for j,x in enumerate((H/f).read_text().splitlines(),1))
# Audit anchors refer to original text/code by line number; list the relevant sections, not new results.
anchors={'queue.md':'55','STATE.md':'16-17 36 43-44 83-84','N':'11-19 21-34 40-48 50-56 62-74 80-94 96-101 103-116 118-126 128-141 143-159','O':'5-44 49-55 60-80 86-108 121 129-132 139-152 161-177 183-193 200-211 216-224 229-243 248-258 412-425 430-445 450-452','P':'33-41 43-60 63-65 68-82 87-93 95-118 120-143 154-188 189-200 201-223','analyze.py':'44-75 179-196 243-311 319-333 364-431 484-498 509-541 639-652 702-729','report.py':'28-68 89-103 115-141 150-166 185-209 214-226 231-250 273-294','steer.py':'112-120 138-179 188-213','extra.py':'45-64 66-88 112-149 157-172','crosscheck.txt':'43-45','crosscheck2.py':'210-220','crosscheck2.txt':'22-26 44-48','output-first-unblinding.txt':'235-239 429-431','verify.py':'85-99 121-128 162-179'}
parts.append('\n== Source map: file + original line number (N=note, O=original output, P=original PREREG), anchors only ==')
for f,ranges in anchors.items():
    p={'N':N,'O':X/'output.txt','P':X/'PREREG.md','queue.md':H.parent.parent/'queue.md','STATE.md':H.parent.parent/'STATE.md'}.get(f,X/f)
    lines=p.read_text().splitlines(); parts.append(f'{f} sections {ranges}; total lines {len(lines)}')
    for z in ranges.split():
        a,b=int(z.split('-')[0]),int(z.split('-')[-1]);assert b<=len(lines)
        parts.append(' '.join(f'{f}:{i}' for i in range(a,b+1)))
for p in sorted(H.glob('*.py')):parts.append(f'audit source {p.name} {sha(p)}')
parts.append(f'live weights end sha256 {sha(W)} unchanged={sha(W)==key} | PASS numerical reconstruction; see brief.md for substantive qualifications')
(H/'output.txt').write_text('\n'.join(parts)+'\n');print(*parts[:4],parts[-1],sep='\n')
