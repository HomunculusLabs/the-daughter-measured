"""D176-v scope checks after replay (exploratory, not D176 verdict criteria).
Use campaign dpy scope.py after dpy verify.py. No model or RNG calls.
"""
import csv, math, re, json, hashlib, statistics as st
from pathlib import Path
root=Path.cwd(); assert root.name=='20261227-burn-D176-v'
p=root.parent/'20261227-burn-D176'
base=(root/'output.txt').read_text(); orig=(p/'output.txt').read_text()
assert 'D176-v verification complete' in base and 'Supplementary scope' not in base
for f in p.iterdir():assert hashlib.sha256(f.read_bytes()).hexdigest() in base

def rows(f):
    with (p/f).open(newline='',encoding='utf-8') as h:return list(csv.DictReader(h,delimiter='\t'))

def mean(s,k):return st.fmean(float(x[k]) for x in s)
allrows=rows('sites.tsv');site={r['seed']:r for r in allrows}
matched=[r for r in rows('matched.tsv') if r['method']=='across' and r['sign']=='。']
strict=[r for r in matched if int(site[r['seed_Han']]['prior_dot'])>0]
assert all(int(site[r['seed_sign']]['prior_dot'])>0 for r in matched)
notes=['Supplementary scope checks (D176-v post replay; descriptive only, no change to any decision).']
for name,rr in [('As registered: 。 on case page, matched Han on another first-疼 page',matched),('Exclude controls without a prior 。, retain existing pairs, no rematching',strict)]:
    notes.append(f"{name}: n={len(rr)} T gap {mean(rr,'T_sign')-mean(rr,'T_Han'):+.4f} pp; log-weight gap {mean(rr,'dLogSlot_sign')-mean(rr,'dLogSlot_Han'):+.4f}")
extra,gate,targ,dil=[mean(allrows,'PERSON_'+k) for k in ('extra','G','T','dilution')]
assert abs(extra-gate-targ-dil)<1e-8
for e in [extra,gate,targ,dil]:assert f'{e:+.4f}' in orig
notes.append(f'PERSON +copy vs no-copy extra {extra:+.4f} pp includes gate {gate:+.4f}, targets {targ:+.4f}, dilution {dil:+.4f}. Not gate alone.')
notes.append('A gate lead is about total mixing, not query attribution: gate is affected by changing vocabulary scores even with all pointer scores intact.')
notes.append('Rechecked original artifact digests unchanged. Verification PASS.')
joined='\n'.join(notes)+'\n'
with (root/'output.txt').open('a',encoding='utf-8') as f:f.write(joined)
print(joined,end='')
