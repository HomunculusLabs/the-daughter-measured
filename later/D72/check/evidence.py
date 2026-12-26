"""Line-resolved claim inventory. Run after independent work; no D72 modules imported.
Reference citations in output are separate from independent results. Also validate
protocol identity, file linkage and numerical traceability to the new calculations."""
from pathlib import Path
import hashlib, re, json
from datetime import datetime,timezone,timedelta
p=Path.cwd(); ref=p.parent/'20261225-burn-D72'
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def stamp(path):return datetime.fromtimestamp(path.stat().st_mtime,timezone(timedelta(hours=-5))).isoformat()
source=(ref/'output.txt').read_text().splitlines(); raw='\n'.join(source)
ours=(p/'output.txt').read_text().split('=== Reference evidence')[0]
notes=[]
def say(*a):notes.append(' '.join(map(str,a)))
# Independent estimates in audit_a are logged at higher precision. Match the brief's
# display precision explicitly here (the original output is not used for this).
def one(prefix):return next(x for x in ours.splitlines() if x.startswith(prefix))
rounded=[]
for tag in ['H1 25667 ', '。 16396 ', '~ 9271 ', 'third+ 47856 ']:
    rounded.append(tag+'Δpp '+' '.join(f'{float(x):+.3f}' for x in one(tag).split()[-3:]))
rounded.append('H2 self net and raw '+' '.join(f'{float(x):+.4f}' for x in one('H2 self repeat ').split(' net ')[1].replace('raw Δpp ','').split()))
rounded.append('Internal ~ self %.4f'%float(one('internal ~ ').split()[4]))
for line in [r for r in ours.splitlines() if r.startswith('TVw ')]:
    rounded.append('TVw displayed '+' '.join(f'{float(x):.5f}' if tag=='pos' else f'{float(x):.4f}' for tag,x in zip(line.split()[1::2],line.split()[2::2])))
ours+='\n'+'\n'.join(rounded)+'\n'
say('Verifier A estimates rounded at brief precision:');notes.extend(rounded)
say('=== Reference evidence D72, NOT independent results ===')
for name in ['PREREG.md','anchor_pages.json','analyze.py','atlas.tsv','POSTHOC.md','probe.py','output.txt','crosscheck.py','crosscheck.txt','verify.py','verify.txt','brief.md','index_line.txt','poem.txt']:
    f=ref/name; val=digest(f)
    if name in ['PREREG.md','anchor_pages.json','analyze.py','atlas.tsv','POSTHOC.md','probe.py']:assert val in raw
    say('D72',name,stamp(f),val)
assert raw.count(digest(ref/'PREREG.md'))==2
for earlier,later in zip(['PREREG.md','anchor_pages.json','analyze.py','atlas.tsv','POSTHOC.md','probe.py','output.txt','crosscheck.txt','brief.md'],['anchor_pages.json','analyze.py','atlas.tsv','POSTHOC.md','probe.py','output.txt','crosscheck.txt','brief.md','verify.txt']):assert (ref/earlier).stat().st_mtime<(ref/later).stat().st_mtime
assert 'crosscheck PASS' in (ref/'crosscheck.txt').read_text() and repr((ref/'poem.txt').read_text().rstrip('\n')) in raw
assert raw.count('7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90')==4
assert all(k in raw for k in ['ANCHORS PASS','H1,H2,H3,H4=[False, False, True, True]','DONE','no verdict weight','Unit conversions from rounded shares'])
say('Hash consistency, mtime ordering, anchor, ritual, scored result and posthoc separation checks passed. Not a trusted timestamp.')
# Manually index the lines of evidence and origin of the values, not arbitrary digit substrings.
# The numeric check also looks at identifiers in a separate full-text grep pass.
cites={
 2:([1], 'frontmatter'),4:([1], 'title'),6:([1,187,230,231,232,243,266],'analyze:367-415,417-454,457-464; probe:53-65'),
 10:([59,60,183],'analyze:39-51,68-104,199-207; D42 analyze:32-33,117-133,1014-1016'),
 14:([61,66,67,68,69,77],'analyze:28-29,232-252,276-285,458-462'),16:([230],'analyze:419-445'),
 20:([231],'analyze:427,445-448'),21:([232],'analyze:428,445-449'),22:([233],'analyze:223-225,428,445-450'),23:([234],'analyze:138-141,428,445-448'),24:([236],'analyze:138-141,428,445-448'),
 26:([231,232,237],'analyze:211-219,227-230,423-451'),30:([184],'analyze:367-403'),34:([186],'analyze:386-408'),35:([189,267],'analyze:367-408; probe:53-65'),36:([188,268],'analyze:367-408; probe:53-65'),37:([187,199,266,274],'analyze:367-413; probe:53-65'),38:([192,269],'analyze:367-408; probe:53-65'),
 40:([1,221,222,224,225],'analyze:419-439; D30 output:155,167'),42:([202,207,212,216,217,270,271,272,273],'analyze:385-408; probe:53-65'),
 46:([3,13,14,185,186],'analyze:53-66,399-408; daughter:38-44'),48:([37,58],'analyze:53-57,191-197'),
 50:([78,81,91,107,110,275],'analyze:138-141,227-230,254-323; probe:64-65'),52:([1,46,47,57,134],'analyze:123-130,193-197,340-363'),
 56:([135],'analyze:345-363'),57:([137],'analyze:349-363'),58:([138],'analyze:349-363'),59:([142],'analyze:352-363'),60:([136],'analyze:349-363'),62:([149,151,169,170],'analyze:114-116,346-363'),
 66:([112,113,115,117,123,124],'analyze:123-130,324-331'),67:([125,126,131],'analyze:257-259,269-274,332-337'),
 71:([251,252,253,254,255],'POSTHOC; probe:9-51'),73:([257,259,261],'POSTHOC; probe:9-51'),
 75:([1,4,9,10,78,246,264],'analyze:143-170,290-299,466; crosscheck:57-80; D44 output:229,237,247'),
 79:([1,14,57,58,81,142,187,188,253,255],'interpretation: head identifier, position, QK/OV, K/V comparisons and exploratory swaps')}
num=re.compile(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?')
# Strip only labels for the scoped measurement comparison. They are still counted in the grep audit.
ids=re.compile(r'daughter-eim1|D\d+|L\dH\d|MLP\d|position\.0')
def token_hit(val,s):
    return bool(re.search(r'(?<![\d.])'+re.escape(val)+r'(?!\d|\.\d)',s.replace('..',' ')))
allrefs=set();mismatches=[]; total=0; ngrep=0; cross=[]
for name in ['brief.md','index_line.txt']:
    text=(ref/name).read_text(); vals=num.findall(text); assert all(v in raw for v in vals)
    say(name,'literal grep tokens (identifiers included)',len(vals),'missing=0');ngrep+=len(vals)
    for ln,line in enumerate(text.splitlines(),1):
        if not num.search(line):continue
        if name.startswith('index'):lines,code=[1,187,188,231,232,243,266,268],'index: same H3, H4 and verdict sources'
        else:lines,code=cites[ln]
        allrefs.update(lines); selected=' '.join(source[j-1] for j in lines)
        scoped=num.findall(ids.sub('',line));total+=len(scoped)
        for v in scoped:
            if not token_hit(v,selected):mismatches.append((name,ln,v))
            if not token_hit(v,ours):cross.append((name,ln,v))
        say(f'{name}:{ln}',','.join(scoped) or 'ID-only','=> D72 output.txt',','.join(map(str,lines)),code)
say('literal all',ngrep,'scoped after ID filtering',total,'scoped mismatch',mismatches)
say('Exact-string precision/sign differences vs independent log (check longer decimals and labels):',cross)
for j in sorted(allrefs):say(f'D72 source {j}:',source[j-1])
say('Prior corroboration:')
for task,lines in [('20261224-wave4-D30',[155,167]),('20261224-wave4-D34',[795,801]),('20261224-neon1-D44',[229,237,247])]:
    prior=(p.parent/task/'output.txt').read_text().splitlines()
    for j in lines:say(task,j,prior[j-1])
for code in ['engine.py','audit_a.py','audit_b.py','evidence.py']:say('Verifier code',code,digest(p/code))
say('Weight receipt (independent model log):',one('D72-v B and grid done '))
say('Editorial checker history: initial run stopped on an unmapped L0H0 identifier at brief line 79. Added the citation; no change to prereg, model analysis, thresholds or results.')
print('literal all',ngrep,'scoped',total,'mismatch',mismatches,'different precision',cross)
assert not mismatches
with (p/'output.txt').open('a') as f:print(*notes,sep='\n',file=f)
print('source map appended OK')
