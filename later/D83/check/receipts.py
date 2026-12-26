"""Generate D83-v/output.txt. Read-only with respect to the worker's run.
Run using the campaign dpy after the three log-producing jobs.
"""
import sys,re,json,hashlib,itertools
from pathlib import Path
from collections import Counter
sys.dont_write_bytecode=True
src=Path('../20261225-burn-D83')
assert src.is_dir() and Path.cwd().name=='20261225-burn-D83-v'
def digest(data):return hashlib.sha256(data).hexdigest()
def sha(path):return digest(Path(path).read_bytes())
def original(name):return (src/name).read_text()
manifest={
 'PREREG.md':'30229542d68491fafe0eead02b1f73a6fa21f238ae7589fe98d9563cf5edfe46',
 'analyze.py':'cbe9959623b613b984fb801dbaac28a8bd3b8358a26dfb9133fa6fb9b2f18fea',
 'circuit.py':'4e87a128b4281640223d11103c996220f62d92766b993976b72cbd05519f8fd9',
 'pages.py':'dfc01c1f0f125a810c4608f7f8c4f344b65b91ced405d5a57ad8098c2ab0fe76',
 'focus83.py':'ccd68c08430c397cd4a8a9164e906bc6eafa5b6820e4fe6adc860d2b810a1c6c',
 'extras.py':'70727ea74e10fd7d2ce27c4d563a61cfb2bd7802fb4132ad787597880308ad25',
 'stock.jsonl':'647239e362b3c5efc3c2c7b89f404da385e0d2bd01de1c7fb4f122886e17f71d',
 'output.txt':'41881e3e8c6c3a896f6952c1b40e4934c657711b7552a167aa1bc99a7788fa5f',
 'brief.md':'857e18c553985d047a4aace0d4c6aec15b4f0ca2597872c9df3cb2e3b7f74943',
 'index_line.txt':'fb99835f316535277d063256e583f0481cd6cb0f55b0eac67cc20424c0d4fbf4'}
model=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
ms=sha(model); assert ms=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
print('D83-v verification of 20261225-burn-D83 | default refrain | 2026-12-25 EST')
print('campaign command prefix dispatcher/dpy; CPU threads=1; SHA-256 weights',ms)
for k,expected in manifest.items():
    assert sha(src/k)==expected,k;print('unchanged D83',k,expected)
protocol=(src/'PREREG.md').read_bytes(); lock=digest(protocol[:protocol.index(b'\n## Run notes')]); first=digest(protocol[:protocol.index(b'\n2026-12-25 ~19:44')]); full=digest(protocol)
print('D83 locked prefix',lock,'first notes',first,'final',full)
main,focus,extras,stop=(original(k+'.log') for k in ('main','focus','extras','census-gate-stop'))
out=original('output.txt'); olines=out.splitlines()
assert out==main+'\n'+focus+'\n=== D83 synthesis ===\n'+extras
assert lock in stop and lock in original('pages.py') and manifest['stock.jsonl'] in stop
for s,z in ((main,first),(focus,full),(extras,full)):
    stamps=[ln for ln in s.splitlines() if 'sha256 weights' in ln];assert len(stamps)==2 and all(ms in ln and lock in ln and z in ln for ln in stamps)
print('Original output.txt = main.log + focus.log + extras.log including dividers, identical byte for byte. Locked protocol digest agrees at census stop and all start/end stamps.')
print('Stop before scores:',stop.splitlines()[-1])
print('D83 notes: first gate corrected the arithmetic of D17 X1 (analyze.py:481-483); second note after A/C/E and before focus identifies D26 off level (analyze.py:622-630), cue cut, extra control and post hoc probes. No changed decision rule seen. Local logs do not independently timestamp a pre-generation freeze.')
print('Tag gloss check D15 themes.tsv:')
for ln in Path('../20261224-wave2-D15/themes.tsv').read_text().splitlines():
    if ln.split('\t')[0] in {'3','10','11','79','81'}:print(ln)
print('D30/output.txt:',*Path('../20261224-wave4-D30/output.txt').read_text().splitlines()[11:13],sep='\n')
# Manually matched contexts by line, rather than searching the whole output for coincidences.
where={
2:[341],3:[341],4:[341],6:[341],8:[258,298],12:[343,344,345],14:[3,20,21],
22:[122],23:[123],24:[124],25:[125],26:[126],28:[115,116,117,119,164],30:[234,235],32:[32,42],
36:[160,176,183,185,230,342],38:[169,170,171,238],42:[107,108,122,142,143,146,148,341],46:[244,252],
48:[252,258,269,282],50:[292,298,309],52:[253,254,255,263,264,265,266],56:[20,89,90,91,92,94,95],
58:[44,45,46,47,50,54,71],62:[349,350,351,354,377,383],64:[4,5,6,8,17,18],68:[258,298]}
idx={1:[341,343,115,117,230,258,298,94]}
contexts={
 2:'assignment frontmatter',3:'assignment D83',4:'run label',6:'assignment D83',8:'D focus83.py:115-154, role rerun',12:'extras.py:11-19 and recomputed votes',14:'pages.py:15-16, analyze.py:19-28,83-88',
 22:'analyze.py:177-184 intact',23:'analyze.py:169-184 lookup',24:'analyze.py:185-201 counts',25:'analyze.py:201 cards',26:'analyze.py:202 own',28:'analyze.py:169-175, focus83.py:42-46',30:'focus83.py:64-70 target only',32:'circuit.py:96-100, analyze.py:97-103,127-131',
 36:'focus83.py:12-22,48-63; rank conservative',38:'focus83.py:18-22,51-54,64-70',42:'analyze.py:164-167,177-181,222-226; compare starts with weighted completions as well',46:'focus83.py:156-164,134-138',48:'focus83.py:121-138,151-152; bits in printed order',50:'focus83.py:73-79,121-154',52:'focus83.py:89-93,136-150; separate games',56:'analyze.py:148-163; sampler after merger, mask and temperature (pages.py:30-33)',58:'analyze.py:109-114,133-141; raw, per original page',62:'extras.py:25-28,59-76; positive cost quotes negative on-minus-off',64:'analyze.py:32-81; reported original implementation gate not verifier maxerr',68:'focus83.py:134-151'}
num=re.compile(r'(?<![\d.])[+\-]?\d+(?:\.\d+)?(?:e[+\-]?\d+)?%?')
needed=set(); total=0; floats=set()
print('\n=== Report-by-report numeric audit (D83 output line numbers) ===')
for name,mp in [('brief.md',where),('index_line.txt',idx)]:
    rows=original(name).splitlines(); c=Counter()
    if name=='index_line.txt': assert len(rows)==1
    for line,s in enumerate(rows,1):
        tokens=num.findall(s)
        if not tokens:continue
        loc=mp[line]; evidence='\n'.join(olines[q-1] for q in loc); needed.update(loc)
        for tok in tokens:
            c[tok]+=1
            assert re.search(r'(?<![\d.])'+re.escape(tok)+r'(?!\d|\.\d)',evidence),(name,line,tok,evidence)
            if '.' in tok:floats.add(tok)
        print(name,line,'=>',','.join(map(str,loc)),':',' '.join(tokens),'|',contexts.get(line,'index composite of registered contrasts'))
    total+=sum(c.values()); print(name,'occurrences',sum(c.values()),'distinct numeric tokens',len(c),'all found in matched rows')
print('TOTAL numeric occurrences',total)
print('\n=== D83 source excerpts only, not new measurements ===')
for q in sorted(needed):print(f'O{q}:',olines[q-1])
print('\n=== D83-v independent execution logs ===')
reps=[]; bysplit={k:{} for k in ('whole','early','late')}
for script,log in [('audit_model.py','model.log'),('audit_focus.py','local.log'),('replay.py','replay.log')]:
    text=Path(log).read_text(); assert 'END '+script+' sha256 model '+ms in text and 'Traceback' not in text
    # Exclude the import warning about optional NumPy. Keep the unfiltered log files.
    text=text[text.index('START '+script):]; print(script,sha(script),log,sha(log));print(text,end='');reps.append(text)
    for ln in text.splitlines():
        if ln.startswith('RESULT '):
            for split,v in json.loads(ln[7:]).items(): bysplit[split].update(v)
combined='\n'.join(reps)
print('\n=== Back-checks against independent output ===')
for tok in sorted(floats):
    if tok in {'0.10','0.50'}:continue # fixed bars
    assert re.search(r'(?<![\d.])'+re.escape(tok)+r'(?!\d|\.\d)',combined),tok
assert '5 pages x 8 lengths, maxerr 1.39e-15 D83:' in reps[2]
print('All reported decimal results and interval endpoints found in verifier output. Original gate 1.39e-15 reproduced with matched operation order separately from independent tree scores. The 0.10 and 0.50 bars are protocol constants.')
for split,d in bysplit.items():
    assert sorted(d)==list('ABCDE')
    vote=' '.join(k+'='+str(d[k]) for k in sorted(d))
    label='SUPPORTED' if all(d.values()) else ('REFUTED' if not any(d.values()) else 'PARTIALLY SUPPORTED')
    decision=f'{split} {label} {sum(d.values())}/{len(d)} {vote}'
    assert 'REGISTERED '+decision in out;print('independent',decision)
for ln in reps[1].splitlines():
    if ln.startswith('B pair '):assert ln[7:] in olines[184:229],ln
    if ln.startswith('D coalition '):
        _,_,frm,bits,p1,p2=ln.split(); q=(268 if frm=='0' else 308)+int(bits[::-1],2)
        assert olines[q-1].startswith(bits+' +'+p1+' +'+p2+' '),(ln,olines[q-1])
print('All printed two-mark losses and head coalitions match by label.')
# Test that the decline under L0H0 deletion is mainly entry even using weighted b, not selected natural b.
def cols(s):
    row=next(line for line in reps[0].splitlines() if line.startswith('floor '+s+' '));return list(map(float,row.split()[-5:-1]))
a,ab,b,nb=cols('intact'); a0,ab0,b0,nb0=cols('L0H0')
loss=(a-a0)*(b+b0)/2; rest=(b-b0)*(a+a0)/2
print('L0H0 descriptive pair loss split via starts × weighted completion, averaged over orders, from rounded results: starts %.5f, weighted b %.5f, total %.5f'%(loss,rest,ab-ab0))
assert loss>rest and abs(loss+rest-ab+ab0)<.000005
print('Scope: same stock histories, no free-rollout claim. The 月 control tests an absolute gap and has a low baseline; not evidence of a love-only switch. A history selection and shared-downstream-path caveat is necessary and present in D83.')
print('Weight after SHA-256',sha(model));assert sha(model)==ms
print('AUDIT COMPLETE')
