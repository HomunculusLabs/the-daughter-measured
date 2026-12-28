"""Run last using dpy audit.py. Assemble verifier receipts, not a second briefing.
Frozen source-range map is specific to this candidate and binds each figure to
relevant lines rather than accepting an arbitrary match anywhere in the log.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib,re,datetime
here=Path(__file__).resolve().parent
assert here==Path.cwd()
r=here.parent/'20261225-burn-D26-repl'; orig=here.parent/'20261224-wave4-D26'
model=Path.home()/'Projects/daughter-eim1'; checkpoint=model/'weights/daughter-eim1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return p.read_text(encoding='utf8')
def lines(p):return read(p).splitlines()
log=read(r/'output.txt'); L=['']+log.splitlines()
C=read(here/'census.txt'); M=read(here/'measure.txt')
assert C.endswith('INDEPENDENT CORPUS CHECKS PASS\n') and M.endswith('INDEPENDENT STOCK CHECKS PASS\n')
notes=[]
def put(*p): notes.append(' '.join(map(str,p)))
put('D26-repl-v | independent numerical verification | 2026-12-25 EST')
put('Target:',r.name,'original:',orig.name,'runner-astra same-model verification')
put('Scripts: measure.py, count.py, replay.py, audit.py. Stock CPU load in measure.py and replay.py. No imports from either experiment.')
for f in ('PREREG.md','measure.py','count.py','replay.py','audit.py'):
    put('verifier SHA256',f,sha(here/f))
# Source integrity before considering receipt coverage.
assert sha(r/'output.txt')=='b6c8da567c94cc95862539d4d14c1c760188656aab3fb9502044086de3ace01e'
assert sha(r/'brief.md')=='a0ce571498fe299a2e9d4880b3efa59109d679cda24301adf3f95dd2cbb42641'
assert sha(r/'index_line.txt')=='a445003154f93e7a2b4c7b233f9250adb31518d311996c07c8ed4421d496510a'
blocks=[r/f'{job}-{arm}.txt' for arm in ['anchor','fresh'] for job in ['sample','analysis']]
assert '\n'.join(map(read,blocks))==log
assert sha(blocks[1])==read(r/'anchor.pass').strip()
for i in (1,25,29,138,141,163,167,285):
    assert sha(checkpoint/'model.safetensors') in L[i] and sha(r/'PREREG.md') in L[i]
for p in (model/'daughter.py',checkpoint/'config.json',orig/'corpus.jsonl.gz',r/'anchor.jsonl.gz',r/'fresh.jsonl.gz',r/'probe_anchor_v1.py',r/'panel.py',r/'ADDENDUM.md'):
    assert sha(p) in log
    put('source SHA256 matches target output:',p.parent.name,p.name,sha(p))
for f,h in re.findall(r'^(\S+) sha256 ([a-f0-9]{64})$',read(r/'verify.txt'),re.M):
    assert sha(r/f)==h
    put('source SHA256 matches manifest:',f,h)
for name,srcs in [('sample.py',(4,144)),('analyze.py',(30,168)),('probe_anchor_v1.py',(30,)),('probe.py',(168,)),('poem.txt',(284,))]:
    for i in srcs:assert sha(r/name) in L[i]
seq=['PREREG.md','sample.py','sample-anchor.txt','analysis-anchor.txt','anchor.pass','ADDENDUM.md','probe.py','fresh.jsonl.gz','analysis-fresh.txt','brief.md']
times=[(r/name).stat().st_mtime_ns for name in seq]; assert times==sorted(times)
for name,t in zip(seq,times):put('observed mtime',name,datetime.datetime.fromtimestamp(t*1e-9).astimezone().isoformat(timespec='seconds'))
put('Four stage logs join byte-for-byte; anchor.pass binds the full analysis-anchor.txt before fresh sampling. Hash chronology consistent, not a third-party timestamp.')
put('Stock model SHA256',sha(checkpoint/'model.safetensors'),'target PREREG SHA256',sha(r/'PREREG.md'))
assert 'PHASE 1 ANCHOR PASS' in L[137] and 'REPLICATED' in L[283]
for i in [26,164,*range(87,96),135,136]:assert 'PASS' in L[i]
assert 'True' in L[282] and 'False' not in L[282]
assert 'INTERNAL NUMERICAL CHECKS PASS' in read(r/'check.txt')
put('Target manual review anchors: original D26 output.txt L9–11,17–23,41–42,50–56,61,75,94,122,161–165; original analyze.py L155–174,238–266,465–516,619–675.')
put('Target code: sample.py L41–154 (seeded generation, archive comparison after generation); analyze.py L34–98,128–225 (label priority, rank, bootstrap and verdict); probe.py L76–159,161–252 (S4/S9, challenge); panel.py L12–67 (history masks, token vs vector).')
put('D15 analyze.py L26,84 and sheet.tsv L7,169 confirm the >0.30 threshold and the corrected tables. The change is disclosed, supported by the constant OFF levels and predates completion of the fresh draw.')
put('')
# Match atomic values plus compound forms to the precise output lines for each claim.
refs={
'brief.md':{
 2:[2],4:[28],8:[171,275,283],10:[23,28,32,33,35,37,43,69,70,123,124,125,137],
 12:[145,170,171,172,173,175,187,211,212],14:[173,181,206,207,208,209,210],
 16:[225,244,245,246,248,251],18:[252],19:[253,258,259,261,263],20:[254],
 22:[267,268,270,271,273,275],24:[278],26:[265,266,269],30:[179]},
'index_line.txt':{1:[23,28,171,173,181,252,253,267,275,283]}}
atom=r'[+-]?\d+(?:\.\d+)?%?'
rx=re.compile(atom)
combo=re.compile(r'\d+/\d+|\[-\d+\.\d+, [+-]\d+\.\d+\]|\[\+\d+\.\d+, \+\d+\.\d+\]|\(-\d+,\+\d+\)')
for doc,source in refs.items():
    text=lines(r/doc)
    if doc=='index_line.txt':assert len(text)==1
    else:
        assert text[1]=='tags: [daughter-eim1, brief, runner-astra]'
        assert [x for x in text if x.startswith('## ')]==['## Verified','## What it means','## Open questions']
    seen=[]; grouped=[]
    for num,s in enumerate(text,1):
        raw=rx.findall(s)
        if not raw:continue
        combos=combo.findall(s)
        for tok in raw+combos:
            pat=r'(?<![\d.])'+re.escape(tok)+r'(?!\d|\.\d)'
            assert any(re.search(pat,L[k]) for k in source[num]),(doc,num,tok,source[num])
        seen.extend(raw);grouped.extend(combos)
        put(doc,'line',num,'-> target output lines',','.join(map(str,source[num])),'ticks',','.join(raw),'compound',', '.join(combos))
    put(doc,'atomic occurrences',len(seen),'distinct',len(set(seen)),'including metadata digits; composite occurrences',len(grouped),'missing 0')
put('Metadata eim1 is an identifier in required frontmatter, not an estimate. The dates and D-numbers are also identifiers.')
put('Context-checked target output excerpts for the above claims (replication logs, not additional experiments):')
for i in sorted({i for doc in refs.values() for row in doc.values() for i in row}|{6,7,29,84,96,116,117,137,138,141,146,147,177,194,222,223,247,262,272,274,276,277,279,280,282,285}):
    put('target',i,L[i])
put('\nINDEPENDENT STRING AND RESAMPLING RESULTS\n'+C)
put('INDEPENDENT STOCK RESULTS\n'+M)
play=read(here/'replay.txt')
assert play.endswith('ALL POSITIVE AND PANEL SEED CHECKS PASS\n')
put('EXTRA SEED FIDELITY CHECK AND SECONDARY DIAGNOSTIC\n'+play)
# Check the quantities of the brief against recomputation, separately from the lookup above.
for text,reqs in ((C,['471 in 320 poems, nonfinal 469','414 32 23 88.3% 6.8% 4.9%','412/469 87.8%', '328/469 69.9%','29648/43266 68.5%', 'anchor before rank 5 of 269','anchor after rank 1 of 269','498 in 346 poems, nonfinal 489','441 24 24 90.2% 4.9% 4.9%','436/489 89.2%', '308 17 17 90.1%', '190/498 38.2% body 0/498','body background 0.361%','339/489 69.3%', '29384/42939 68.4%', '+0.89 90% CI [-2.54, +4.55]', 'fresh before rank 10 of 272','fresh after rank 2 of 272','78.0% 14.2%']),
    (M,['20000/20000','80.3%', 'pp -11.7 ', 'pp +0.4 ', 'pp -22.8 ', 'fresh S4 疼 0.92','fresh S4 愛 0.80','fresh S9 stock PERSON 80.2%', '-11.44 95% [-12.22, -10.72]', '+0.46 95% [+0.07, +0.86] 90% [+0.11, +0.79] TV pp 6.19','-23.07 95% [-24.32, -21.86]','31 pp +0.8 +0.78', '45 pp -2.1 -2.07', '87 pp +1.0 +0.96','3/39 給喚教', 'js_full 疼 1/47 疼:0.056074','js_vocab 疼 1/47 疼:0.052399','js_outside 疼 1/47 疼:0.102357 等:0.128001','own_js 疼 1/47 疼:0.052399 等:0.056016','zero-own 0.120680','original gate subset 672'])):
    for req in reqs:assert req in text,req
joint=next(x for x in C.splitlines() if x.startswith('fresh T1/T2/T3'))
assert set(joint.split(' all ')[1].split()[0])==set('疼尋') and 'immediate-person 疼 retaining hard exception 疼' in joint
put('Receipt, corpus, stock and preregistered outcome checks PASS; behavioral call REPLICATED.')
put('Limits: PERSON and the proxy are not sense annotations. T2 is a weak filter. Whole-distribution and donor ranks are conditional on this finite panel. The comparator intervals are descriptive after selection. No evidence here identifies intent or excludes a rarer ache sense.')
put('Compared the entire archived anchor, independently scored both corpora and all intervention sites, and spot-checked dispersed seeds with stock generate. Additionally, for every recorded 疼-positive and panel poem, used stock causal forward on the saved text, then replayed each seeded multinomial draw at temperature 0.85 with id 1 blocked. Every predicted sample must match its recorded successor. This is not regeneration of every poem.')
(here/'output.txt').write_text('\n'.join(notes)+'\n',encoding='utf8')
for x in notes:
    if 'atomic occurrences' in x or 'outcome checks' in x:print(x)
print('verifier output SHA256',sha(here/'output.txt'))
