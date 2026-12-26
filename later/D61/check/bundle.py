"""Build the single greppable evidence record from verifier-local run receipts. Text only."""
import json, re, hashlib, sys
from pathlib import Path
here=Path(__file__).resolve().parent
assert here.name=='20261225-burn-D61-brief-v' and here==Path.cwd()
get=lambda name:(here/name).read_text()
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
texts={}
for task,marker in [('receipt','End source extracts.'),('audit','END independent archive audit'),('lines','C3 independent replay complete; stock'),('aux','Auxiliary checks complete.'),('observed','Realized-share diagnostic complete; stock')]:
    q=here/(task+'.txt')
    if not q.is_file() and '--interim' in sys.argv:continue
    text=q.read_text()
    if marker not in text and '--interim' in sys.argv:continue
    assert marker in text,task
    texts[task]=text
verdict=json.loads(get('VERDICT.json')); assert set(verdict)=={'verdict','notes'} and verdict['verdict']=='FIX'
brief=get('brief.md'); idx=get('corrected_index_line.txt'); assert len(idx.splitlines())==1
assert 'runner-astra' in brief and all('## '+s in brief for s in ['Verified','What it means','Open questions','Verification'])
assert idx.split(': REFUTED')[0]==(here.parent/'20261225-xmas-D61/index_line.txt').read_text().split(': REFUTED')[0]
registry=here.parent/'20261225-xmas-D61'; draft=here.parent/'20261225-burn-D61-brief'
for d,files in ((draft,['PREREG.md','brief.md','output.txt','index_line.txt']),(registry,['concepts.tsv','PREREG-as-registered.md','output.txt']),(here,['PREREG.md'])):
    for f in files:assert sha(d/f) in texts['receipt'],(d,f)
stock=Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'; h=sha(stock)
assert h=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
text='D61-brief-v | archive study: 20261225-xmas-D61 | filing: 20261225-burn-D61-brief | 2026-12-25\n'
text+='Historical result REFUTED; verification verdict FIX. Archive numbers below retain their original labels for audit, not endorsement.\n'
text+='Study sources: PREREG-as-registered.md, archived weights, original sample files, readers, analysis code and gates. C2 control: analyze.py:390–405; D65 other-voices M144 M157 M158 M169 M248 W07 W08. C3 selector: analyze.py:426–430, baseline:467.\n'
text+='Operator note: the first dpy command timed out without output. Retried through dpy, not outside the queue.\n'
for name,body in texts.items():
    script='lines.py --realized' if name=='observed' else name+'.py'
    text+='\n== '+script+' ==\n'+body+'\n'
if '--interim' not in sys.argv:
    assert '127 (identifiers' in text
    for witness in ('SP 0.598 [0.488, 0.688]','SD 0.348 [0.213, 0.471]','PD 0.310 [0.182, 0.430]', 'SP-SD +0.250 [+0.104, +0.396]','SP-PD +0.288 [+0.153, +0.418]','AD 0.606 [0.502, 0.693]','all tags AUC 0.671 meaning subset 0.661','all tags AUC 0.655 meaning subset 0.699','middle 95% 0.488 to 0.524','middle 95% 0.478 to 0.545','S as implemented 1 of 94 p 0.611','P as implemented 0 of 251 p 1.000','P love tie'):
        assert witness in text,witness
    pat=re.compile(r'(?<![\w.])(?:\d{4}-\d{2}-\d{2}(?:T\d\d:\d\dZ)?|[+\-]?\d+(?:,\d{3})*(?:\.\d+)?(?:e-?\d+)?(?:%|th|k)?)(?!\w)')
    gates=(registry/'gates.txt').read_text().splitlines()
    assert all(('   '+line) in (registry/'output.txt').read_text().splitlines() for line in gates)
    text+='PASS archived gate log verbatim in original output; historical logit differences are the original reader checks.\n'
    assert 'rho>=0.70 alone 0.4795' in texts['aux'] and 'rho>=0.70 alone 0.4565' in texts['aux']
    assert '1 of 92 p 0.603 no excess' in texts['lines'] and '0 of 239 p 1.000 no excess' in texts['lines']
    assert 'zero-frequency token 10 of 92' in texts['observed'] and 'zero-frequency token 64 of 239' in texts['observed']
    assert texts['observed'].count('not all log empirical shares finite')==2
    code=(registry/'analyze.py').read_text()
    assert 'literal = {t: len([c for c in vocab if true[c] > 0 and written[t][c] > 0]) >= 20' in code
    assert 'if literal[t]:\n        text[t] = "UNDECIDED"' in code
    assert 'SAME TEXT needs at least 90%' in (registry/'PREREG-as-registered.md').read_text()
    text+='C1: analyze.py:273,489–490 sets UNDECIDED when shared >= 20 rather than implementing PREREG-as-registered.md:53 SAME TEXT. Inactive (shared 2 and 3).\n'
    text+='C3: see readers.py:173–178 and analyze.py:467. The realized-share alternative has zero-count tokens in both report pools. No smoothing or alternate p-values.\n'
    assert 'P love tie' in texts['aux'] and 'midrank 122.5' in texts['aux']
    assert 'S same pairs input.word all tags 0.458 meaning 0.429' in texts['aux'] and 'P same pairs output.word all tags 0.445 meaning 0.412' in texts['aux']
    assert 'S same pairs descriptors all tags 0.985' in texts['aux'] and 'P same pairs descriptors all tags 0.961' in texts['aux']
    for file,doc in [('brief.md',brief),('corrected_index_line.txt',idx),('VERDICT.json',get('VERDICT.json'))]:
        cleaned=re.sub(r'(?:Daughter-600K|poeti-600k|UTF-8|20261225-(?:xmas|burn)-D61(?:-brief-v)?|50-59 Action/50)','',doc)
        nums=pat.findall(cleaned); miss=sorted(set(nums)-set(pat.findall(text)))
        assert not miss,miss
        for original in (registry,draft):
            missing=set(nums)-{'2026-12-25'}-set(pat.findall((original/'output.txt').read_text()))
            assert not missing,(file,original,missing)
        text+=f'PASS {file} {len(nums)} numeric tokens checked here; measurements also present in both original outputs (metadata & identifiers separate).\n'
    text+='Verifier summary: PASS recomputation and controls as implemented. FIX proxy attribution, C3 sample/normalization, simulation scope, tied rank and interpretation.\n'
text+='Final weight SHA256 '+h+'\n'
(here/'output.txt').write_text(text)
print('Assembled',list(texts),'in',here/'output.txt','stock sha',h)
