"""Text-only report formatter. No model imports, calls, or tensor computations."""
from pathlib import Path
import sys,re,hashlib
root=Path.cwd()
assert root.name=='20261225-burn-D74-v'
source=root.with_name('20261225-burn-D74')
read=lambda f:f.read_text(encoding='utf8')
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
runout=read(source/'output.txt')
assert sha(source/'output.txt')=='8a8a3d6fee01308a951c9383dd9760f49ffdc50886d11417f6e138a3ab972fc2'
assert sha(source/'brief.md')=='9b0cf17061ab260efc21bde4beb0456c6f60ea2a2661adc2a0ea7b01d266f8e0'
assert sha(source/'index_line.txt')=='7ad1ded3a20ca0d8013779098a584af607856405771024f7bc92473806b77dbc'
report=['D74-v | verification of 20261225-burn-D74 | 2026-12-25','Source verified unchanged: brief.md, index_line.txt, output.txt.',read(root/'audit_notes.md')]
logs={}
for code in ['replay','ending','fixed','twostep']:
    p=root/(code+'.log'); ok=p.exists() and read(p).strip().endswith(code.upper()+' COMPLETE')
    if ok:
        text=read(p); logs[code]=text
        report.extend(['\nINDEPENDENT RESULT '+p.name+' sha256 '+sha(p),text])
    else: report.append(code+': not yet complete; not counted.')
assert 'replay' in logs
# Omit the literal-source crosswalk from the independent comparisons.
proof=logs['replay'].split('Static audit passed')[-1]+'\n'+'\n'.join(logs[k] for k in logs if k!='replay')
# Signed literals as written, except the explicit positive magnitude of a decrease.
pattern=r'(?<![\d.])[-+]?\d+\.\d+(?!\d)'
report.append('RECHECK, D74 quoted decimals vs independent measurements or declared settings/bars (excluding any crosswalk):')
for name in ['brief.md','index_line.txt']:
    text=read(source/name); values=re.findall(pattern,text)
    missing=[]
    for v in values:
        z='-0.10108' if v=='0.10108' and 'lowered it after 記得 by 0.10108' in text else v
        if not re.search(r'(?<![\d.+-])'+re.escape(z)+r'(?!\d)',proof): missing.append(z)
    report.append(f'{name} occurrences {len(values)}; missing {len(missing)} {missing}')
    if len(logs)==4: assert not missing, missing
if len(logs)==4:
    for i,result in enumerate(['True','True','True','False','False'],1):
        assert any(re.search(r'\bH'+str(i)+r'\b[^\n]*?: '+result+r'\b',x) for x in proof.splitlines()),i
    assert 'PREREG VERDICT PARTIALLY SUPPORTED 3/5 H1 H2 H3 H4 H5 = 1 1 1 0 0' in runout
    report.extend(['VERIFIED D74 PARTIALLY SUPPORTED 3/5 H1 H2 H3 H4 H5 = 1 1 1 0 0','All comparisons complete. No changes to the source.'])
else: report.append('Partial verification log. See completed sections above.')
report.extend(['Verifier file digests:']+[p.name+' '+sha(p) for p in sorted(root.glob('*.py'))])
print('\n'.join(report[-(len(list(root.glob('*.py')))+6):]))
(root/'output.txt').write_text('\n'.join(report)+'\n',encoding='utf8')
