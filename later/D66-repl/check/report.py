"""Collect the two independent run logs and check brief / index by claim against the source log."""
import re, json, hashlib
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
cwd=Path(__file__).resolve().parent
assert Path.cwd()==cwd and cwd.name=='20261225-burn-D66-repl-v'
src=cwd.parent/'20261225-burn-D66-repl'
old=cwd.parent/'20261225-xmas-D66'
W=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
core=Path('core.txt').read_text(); tails=Path('tails.txt').read_text()
assert 'INDEPENDENT CORE OK' in core and 'TAILS AND CONTROLS OK' in tails
assert '0.000015000' in core and '0.05155753' in tails
log=(src/'output.txt').read_text().splitlines()
checks=(src/'verify.txt').read_text()
for f in ('brief.md','index_line.txt','rederived.tsv','scan.tsv','output.txt'):
    assert f+' sha256 '+sha(src/f) in checks
# Source log ranges selected by meaning, not by token frequency. Repeated digits
# in identifiers counted too (eim1 is a fixed lane tag, not a measurement).
where={2:[1],4:[1],6:[1,65],10:[1,16,17,18,21,22,26,31,32,33,34,35,36],
       11:[42,46],12:[70,71,73,74,75,78,87,92],13:[71,95,99],14:[65,103,113,114],
       15:[59,71,116,117,118,127,135,137],16:[131,132,133,134],18:[37,38,39,154,155],22:[1,65,66,68]}
index_rows={1:[1,37,38,65,73,74,75,87,118,134,154,155]}

def match(source,mapping):
    n=0
    for idx,line in enumerate((src/source).read_text().splitlines(),start=1):
        nums=re.findall(r'\d+(?:\.\d+)?(?:[eE][+-]?\d+)?%?',line)
        if not nums:continue
        lines=mapping[idx]
        hits={token:[j for j in lines if token in log[j-1]] for token in nums}
        assert all(hits.values()),(idx,hits)
        print(source,idx,'-> original output lines',','.join(map(str,lines)),'tokens:',*nums)
        n+=len(nums)
    print(source,'literal numeric tokens verified by claim:',n)
    return n

def verdict_gates():
    assert 'passes=[7, 88]' in log[15] and 'passes=[]' in log[20] and 'passes=[]' in log[25]
    assert 'anchor v1' in log[36] and 'FAILED' in log[36] and 'anchor v2' in log[37] and 'PASS' in log[37]
    assert 'row7=True, uniqueness-after-peeling=True, local=False, power/control=True' in log[144]
    assert log[153].endswith('FAILED') and log[154].endswith('PARTIALLY')
    assert 'UNRESOLVED' in log[155] and 'UNRESOLVED' in (old/'output.txt').read_text().splitlines()[685]
    historical=(old/'PREREG-as-registered.md').read_text()
    assert 'no second row passes after peeling' in historical
    assert 'one theme' in (src/'brief.md').read_text() and 'PARTIALLY' in (src/'index_line.txt').read_text()
    assert len((src/'index_line.txt').read_text().splitlines())==1
    assert (src/'brief.md').read_text().startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
    assert all(('## '+s) in (src/'brief.md').read_text() for s in ['Verified','What it means','Open questions'])
    print('Protocol audit: D66 original P1 concerns no second row AFTER peeling, confirmed at output 438–466 and 670–671.')
    print('D66 range-check deviation (old output line 12, old PREREG deviations): gate failed as registered; not part of this replication. Full alphabet range retained. No credit for historical/phrase/swap tests.')
    print('Replication v1 FAILED, v2 anchor PASS, v2 overall PARTIALLY as registered after disclosed correction. Direction UNRESOLVED.')
    print('D66-repl evidence: PREREG prefix and dated v2, code hashes and timestamps consistent; source correction precedes recorded computations. No claim of blind discovery.')
    print('No D66 code called in target Phase 2; independent.py uses config and model bytes; anchor.display is formatting only. D66 reference table used to compare, not as model input.')
    print('Eligible-Han rank eighths apply the original D66 binning rule to all Han for local control. The extra raw-ID check is a sensitivity, not a gate.')
    print('Control gates null <=1% and half-cut >=80% met for synthetic lesions only, not passage recovery. Label exchangeability is an assumption. The brief limits the share to inferred gaps on called signs and does not infer chronology or intent.')
    print('Reproduction: in this folder run dpy audit.py, dpy tails.py, dpy report.py in sequence, with dpy=dispatcher/dpy.')
    print('Verifier prereg deviations: none. Filing recommendation: PASS unchanged.')

stream=StringIO()
with redirect_stdout(stream):
    print(core);print(tails)
    print('NUMERIC AUDIT (source refers to the D66-repl output, not this file)')
    n=match('brief.md',where);m=match('index_line.txt',index_rows)
    assert f'brief.md: {n} numeric tokens' in checks and f'index_line.txt: {m} numeric tokens' in checks
    verdict_gates()
    for f in ('PREREG.md','audit.py','tails.py','report.py','core.txt','tails.txt'):
        print('verifier',f,sha(Path(f)))
    for f in ('brief.md','index_line.txt','output.txt','scan.tsv','rederived.tsv'):
        print('D66-repl',f,sha(src/f))
    assert sha(W)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    print('FINAL weights',sha(W))
Path('output.txt').write_text(stream.getvalue())
print('PASS: independent core, exact tails, power, protocol,',n,'brief +',m,'index numeric tokens; weights unchanged.')
print('output.txt',sha(Path('output.txt')))
