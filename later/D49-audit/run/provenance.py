"""Read-only artifact and reference audit. Pure standard library; no import from previous runs."""
from pathlib import Path
import sys,re,hashlib,datetime,collections
sys.dont_write_bytecode=True
H=Path.cwd(); R=H.parent; X=R/'20261225-wave7-D49'; VAULT=Path('~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1'); NOTE=VAULT/'Briefs/D49 - steering her into rhyme.md'
W=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
outfile=H/'provenance.txt';sys.stdout=outfile.open('w',buffering=1)
print('D49-audit',datetime.datetime.now().astimezone().isoformat(),H,'CPU read only; weights sha256',sha(W))
queue=(R.parent/'queue.md').read_text().splitlines();pos=[(n,s) for n,s in enumerate(queue,1) if re.search(r'\] D49 —',s)]
print('queue',pos);print('D49 present in index?', 'D49 - steering her into rhyme' in (VAULT/'Daughter EIM1 - Briefs Index.md').read_text())
print('SWITCH', (R.parent/'STATE.md').read_text().splitlines()[2]);print('Audit initial PREREG sha',hashlib.sha256((H/'PREREG.md').read_text().split('\n\n2026-12-25 — clarification')[0].__add__('\n').encode()).hexdigest())
pr=(X/'PREREG.md').read_text(); orig=(X/'PREREG-as-registered.md').read_text();out=(X/'output.txt').read_text();first=(X/'output-first-unblinding.txt').read_text();cut=(X/'output-cut-by-blackout.txt').read_bytes()
assert pr.startswith(orig.rstrip()) and out.encode().startswith(cut)
print('PREREG-as-registered matches prefix:',len(orig.splitlines()),'lines. Blackout prefix exact bytes',len(cut))
for p in [H/'PREREG.md',NOTE]+[X/f for f in ('PREREG-as-registered.md','cache/arm-STOCK.pt','sheet.txt','guess-sheet.txt','output-stage1.txt','ratings-1.txt','ratings-6.txt','ratings.txt','guess.txt','output-first-unblinding.txt','analyze.py','steer.py','report.py','extra.py','output-cut-by-blackout.txt','output.txt','crosscheck.txt','crosscheck2.txt','PREREG.md','rhymed-couplets.txt','poem.txt')]:
    print('  sha256',sha(p),datetime.datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat(timespec='seconds'),p.name)
for f in ['ratings.txt','guess.txt','sheet.txt','guess-sheet.txt']:
    h=sha(X/f); before=pr.split('00:56 EST, after unblinding')[0];recorded=re.search('(?:^| )'+re.escape(f)+r' `([0-9a-f]{16,64})',before,re.M)[1]
    assert h.startswith(recorded) and h in out and h in first
    print('  matches declared pre-unblind digest length',f,len(recorded),'and full digest in both outputs')
for f in ('analyze.py','steer.py','report.py','extra.py'):
    h=sha(X/f);frozen=re.search(re.escape(f)+r' `([0-9a-f]{16})',pr.split('Frozen for the read:')[1])[1]
    print('  frozen code',f,frozen,'still on disk?',h.startswith(frozen))
assert b''.join((X/f'ratings-{j}.txt').read_bytes() for j in range(1,7))==(X/'ratings.txt').read_bytes()
print('six ratings files concatenate exactly; no independent record of access times/first view')
for f in ['output-stage1.txt','output-first-unblinding.txt','output.txt']:
    s=(X/f).read_text();print(f,'OK count',s.count('   OK   '),'failure markers?',bool(re.search('FAIL|BLOCKED|Traceback',s)),'last:',s.splitlines()[-1]); print('   ',[x for x in s.splitlines() if x.startswith(('runtime ','weights file sha256 unchanged','VERDICT on'))])
print('crosscheck end',(X/'crosscheck.txt').read_text().splitlines()[-1],(X/'crosscheck2.txt').read_text().splitlines()[-1])
# Compare in order, preserving duplicates. Normalize only elapsed times, RSS, and rates based on wall clock.
def core(s):
    lines=[]
    for x in s.splitlines():
        if x.startswith('share / chance: '):continue
        if x.startswith('EXPLORATORY E3'): break
        if not x.strip() or set(x)=={'='} or x in ('END','DONE') or x.startswith(('writing one poem here and now:','runtime ','weights file sha256 unchanged:')):continue
        if x.startswith(('plain, choose','pushed, b = 4 (','forced, b = 8 (')):x=x.rsplit(None,1)[0].rstrip()
        lines.append(x)
    return lines
assert core(out)==core(first)
print('ordered core through E2 identical',len(core(out)),'non-format lines; E3-E6 present only in recovery')
missing=collections.Counter(first.splitlines())-collections.Counter(out.splitlines());print('first lines not literally retained:',[(x,v) for x,v in missing.items()]); assert len(missing)==5
# Numbers: include comma groupings, bounds, signs; separate IDs, date, time, and the ritual seed.
def numeric(s):
    s=re.sub(r'20261225-wave7-D49|\bD\d+\b|\bP\d+\b|\bE[3-6]\b|crosscheck2\.py|00:58|2026-12-25|seed 20261225',' ',s)
    s=re.sub(r'(?<=\d)(\.\.|-)(?=\d)',' ',s)
    return re.findall(r'[+-]?\d+(?:,\d{3})*(?:\.\d+)?',s)
nums=numeric(NOTE.read_text().split('---\n',2)[-1]);numbers=set(numeric(out));avail=numbers|{x.lstrip('+-') for x in numbers}
# IDs like P2 / D49 aren't observations but count bare single digits that also appear elsewhere in the raw log.
print('strict body values',len(nums),'distinct',len(set(nums)),'absent as numeric tokens in recovered output',sorted(set(nums)-avail))
print('historical rates require first unblinding lines 235,237-238 not incidental matches elsewhere')
for x in ['D24','D35']:
    p=next(R.glob(f'20261224-*-{x}'))/'PREREG.md';t=' '.join(p.read_text().split()); print(x,'rubric matches',all(k in t and k in ' '.join(pr.split()) for k in ('both lines are natural Chinese','a missing word, a fragment','at least one line does not parse or means nothing')))
for num,needle in [('D28','Rhyme itself does not visibly change'),('D48','Placing four rhyming line-ends'),('D50','making the pointer actively confuse'),('D51','I found no place where the habit almost formed')]:
    p=next((VAULT/'Briefs').glob(num+' - *.md'));t=' '.join(p.read_text().split()); print(num,'context',needle,needle in t)
print('Reference anchors: numbers below are EXTRACTED verbatim for traceability, not independent statistical evidence.')
for fn,intervals in [('PREREG.md',[(33,41),(52,53),(63,65),(68,82),(87,93),(156,161),(167,172),(188,191)]),('output.txt',[(49,51),(60,80),(98,104),(129,132),(161,163),(183,188),(200,202),(207,211),(216,224),(236,243),(430,445)]),('output-first-unblinding.txt',[(235,239)])]:
    src=(X/fn).read_text().splitlines()
    for a,b in intervals:
        for i in range(a,b+1): print(f'{fn}:{i} {src[i-1]}')
print('DONE')
