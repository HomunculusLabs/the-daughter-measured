"""Assemble verifier receipts; constrain each number to its evidence rows in *both* outputs."""
from pathlib import Path
import hashlib, json, re, datetime
D=Path('../20261227-burn-D184');W=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(f):return digest(Path(f).read_bytes())
raw=(D/'output.txt').read_text(); orig=raw.splitlines(); lines=[]
def say(*args):lines.append(' '.join(map(str,args)))
say('D184-v (2026-12-27) original D184 verification. Code, data and provenance checks; same-model fresh session, same seeds, not a new experiment.')
say('Source D184 output.txt SHA256',sha(D/'output.txt'))
assert raw.startswith((D/'generation.txt').read_text())
primary=raw.split('\nSUPPLEMENT D184')[0]; assert digest(primary.encode()) in raw
say('embedded generation.txt identical; unsupplemented results hash',digest(primary.encode()))
ex=(D/'EXPLORATORY.md').read_text().split('\n\n2026-12-27 EST, post-results:')[0]
first=[digest((ex+'\n'*k).encode()) for k in range(3) if digest((ex+'\n'*k).encode()) in primary]
assert len(first)==1,first
say('original exploratory prefix hash matches pre-supplement output:',*first)
for f in ['PREREG.md','generate.py','cal.jsonl','calibration.json','eval.jsonl','evaluation.json','extra.jsonl','analyze.py','pages.tsv','free.tsv','EXPLORATORY.md','supplement.py','pooled.tsv',W]:
    path=D/f; h=sha(path); assert h in raw and (f in ['EXPLORATORY.md','supplement.py','pooled.tsv'] or h in primary)
    say('source manifest OK',path.name,h)
for f in ['brief.md','index_line.txt','generation.txt','poem.txt','receipts.py','sizing.py','followups.json']:
    say('source read',f,sha(D/f))
assert sha(D/'PREREG.md')=='f2067409176f8bc5de76bab70ff00794e8df70337ab257699025bdeada6c02cd'
assert sha('PREREG.md')=='664f38c5df474dfa5222409a00383991d367e6820a7c9c6e97c5e4b33dc64f89'
for f in ['PREREG.md','independent.py','replay.py','fixed.py','tables.py','evidence.py']:say('verifier',f,sha(f))
chronology=['sizing.py','PREREG.md','generate.py','cal.jsonl','calibration.json','eval.jsonl','evaluation.json','extra.jsonl','generation.txt','pages.tsv','free.tsv','EXPLORATORY.md','supplement.py','pooled.tsv','output.txt','brief.md']
stamps=[(D/f).stat().st_mtime_ns for f in chronology];assert stamps==sorted(stamps)
for f in chronology:say('source mtime',f,datetime.datetime.fromtimestamp((D/f).stat().st_mtime).astimezone().isoformat())
say('Order and pins consistent, not an external timestamp. D184-v PREREG precedes independent replays.')
checks={}
for key in ('replay','fixed','tables'):
    text=Path(key+'.txt').read_text();assert 'ALL '+key.upper()+' PASS' in text and sha(W) in text
    assert Path('PREREG.md').stat().st_mtime_ns<Path(key+'.txt').stat().st_mtime_ns
    checks[key[0]]=text.splitlines();say('\n--',key+'.txt',sha(key+'.txt'),'--');say(text.rstrip())
# Numeric provenance by original brief line. Each token is checked in the scope of its claim,
# not just searched in the complete source file. Parameter checks use source config/rules.
checks['p']=['EIM-1 / daughter-eim1; D184 follows D114. Two controls: 0.50 opening point loss / lower bound above 0.35; 10 per 10000 gross and net; 2 fold, B within 0.15; 50% overlap.']
params=(D/'PREREG.md').read_text();assert all(s in params for s in ['≥0.50','>0.35','−10 per 10000','factor ≤2','gap ≤0.15','≥50%'])
say('\n-- Numeric ledger: references b = brief.md, i = index_line.txt, u = followups.json. Number@line in D184/output.txt:independent source (r=replay, f=fixed, t=tables, p=protocol/config). --')
say(*checks['p'])
claims={2:([1],'p1'),4:([1],'p1'),12:([1],'t2'),14:([3,4],'t26 r2'),16:([217],'f5'),
18:([416],'t4'),19:([418],'t4'),20:([420],'t4'),21:([422],'t4'),
25:([540,423,541,424,542,429,557,413,414],'t27 t59 t29 t67 t31 t70 t34 f15 r14 r18'),
29:([217],'f5'),33:([546],'f6'),34:([547],'f7'),35:([548],'f8'),
37:([547,549,550,551,39,562],'f7 f9 f10 f11 p1 f29'),39:([552,555],'f12 f13'),
41:([557,218,537,240],'f15 f5 t8 t4 f25'),45:([39],'p1'),49:([417,419,430],'t75 t74'),50:([417,419,434],'t78 t77'),51:([417,419,436],'t81 t80'),
53:([417,419,450,434,456],'t11 t12 t14 t76 t77 t20'),
59:([4,42,469,471,488,490,507,509,572,571,401,402],'r7 r5 t5 t6 t7 f17 f7 f45 p1'),
61:([578,577,575,579],'f51'),63:([38,14,535],'t26 r3 t3')}
idx={1:([1,547,4,416,418,420,422,430],'t2 f7 t26 t4 t74')};ups={1:([1],'t2')}
pat=re.compile(r'D\d+|[+-]?\d+(?:\.\d+)?(?:/\d+)?%?')
def hit(token,s):return re.search(r'(?<![\d.])'+re.escape(token)+r'(?!\d|\.\d)',s)
for k,fn,plan in [('b','brief.md',claims),('i','index_line.txt',idx),('u','followups.json',ups)]:
    found=[]; records=(D/fn).read_text().splitlines()
    if k=='b':
        assert records[1]=='tags: [daughter-eim1, brief, runner-astra]'
        assert [z for z in records if z.startswith('## ')]==['## Verified','## What it means','## Open questions']
    if k=='i':assert len(records)==1
    if k=='u':
        qs=json.loads((D/fn).read_text()); assert len(qs)<=2 and all(set(item)=={'title','goal'} and item['title'] and item['goal'] for item in qs)
    for j,s in enumerate(records,1):
        tokens=pat.findall(s)
        if not tokens:continue
        nums,other=plan[j]; traced=[]
        for token in tokens:
            where=[l for l in nums if hit(token,orig[l-1])];v=[r for r in other.split() if hit(token,checks[r[0]][int(r[1:])-1])]
            assert where and v,(fn,j,token,where,v)
            traced.append(f'{token}@{where[0]}:{v[0]}');found.append(token)
        say(k+str(j),*traced)
    say(fn,'numeric occurrences incl identifiers and fractions',f'{len(found)}/{len(found)}','distinct',len(set(found)))
say('Source units: generate.py 49-79 pair gate / law / arc / RNG, 149-175 mass accounting and sampling, 180-204 F and B ranking, 206-239 sequence and replay gates.')
say('analyze.py 74-175 parser and fixed data, 177-222 estimands / matches, 224-299 free outcomes, 19-46 bootstrap/sign/Wilson, 301-323 decisions. supplement.py 16-66 independent count / display conversion, 69-105 mixture.')
say('Caveat: extra.jsonl stats[...,2] is the sham overlap on the indicated trajectory, counterfactual on T. The T path does not apply that sham. The brief uses only actual T and R totals and fixed G overlap.')
say('stress.py',sha('stress.py'));say(Path('stress.txt').read_text().rstrip())
say('ALL EVIDENCE PASS. End weights SHA256',sha(W))
Path('output.txt').write_text('\n'.join(lines)+'\n');print('\n'.join(lines[-33:]))
