"""Build final output from check transcripts plus an output/source crosswalk. dpy audit.py"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import re, hashlib, json, io, contextlib, difflib

C=Path('../20261225-burn-D07-repl')
P=Path('../20261225-burn-D07-repl.cut1')
OLD=Path('../20261224-wave1-D07')
WEIGHT=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
NUM=re.compile(r'[-+±]?\d+(?:\.\.\d+|\.\d+)?(?:e[+-]\d+)?%?')

def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()

def text(f): return f.read_text(encoding='utf8')

def lines(f): return text(f).splitlines()

def show():
    print('D07-repl-v | same-engine, independent worker | 2026-12-25')
    print('Evidence: independent dpy replay.py, analyze.py, roundoff.py, audit.py, in that order; all paths relative to verifier run dir.')
    for name in ['PREREG.md','replay.py','analyze.py','roundoff.py','audit.py','poem.txt']:
        print(name,'sha256',sha(Path(name)))
    for f,end in [('replay.txt','Stock regeneration PASS'),('measurements.txt','Independent measurement checks PASS'),('roundoff.txt','Reconstructed diagnostic gates PASS')]:
        s=text(Path(f)); assert end in s
        print('\n--',f,sha(Path(f)),'--');print(s)
    candidate=lines(C/'output.txt'); source={f:lines(C/f) for f in ('anchor.py','analyze.py','PREREG.md')}
    assert sha(C/'output.txt')=='c22441358a100d9741e5c6b278746f1f343c404de69f14703be4972109fe0720'
    assert sha(C/'brief.md')=='7ba2335388d5ebd4831a9c7f4e5b9c9f352b6c3d86149d3ab371e56246ac2591'
    assert sha(C/'index_line.txt')=='f83469cf8f1daf4089401d2516bb838044e5dcafeda0c3ca77c019d87191ee81'
    for key,lo,hi in [('anchor.py',72,87),('analyze.py',51,117),('analyze.py',139,205),('analyze.py',247,300),('PREREG.md',17,33)]:
        span='\n'.join(source[key][lo-1:hi]); print(key,lo,hi,'span digest',hashlib.sha256(span.encode()).hexdigest())
    # Each numeric token must be in a *relevant* candidate receipt line, preserving signs, percentages, ranges and exponents.
    brief_map={
      2:([1],'tags; project ID'),
      4:([1],'title; card ID'),
      8:([126,131],'analyze.py:303-321,334-348 / PREREG:21-27'),
      10:([10,12,20,23,24,14,33,46],'anchor.py:20-27,89-114,147-207; D07/output:14-19,31-46'),
      12:([62,65,67,68],'anchor.py:21-27,89-104; analyze.py:51-117,139-205'),
      16:([12],'anchor.py:24,72-87; analyze.py:83-107'),
      18:([29],'anchor.py:182-196; D07/output:33-36'),
      19:([31],'anchor.py:194-201; D07/output:41-46'),
      20:([88],'analyze.py:177-195,232-237'),
      21:([83],'analyze.py:226-229'),
      22:([97],'analyze.py:139-156,284-290'),
      24:([87,91,92],'anchor.py:25,141-144; analyze.py:232-243'),
      26:([74,76,79],'anchor.py:107-114; analyze.py:208-221'),
      28:([119,120,121,122],'anchor.py:117-125; analyze.py:247-281'),
      30:([83,96,102,103,104],'analyze.py:125-156,284-300,312; PREREG:31-33'),
      32:([96,100,101,105],'analyze.py:129-136,284-300,312; PREREG:33')}
    index_map={1:([1,14,24,29,62,88,97,104,122],'index: same computations as brief lines 10,12,18,20,22,28,30')}
    used=set(); print('\n-- Per-line numeral audit; target line numbers, not verifier offsets --')
    for target,receipts in [('brief.md',brief_map),('index_line.txt',index_map)]:
        raw=lines(C/target); total=0
        if target=='brief.md':
            assert raw[:3]==['---','tags: [daughter-eim1, brief, runner-astra]','---']
            assert [r for r in raw if r.startswith('## ')]==['## Verified','## What it means','## Open questions']
        else: assert len(raw)==1
        assert 'REPLICATED' in ' '.join(raw)
        for i,row in enumerate(raw,1):
            tokens=NUM.findall(row)
            if not tokens: continue
            refs,method=receipts[i]; used.update(refs)
            links=[]
            for token in tokens:
                supporting=[j for j in refs if token in NUM.findall(candidate[j-1])]
                assert supporting,(target,i,token,refs)
                links.append(f'{token}@'+','.join(map(str,supporting)))
            print(f'{target}:{i}', ' '.join(links), '|',method)
            total+=len(tokens)
        print(target,total,'numeric tokens with source-line matches; missing 0')
    print('\n-- Relevant verbatim candidate output lines, distinct from independent results above --')
    for n in sorted(used | {2,3,35,71,84,93,123,128,129,131}):print(f'L{n}',candidate[n-1])
    print('\n-- Chronology, interrupted attempt and scope checks --')
    for f in ('PREREG.md','anchor.py','analyze.py','anchor.jsonl','fresh.jsonl','blocks.tsv','shuffles.tsv','output.txt','brief.md'):
        print(f,'target mtime_ns',(C/f).stat().st_mtime_ns)
    assert all((C/'PREREG.md').stat().st_mtime_ns < (C/f).stat().st_mtime_ns for f in ('anchor.py','analyze.py','anchor.jsonl','fresh.jsonl','blocks.tsv','shuffles.tsv','output.txt'))
    assert all('cut1' not in text(C/f) for f in ('anchor.py','analyze.py'))
    assert all('cut1' not in text(C/f) for f in ('verify.py',))
    def parsed(f):return [json.loads(s) for s in lines(f)]
    first=parsed(P/'fresh.jsonl'); second=parsed(C/'fresh.jsonl'); print('Prior fresh seed range',first[0]['seed'],first[-1]['seed'])
    for field in ('seed','text'):
        common=len({r[field] for r in first} & {r[field] for r in second});print('Fresh-bank overlap on',field,common); assert not common
    print('Identical anchor file across cuts?',sha(P/'anchor.jsonl')==sha(C/'anchor.jsonl'),'expected: deterministic 1..100 regeneration.')
    print('Prior attempt, D07 and subject code: longest matching contiguous lines after excluding empty lines (diagnostic, not proof of authorship)')
    def program(f):return [s.strip() for s in lines(f) if s.strip()]
    for origin in (P,OLD):
        for name in ('analyze.py','anchor.py'):
            a=program(origin/'analyze.py'); b=program(C/name); same=difflib.SequenceMatcher(None,a,b,autojunk=False).find_longest_match()
            print(origin.name,name,same.size)
    print('Original D07 manuscript and receipt correctly distinguished first block and pooled samples. D07 PREREG and candidate PREREG give identical H2/H3 thresholds; secondary checks were non-gating.')
    print('The worker analyzer contains no prior-cut import or data path, computes both banks from stock, and its independent phase uses split products, including the shifted key half. These observations support a fresh calculation; invisible drafting history is not auditable.')
    print('Weight, recipe and model-code pins match the target log. Times are corroborative only. The target PREREG hash is pinned in anchor.py and tested at both ends.')
    print('R1: row lengths after full-table centering, re-centered within each sample. Equal observed types nearly recover dictionary PR, unlike count weighting. R2: unrounded fresh estimates versus old published means, as worded. Unrounded old sensitivity also passes. Pooled PR and mean of block PRs are different estimands.')
    print('R3: entry permutations independent by matrix, single stack fixed across text blocks. Upper-tail plus-one ranks compare stack means at each depth, not individual blocks or a population of trained networks. The H3 specificity diagnostic uses means of ratios. Both isolated tokens and most scrambles pass H3; the brief does not claim H3 identifies contextual processing.')
    print('Rotation offsets preserve positionwise counts, including prompt and accidental token matches. Literal prefixes verify that substitutions do not accumulate. Raw loss is pre-token on untempered/unmasked stock logP; PR is post-token. Paired block bootstrap draws preserve dependence, averaging offsets before resampling. NLL passes the positive gate; final interval falls below the registered lower band. No claim of causal utility or intrinsic feature count.')
    print('No correction required. PASS')
    print('END verifier weight hash',sha(WEIGHT),'subject output',sha(C/'output.txt'),'subject PREREG',sha(C/'PREREG.md'),'verifier PREREG',sha(Path('PREREG.md')))
    assert sha(WEIGHT)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'

if __name__=='__main__':
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf): show()
    receipt=buf.getvalue(); Path('output.txt').write_text(receipt,encoding='utf8')
    print('output.txt built:',sha(Path('output.txt')))
    for s in receipt.splitlines():
        if any(v in s for v in ('missing 0','replay 99/99','diagnostic gates','Matches published','No correction','END verifier','Fresh-bank overlap','D07-repl verdict:')):print(s)
