"""Run via dpy in the audit directory AFTER dpy rerun.py > rerun.txt. Output is the combined audit trail."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import re,csv,json,hashlib
from collections import Counter
here=Path.cwd();assert here.name=='20261225-burn-D65-brief-v'
origin=here.parent/'20261225-xmas-D65'; writer=here.parent/'20261225-burn-D65-brief'
source=(origin/'output.txt').read_text(); rows=['']+source.splitlines()
supp=(here/'rerun.txt').read_text(); rr=['']+supp.splitlines()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert 'Differences against frozen calculations: []' in supp and 'MISMATCH' not in supp
assert sha(here/'PREREG.md') in supp and sha(origin/'output.txt') in supp
assert all(sha(p) in supp for p in writer.iterdir() if p.is_file())
assert not (writer/'output.txt').exists()
print(supp)
print('--- Original writer check re-executed during verification; no result file was left in the writer folder. Only the two relative document input paths are pointed at the writer directory. This is NOT a substitute for numerical reproduction. ---')
path=writer/'check_receipts.py'; script=path.read_text()
assert sha(path)=='0f3c22594ee491bdfd4a879756cc5859f2f186d2ed1814b0f8f68fff0f681e4f'
for f in ['brief.md','index_line.txt']:
    assert script.count(f"Path('{f}')")==1
    script=script.replace(f"Path('{f}')",f'Path({str(writer/f)!r})')
try:
    exec(compile(script,str(path),'exec'),{'__name__':'__main__','__file__':str(path)})
except Exception as e:
    print('Writer check failed:',repr(e))
print('--- End original writer check. Independent numeric ledger follows. ---')
print('Legend: O = original 20261225-xmas-D65/output.txt, R = independent rerun.txt above. No writer output.txt was available. Numerical metadata are identified separately from measures. The registered verdict count is tallied from O363 and independently derived at R118. For board population, 20 is from the source DOM at R40, not the mother count.')
num=re.compile(r'\d\d:\d\d:\d\d|\d{4}-\d\d-\d\d|\b[DUZ]\d+|[+-]?\d+(?:,\d{3})*(?:\.\d+)?%?')
def nums(x):return num.findall(x)
# Each entry keyed by actual sentence in the original proposal or replacement, to catch misattributed digits.
refs=[
 (['**Short answer'],[20,31,42,43,44,117],[59,61,64,66,67,68,184]),
 (['**Preregistered verdict'],[10,244,245,246,247,363,365,366],[118,119]),
 (['**Whose words','**What was counted'],[2,18,19,20,26,33,34],[39,57,59,179]),
 (['The run recovered','The parser recovered'],[10,23,24,25],[121,122]),
 (['- **The zero','- **The listed'],[70,71,223],[47,49,51,54,94,98]),
 (['- **The son'],[49,72,106,239,245],[46,62,123,126]),
 (['- **No cat','- **No listed'],[131,132,136,247],[87]),
 (['**Correction to D58'],[10,26,252,266,267],[127,128,129,130,142]),
 (['**What they say','**Common phrases'],[145,146,193,194,195,224,254,255,256],[100,101,102,103,104,105,106,107]),
 (['**How much','**Coverage is'],[31,257,261,263,265],[40,41,181,183,184,185,190]),
 (['**Which Chinese'],[11,272],[146,151]),
 (['- **Date and place'],[1,272,273,357],[45,151,152]),
 (['- **Running text'],[272,273,285,292],[156,158,159,160]),
 (['**Do those'],[299,301,302,322,329],[159,160]),
 (['- The six characters','- 妹'],[322,323,324],[161,162,163,164,165,166,167]),
 (['- Across all','- The pooled'],[328,329,332,333],[168,169,172]),
 (['- Hume'],[326,338,355,356],[44,161,162,173,175]),
 (['The agents write','The wedding announcement'],[116,117,118],[43,46,64,125]),
 (['There is a direct','**他'],[75,76,253],[36,41,61]),
 (['- **Sources.**'],[8,13,362],[2,12,28,29,30,31]),
 (['- 2026-12-25 [['],[10,20,31,42,43,44,49,75,76,106,117,224,245,266,299,329,332,356,363,365],[36,59,61,62,64,66,67,68,73,100,118,119,130,159,169,172,184])]
meta={'2026-12-25','20261225','D65','D58','D36'}
indexpath=Path('Daughter EIM1 - Briefs Index.md')
indexprev=indexpath.read_text()
linkprefix='[[Briefs/'
assert linkprefix in indexprev
print('Ledger note: the initial global check flagged the -59 in 50-59 as a negative measurement. Checked the exact directory prefix against the actual Briefs Index:',linkprefix)
lookup={'father':[42,43,44],'mother':[45],'sister':[46],'wife':[47],'bride':[48],'daughter':[50],'son':[49]}
print('Metadata anchors: project daughter-eim1, source URL surviving the -eim1/ link, date 2026-12-25, D65, D58, D36 and 20261225, 50-59 Action/50 - Active Projects/Daughter EIM1. Writer and auditor folders are under the same lane as',str(origin))
print('Original source rows for all quantitative checks (distinct; 1-based):')
for k in sorted(set(j for _,os,_ in refs for j in os)|set(range(42,51))):print(f'O{k}: {rows[k]}')
for name,folder,file in [('writer',writer,'brief.md'),('writer index',writer,'index_line.txt'),('corrected',here,'brief.md'),('corrected index',here,'corrected_index_line.txt')]:
    p=folder/file; text=p.read_text(); print(name,sha(p)); total=0;checked=0
    if 'index' in name:
        assert len(text.splitlines())==1 and '[[Briefs/D65 - ngrams over the family\'s recovered letters|' in text
        assert text.split('|')[1].split(']]')[0]==(folder/'brief.md').read_text().split('# ',1)[1].split('\n')[0]
        assert '(runs/20261225-xmas-D65)' in text
    else:
        assert f'run: om:{origin}' in text and 'runner-astra' in text
        assert all(f'## {label}\n' in text for label in ['Verified','What it means','Open questions']+(['Verification'] if folder==here else []))
    for i,line in enumerate(text.splitlines(),1):
        raw=nums(line);total+=len(raw)
        if not raw:continue
        fields=line
        if 'index' in name:fields=line.split('): ',1)[1]
        elif i<12:fields=''
        else:fields=fields.replace('eim1/','eim/').replace('20261225-burn-D65-brief-v','auditpath')
        values=[w for w in nums(fields) if w not in meta]; checked+=len(values)
        if not values: print(f'L{i} {raw} metadata only');continue
        if line.startswith('|'):
            key=line.split()[1].strip(','); ids=lookup[key]
            for j in ids:
                row=rows[j].split();assert row[4:7]+[row[1]]==values
                alt=next(u for u in rr if u.startswith(row[0].lower()+' '));assert alt.split()[1:5]==values
            print(f'L{i} {raw} exact cells in O{ids} & recount');continue
        labels,oids,rids=next(rec for rec in refs if any(line.startswith(label) for label in rec[0]))
        ores=' '.join(rows[k] for k in oids);rv=' '.join(rr[k] for k in rids)
        missing=[n for n in values if n not in ores and n not in rv]
        print(f'L{i} {raw} -> O{oids} R{rids} missing={missing}')
        assert not missing
    print('All number occurrences:',total,'empirical or evidence IDs:',checked,'metadata:',total-checked)
    print('Missing literal substrings vs original output alone (including metadata):',sorted(set(nums(text))-{v for v in nums(text) if v in source}))
    coverage=source+'\n'+supp
    if 'index' in name:
        assert linkprefix in text
        coverage+='\n'+linkprefix
    residual=[val for val in nums(text) if val not in coverage]
    assert not residual,residual
    for q in re.findall('“([^”]+)”',text):
        assert q in source or q in supp or q in (origin/'PREREG.md').read_text(),q
    print('Quotation and locator checks passed.')
print('Original and amended claims, protocol and scope checks:')
plan=(origin/'PREREG.md').read_text().splitlines()
for a in [18,24,25,44,62,69,70,71,72,74,77,85,86,87,93,94,95,96,97,104,106,107,108,116,154,155,161,162,163,164,165,166,167,168]:print(f'P{a}: {plan[a-1]}')
print('''1. The Opus preregistered M1–M4 decision rule yields PARTIALLY SUPPORTED. This was a D58-informed cross-check; the investigator disclosed the early look, the expected visible-son failure and the prior knowledge of 郎, and the dated span, attribution, T2, tie and Linnaeus changes. No reversal of a registered primary prediction. M1 code adds a page-wide veto beyond AGENT (analyze.py:272); that discrepancy is inert as the page-wide search was negative. Date code uses > rather than >= for lateness; the independent strict-before reconstruction agrees. No registered claim depends on the exploratory drop-six reanalysis. The editorial PREREG was retrospective. The target has a script but not the requested output record.
2. Hidden-versus-rest is precedence, not exclusive source presence: corpus.py:516-521 and M031/W04 trace. The raw page, rendered text, hidden labels and inflated story do not refute the lexical zero. Raw file-name/compressed matches are not language. The lone son line is a Turing excerpt also inside a joint work. Only the English male groups and the eight-character list exclude 郎; the preregistered wider inventory includes it. The interpretation as groom is a possibility, not a demonstrated referent. 他 is a token, not a label for a particular person.
3. Pronouns 202 versus 5 are word-list counts only: final apostrophe-s stripped, not all contractions. The tie was handled conservatively after seeing it. Sound hits include tone, not necessarily discussions of the model. Male positives and female positives verify the lexical test. A zero in the family pairs or triples is entailed, not a statistically independent replication. Neither 0.5^10 nor the board tests provide power to infer a zero across the unseen archive, where prevalence, clipping and selection are unknown.
4. The chart covers 20 agents. 277 counts grouped utterances with a board version, not confirmed distinct source IDs. Some join more than one timestamp. Cut markers and first Latin tokens proxy for openings. The binomial comparisons and the earlier independent-character draws quantify contrasts under stated nulls only. T2's high score and the sister gaps reproduce. An unchanged draw pool following observed-only deletion is not a matched null. Matching both exclusions gives the same qualitative negative result. Hume's nominal p is above the single-passage multiplicity threshold and cannot identify membership. These are qualifications to the filing, not new registered claims.
5. No writer, experiment, model, lane state, vault, or repository files edited. Reproduce locally in this audit folder using campaign dpy rerun.py > rerun.txt and then dpy finalize.py > output.txt. audit.py runs via import. D58 supplies item locations; original D65 grouping reused and checked, not a wholly new editorial labeling exercise. The supplied check script is re-executed above solely as corroboration. Parent's broken-copy tests are attributed, not re-enacted.''')
assert '郎' in plan[61] and 'ALL PASS' in (origin/'verify.txt').read_text()
verdict=json.loads((here/'VERDICT.json').read_text());assert set(verdict)=={'verdict','notes'} and verdict['verdict']=='FIX';print('VERDICT:',verdict)
weight=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
print('Final weight hash:',sha(weight));assert sha(weight) in supp and sha(weight) in source
print('Audit complete. Original quantitative verdict reproduced; editorial outcome FIX.')
