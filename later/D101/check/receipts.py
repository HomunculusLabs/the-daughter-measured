"""Assemble D101-v/output.txt. No model runs, no imports of D101 code or writes outside this directory."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib,re,json
from io import StringIO
from contextlib import redirect_stdout

HERE=Path(__file__).resolve().parent
assert Path.cwd()==HERE
UP=HERE.parent/'20261225-burn-D101'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return Path(path).read_text(encoding='utf8')
def numbers(text):return re.findall(r'[+−-]?\d+(?:\.\d+)?(?:e-\d+)?(?:/\d+)?%?',text)

# For each original number, manually assigned source and independently recomputed rows in the same order as the brief.
# IDs, configuration and formatting are included. The assertions below also check the correct field for short ambiguous tokens.
source=read(UP/'output.txt'); rerun=read('rerun.txt');addon=read('sensitivity.txt')
s=['']+source.splitlines();r=['']+rerun.splitlines();a=['']+addon.splitlines()
brief=read(UP/'brief.md');index=read(UP/'index_line.txt')
map_brief={
 2:[(1,18)],4:[(1,18)],
 8:[(234,162),(245,38)],
 10:[(21,26),(17,24),(19,25),(235,26),(1,26),(22,26),(22,26),(24,26)],
 11:[(73,30),(73,30),(21,32),(73,30),(72,29),(72,29),(72,29)],
 12:[(247,40),(247,40),(247,40),(245,38),(245,38)],
 13:[(86,45),(85,54),(85,54),(85,54)],
 14:[(113,64),(113,64),(121,57),(121,72),(121,72),(130,81),(126,77),(126,77),(110,62),(110,62),(110,62),(110,62)],
 15:[(164,112),(164,112),(164,112),(164,112),(164,112),(164,112),(169,114),(169,114)],
 16:[(198,121),(198,121),(198,121),(199,121),(258,119)],
 17:[(205,127),(205,127),(205,127),(205,127),(208,130),(208,130),(206,129),(206,129),(206,129),(227,158),(227,158)],
 19:[(233,161)],23:[(76,33),(256,132)]}
map_index={1:[(1,18),(234,162),(21,32),(86,45),(121,72),(164,112),(205,127),(208,130)]}

def evidence_map(doc,label,targets):
    n=0
    for lineno,line in enumerate(doc.splitlines(),1):
        vals=numbers(line); links=targets.get(lineno,[])
        assert len(vals)==len(links),(lineno,vals,links)
        if not vals:continue
        entries=[]
        for tok,(l,rn) in zip(vals,links):
            assert tok in s[l] and tok in r[rn],(line,tok,s[l],r[rn]);n+=1
            entries.append(f'{tok}→{l}:{rn}')
        print(f'{label} L{lineno}:',' '.join(entries))
    assert n==len(numbers(doc))
    print(label,'mapped numeric occurrences:',n,'; uncovered: 0')

def critical_fields():
    for i,j,snips,rnips in [
        (21,32,['strict both ways poems=5/330000'],['Strict hits 5 in 5/330000','not contiguous 0']),
        (22,26,['197238/330000 (59.769%)','625315/756822 (82.624%)'],['197238/330000 (59.769%)','625315/756822 (82.624%)']),
        (24,26,['一 937 625315 年:160635'],['一年=160635']),
        (72,29,['loose forward=5 reverse=16 opportunities=67'],['loose forward=5 reverse=16 opportunities=67']),
        (73,30,['strict forward=1 reverse=4 opportunities=9'],['strict forward=1 reverse=4 opportunities=9']),
        (74,31,['forward=1 reverse=4 opportunities=9'],['forward=1 reverse=4 opportunities=9']),
        (245,38,['53065213','rank=7','top="二"'],['53065213','rank 7 top 二']),
        (247,40,['53238378','rank=34','top="二"'],['53238378','rank 34 top 二']),
        (85,54,['B raw_bal_acc=25.000%','positive_pairs=6/15'],['accuracy=25.000%','positive=6/15']),
        (86,45,['predictions 一 二+兩 三 四: 1800 0 0 0'],["winners Counter({'一': 1800})"]),
        (87,45,['winner 0 / 1800'],['unconstrained digit winner count 0']),
        (113,64,['~一二三 四 0.003835036 25','三 三'],['~一二三 四 0.003835036 rank=25','unit=三 overall=三']),
        (121,72,['unit_wins=0/8','seen_share_of_pooled_units=0.993580'],['unit 0/8 seen share=0.993580']),
        (130,81,['unit_wins=2/8'],['unit 2/8']),
        (126,77,['~第四，第三，第二，第 一 0.865637931 1 0.866717429'],['~第四，第三，第二，第 一 0.865637931 rank=1 swapped=0.866717429']),
        (110,62,['positive=8/16 tail=38/120 p=0.316667'],['positive=8/16 tail=38/120 p=0.316667']),
        (164,112,['一兩三四=11.5786%','春秋冬夏風雨雪夢=0.2474%','higher=9/9','without 一=28.1067x','noun ratio=0.8693x'],['一兩三四=11.5786%','春秋冬夏風雨雪夢=0.2474%','individual=9/9','without 一=28.1067x','noun ratio=0.8693x']),
        (169,114,['ordinal ratio-of-pooled-odds=17.77702x','P(measure|兩)/P(measure|二)=0.86672x'],['lift=17.77702x','兩 vs 二 counter ratio=0.86672x']),
        (198,121,['selected=58 mass_before=0.1157856 after=0.0391458','rank_by_drop=1/96'],['row 58 before=0.1157856 after=0.0391458','rank=1/96']),
        (258,119,['[51, 58, 83] number active=3/96'],['3/96 [51, 58, 83]']),
        (205,127,['tail=13/362880','switches=35/36','trim_gap=+1.331803'],['tail=13/362880','switches=35/36','trimmed=+1.331803']),
        (206,129,['tail=102425/362880','switches=18/36'],['tail=102425/362880','switches=18/36']),
        (208,130,['no_num +1.420318 0.00003858 35/36'],['no numeral gap=+1.420318 nats switches=35/36']),
        (227,158,['rank-1 key=0/9','rank-1=4/9'],['open 0/9 within nouns 4/9']),
        (233,161,['batch checks=3800 single-prompt matches=22 max_abs_probability_gap=3.886e-16'],['3800 rows: 22 sentinels; max_abs_probability_gap=3.886e-16']),
        (234,162,['D101 PARTIALLY SUPPORTED 2/5 B=FAIL C=FAIL D=PASS E=PASS F=FAIL'],['D101 PARTIALLY SUPPORTED 2/5 B=FAIL C=FAIL D=PASS E=PASS F=FAIL']),
        (256,132,['tilde+measure only direct gap=+1.280396 wins=35/36'],['~ plus measure only gap=+1.280396 nats switches=35/36']),
        (257,133,['滴淚+片葉:-1.588722'],['滴淚+片葉:-1.588722'])]:
        assert all(x in s[i] for x in snips) and all(x in r[j] for x in rnips),(i,j,s[i],r[j])
    for lo,hi in [(72,29),(73,30),(74,31)]:
        assert 'any order of 二三四: 0' in r[hi]
        assert all('四' not in w or int(v)==0 for w,v in re.findall('([一二三四]{3}):(\\d+)',s[lo]))
    for i,j in zip(range(244,249),range(37,42)):
        assert s[i].split()[0]==r[j].split()[0] and re.search(r'P=\S+',s[i])[0] in r[j]
    for i,j in zip(range(218,227),range(149,158)):
        assert s[i].split()[:10]==[r[j].split()[0]]+r[j].split('raw ')[1].split()
    assert '3.886e-16' in a[20] and '1.221e-15' in a[21] and '3800' in a[21]
    assert '7/9 rising 人燈淚葉酒話手 falling 花月' in a[37] and 'without 冬 1.4955x' in a[38]
    for doc in [brief,read('brief.md')]:
        quotes=re.findall('“([^”]+)”',doc)
        assert len(quotes)==3
        for q in quotes:assert q in source and q in rerun
    print('PASS: units, denominators, signed fields, prompts, each ordered hit probability, all raw noun cells, quotations and source spot-check scope.')

def validate_files():
    for name in ['brief.md','corrected_index_line.txt','VERDICT.json']:
        text=read(name)
        if name=='VERDICT.json':
            obj=json.loads(text);assert set(obj)=={'verdict','notes'} and obj['verdict']=='FIX' and isinstance(obj['notes'],str)
        if name=='brief.md':
            assert text.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D101')
            assert re.findall('^## (.*)$',text,re.M)==['Verified','What it means','Open questions','Verification']
        if name=='corrected_index_line.txt':assert len(text.splitlines())==1 and text.startswith('D101')
        for k in numbers(text):
            assert k in rerun+addon,(name,k,'verifier numeric token missing')
            if name!='VERDICT.json':assert k in source,(name,k,'upstream numeric token missing')
        print(name,'sha256',sha(name),'numeric grep against independent measurements: PASS',len(numbers(text)),'tokens',('and original output.txt' if name!='VERDICT.json' else ''))
    follow=json.loads(read(UP/'followups.json'))
    assert all(num in source for item in follow for num in numbers(item['goal']))
    assert 'tags 個 59' in source and 'tags 杯 44 46 91' in source and 'tags 雙 51 58' in source
    print('Original follow-up tags checked: output 59 on 個, absent on 杯 and 雙; this is a proposed direction, not a measured relay.')

assert 'Independent rerun complete.' in rerun and 'Supplementary checks complete' in addon
for path in UP.iterdir():
    if path.name in ['PREREG.md','analyze.py','poem.txt','AUDIT.md','audit.py','brief.md','index_line.txt','output.txt','followups.json']:
        assert sha(path) in rerun and sha(path) in addon
for path in ['PREREG.md','analyze.py','engine.py','counting.py','measure.py','corpus.py','sensitivity.py','SENSITIVITY.md']:
    assert sha(path) in rerun+addon
assert sha(Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors') in r[1]
buf=StringIO()
with redirect_stdout(buf):
    print('D101-v independent verification. FIX concerns two interpretations, not any registered outcome.')
    print('Rows below refer to original D101/output.txt : independent D101-v/rerun.txt, not to the combined output.txt.')
    evidence_map(brief,'brief.md',map_brief);evidence_map(index,'index_line.txt',map_index)
    critical_fields()
    print('Original code trace: analyze.py:80-114 sampler and spot checks; 116-256 census and scan; 259-321 B; 324-393 C; 396-463 D; 466-521 E/F; 524-549 verdict. audit.py:22-69 replay, 73-97 swaps and active tags. Supplement is not used in any gate.')
    print('Calibration: list-only B fails and ideal logits pass. Adding a true-count boost atop the actual priors can move centered scores without changing the forced winner. C: reversal duplicates in the complete label orbit; its fraction is descriptive rather than an iid test. Constant and planted C behave as intended. D: the threshold alone is not unique to numerals; check matched-size alternative glyph sets and quantifiers below. E/F: row/column negative and planted diagonal positive controls pass; F sensitivity checked on actual matrix. No inference of general grammatical or mathematical ability.')
    print('Original scope exceptions: D pooled noun contrast vs individual glyphs, sensitivity.txt lines 24-38; batch sentinel vs full maximum, sensitivity.txt lines 15-21. All registered outcomes unchanged. No silent change to gates detected.')
    validate_files()
    print('Evidence inputs:',*[f'{file}={sha(file)}' for file in ['rerun.txt','sensitivity.txt','receipts.py']])
    print('Numeric audit and structural checks PASS. See independent computations below.')
combined=buf.getvalue()+'\n=== rerun.txt ===\n'+rerun+'\n=== sensitivity.txt (verifier only) ===\n'+addon
Path('output.txt').write_text(combined,encoding='utf8')
print(buf.getvalue())
print('output.txt sha256',sha('output.txt'))
