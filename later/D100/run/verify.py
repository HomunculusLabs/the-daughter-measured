"""Offline artifact checks: numeric transcription and an independent TSV reaggregation.
Run with the same dpy as analyze.py after the brief has been written.
"""
import sys
sys.dont_write_bytecode = True
import csv, hashlib, json, re
from pathlib import Path
from statistics import fmean

root=Path(__file__).resolve().parent
assert root==Path.cwd()
def text(file):
    return (root/file).read_text(encoding='utf8')
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

out=text('output.txt')
assert 'GATE hashes unchanged and numerical checks PASS' in out
assert 'GATE forced vs stock PASS' in out and 'GATE sampler vs stock PASS' in out
for p in ['analyze.py','PREREG.md','corpus.jsonl','panel.jsonl','contrasts.tsv','poem.txt']:
    assert digest(p) in out, p
w=digest('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
assert 'weights sha256 START '+w in out and 'weights sha256 END '+w in out
print('PASS source, data, poem and live weight hash receipts')
corpus=list(map(json.loads,text('corpus.jsonl').splitlines()))
assert len(corpus)==8192 and all(len(p)==81 and p[0]=='~' and '＊' not in p for p in corpus)
panel=list(map(json.loads,text('panel.jsonl').splitlines()))
assert len(panel)==len(set(r['poem_index'] for r in panel))==512
eligible={'我':[],'你':[]}
for i,p in enumerate(corpus):
    match=re.search('[~。，\n]([我你])',p[11:61])
    if match:
        s=match.group(1)
        eligible[s].append((i,p[:11+match.start(1)],s))
assert [(r['poem_index'],r['X'],r['realized']) for r in panel]==eligible['我'][:256]+eligible['你'][:256]
for s in ['不','沒','別','愛']:
    assert f'marker {s} n {sum(p.count(s) for p in corpus)} ' in out
for s in ('不愛','沒愛','別愛','不愛你','沒愛你','別愛你','我不愛你','你不愛我'):
    assert ' '+s+'='+str(sum(p.count(s) for p in corpus)) in out
print('PASS full prefix selection and support counts from saved stock-law corpus')
with open('contrasts.tsv',encoding='utf8') as f:
    cells={}
    for row in csv.DictReader(f,delimiter='\t'):
        key=(int(row.pop('panel_row')),row.pop('subject'),row.pop('marker'))
        assert key not in cells
        cells[key]={k:float(v) for k,v in row.items()}
        a=cells[key]
        assert abs(a['after愛_P你']*a['P愛']-a['P愛你'])<1e-12
        assert abs((1-a['copy_mass'])*a['vocab_only_你']+a['copy_part_你']-a['after愛_P你'])<1e-12
assert len(cells)==512*3*10
p=out.split('CONTRAST PRIMARY stock T=1')[1].split('SECONDARY specificity')[0]
ctrl='也還又只真再'
def mean(col,m,subjects='我你'):
    return fmean(cells[i,s,c][col] for i in range(512) for s in subjects for c in (ctrl if m=='C' else m))
gaps={}
for m in '∅不沒別'+ctrl+'C':
    vals=[mean('after愛_P'+token,m,s) for token in '你我' for s in '我你']
    gaps[m]=vals[0]-vals[1]
    expected='G '+m+' '+' '.join(f'{v:.5f}' for v in vals+[gaps[m]])
    assert expected in p,expected
    for s in '我你∅':
        expected='X'+s.replace('∅','')+m+' P愛=%.5f P愛你=%.5f'%(mean('P愛',m,s),mean('P愛你',m,s))
        assert expected in out,expected
for m in '不沒別':
    vals=[mean('TV_vs_'+r+'_'+stage,m) for r in ['C','bare'] for stage in ['imm','愛','愛O']]
    expected=f'TV {m} vs C [immediate 愛 愛O] '+' '.join(f'{v:.5f}' for v in vals[:3])+' vs bare '+' '.join(f'{v:.5f}' for v in vals[3:])
    assert expected in p,expected
    assert f'{m} TV_immediate - 2 TV_after愛 {vals[0]-2*vals[1]:.5f}' in p
assert f'G(bare)-G(不) {gaps["∅"]-gaps["不"]:.5f}' in p
assert f'G(不)-G(C) {gaps["不"]-gaps["C"]:.5f}' in p
mx=max(mean('TV_vs_restC_愛',m) for m in ctrl)
assert f'愛 TV(不,C)-maxLOO {mean("TV_vs_C_愛","不")-mx:.5f}' in p
print('PASS TSV reaggregation: paired means, gaps, probability products, pointer identities and TV margins',len(cells),'cells')
brief=text('brief.md');index=text('index_line.txt')
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
assert all('\n## '+title+'\n' in brief for title in ['Verified','What it means','Open questions'])
assert len(index.splitlines())==1
for blob in [brief,index]:
    assert out.split('D100 REGISTERED VERDICT ')[1].splitlines()[0] in blob
    nums=re.findall(r'(?:\d+\.\d+|\.\d+|\d+)(?:e[+-]?\d+)?',blob)
    missing=[n for n in nums if n not in out]
    assert not missing,missing
    print('PASS',len(nums),'numeric tokens in output.txt')
assert digest('explore.py') in out and 'GATE posthoc decomposition identity PASS' in out
questions=json.loads(text('followups.json'))
assert len(questions)<=2 and all(set(q)=={'title','goal'} for q in questions)
assert all(n in out for n in re.findall(r'\d+',text('followups.json')))
def split(mark):
    def terms(i,s):
        z=cells[i,s,mark]
        p=z['after愛_P你']; m=p+z['after愛_P我']
        return m,p/m
    return [terms(i,s) for i in range(512) for s in '我你']
pairs=list(zip(split('∅'),split('不')))
mt=sum((-1)**i*(x-y)*(a+b)/2 for i,((x,a),(y,b)) in enumerate(pairs))/512
ct=sum((-1)**i*(x+y)*(a-b)/2 for i,((x,a),(y,b)) in enumerate(pairs))/512
assert abs(mt+ct-gaps['∅']+gaps['不'])<1e-12
assert f'mass_term {mt:.5f} choice_term {ct:.5f}' in out and f'{100*mt/(mt+ct):.2f}%' in out
print('PASS exploratory reaggregation, followup, deliverable structure and registered verdict')
