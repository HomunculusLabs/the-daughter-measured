"""D95-v source/number concordance. No model execution. Run via dpy after audit.py."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import re,hashlib,json
orig=Path('../20261225-burn-D95')
ref=(orig/'output.txt').read_text()
src=ref.splitlines()
ours=Path('output.txt').read_text().split('\nCONCORDANCE\n')[0]
assert 'REPLAY COMPLETE' in ours and 'unmatched rows 0' in ours and 'MISMATCH' not in ours
# Include the registered thresholds as stated; also checked against the rerun decisions.
assert src[52]=='thresholds: H1 75% and +8 pp; H2 15%, 50% and +10 pp; H3 +10 pp; H4 +5 pp and 20%; n>=500 in >=100 poems per decision subset'
header='\nRegistered D95 '+src[52]+'\n'
if header not in ours:ours+=header

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for p in orig.iterdir():assert sha(p) in ours,p
assert sha('PREREG.md') in ours and sha('replay.py') in ours and sha('audit.py') in ours
notes=[]
def add(*s):notes.append(' '.join(map(str,s)))
def tokens(s):return re.findall(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?%?',s)
def hits(prefix):
    lines=[j for j,line in enumerate(src,1) if line.startswith(prefix)]
    assert len(lines)==1,(prefix,lines)
    return lines[0]

def support(doc,j,line,indices):
    figures=tokens(line)
    for v in figures:
        assert v in ref,(doc,j,v,'original')
        assert v in ours,(doc,j,v,'replica')
        assert any(v in src[i-1] for i in indices),(doc,j,v,indices)
    add(doc,'line',j,'-> D95 output lines',','.join(map(str,indices)),'tokens',' '.join(figures))

sources=[
    ('tags: [daughter-eim1, brief, runner-astra]',[1]),
    ('# D95',[1]),
    ('PARTIALLY SUPPORTED',[68,50,188,277,21]),
    ('The distinction that matters',[1,122,188]),
    ('V is the local',[1,122,188]),
    ('Full readout',[122,188]),
    ('| Final winner',[122,188]),
    ('Other marks are',[1,15,16,17,103,105]),
    ('- H1',[53,54,55,56,123,124,125]),
    ('- H2',[53,57,58,59,60,196,197,288,289]),
    ('- H3',[53,61,111]),
    ('- H4',[53,62,63,64,65,66,67,201,202,96]),
    ('Method and checks',[1,2,21,22,24,26,29,40,43,52,619]),
    ('A choice can depend',[309]),
    ('The distinction also runs',[252,194]),
    ('The tuned local',[252,194]),
    ('- Corrected',[188]),
    ('- Clarified',[96,123,201,202,288]),
    ('- Independent',[1,10,21,22,24,26,35,50,52,68,188,619]),
]

def verify(path,doc):
    lines=path.read_text().splitlines()
    assert lines[:3]==['---','tags: [daughter-eim1, brief, runner-astra]','---']
    assert [l for l in lines if l.startswith('## ')]==['## Verified','## What it means','## Open questions']+(['## Verification'] if doc=='corrected' else [])
    assert not any('pending' in l for l in lines)
    tables=0;count=0;measurements=0
    for j,line in enumerate(lines,1):
        if not tokens(line):continue
        count+=len(tokens(line))
        if line.startswith('| ') and 'Final winner' not in line:
            tr='M' if tables<9 else 'V'
            pretty=['Stanza `~`','Stop 。','Other marks','我你妳君','Images','Particles','Verbs','Other','All'][tables%9]
            tag=['stanza','stop','marks','person','image','particle','verb','other','all'][tables%9]
            suffix='all ' if tag=='all' else f'by-{tr}1 {tag} '
            inds=[hits(tr+'r '+suffix),hits(tr+'t '+suffix)]
            raw,tuned=[src[ix-1] for ix in inds]
            def get(s,prefix):return s.split(prefix+'=',1)[1].split()[0]
            expect=[pretty,get(raw,'n'),get(raw,'stable'),get(raw,'L0hit'),*tuned.split('stable=')[1].split()[:3]]
            assert get(tuned,'n')==expect[1]
            if tr=='M':
                inds.append(hits('overrides '+tag+' '));expect.append(src[inds[-1]-1].split()[3])
            cells=[v.strip() for v in line.strip('|').split('|')]
            assert cells==expect,(doc,j,cells,expect)
            measurements+=len(cells)-1
            support(doc,j,line,inds);tables+=1
        else:
            matches=[seq for p,seq in sources if line.startswith(p)]
            assert len(matches)==1,(doc,j,line)
            support(doc,j,line,matches[0])
    assert tables==18
    add(doc,'tables: data rows',tables,'numeric cells',measurements,'all numeric occurrences incl metadata',count)
verify(orig/'brief.md','original')
verify(Path('brief.md'),'corrected')
for path,name in [(orig/'index_line.txt','original index'),(Path('corrected_index_line.txt'),'corrected index')]:
    body=path.read_text().strip();assert len(body.splitlines())==1
    support(name,1,body,[1,50,52,57,58,59,61,68,188,288])
for entry in json.loads((orig/'followups.json').read_text()):support('followup',1,entry['goal'],[1,309])
# Source-level guards on details not numerically identified by token presence.
script=(orig/'analyze.py').read_text()
for excerpt in ['8*current + torch.arange(T).view(1,-1)//10','(torch.arange(T)>=7)','top[...,0]>=2*top[...,1]','first, middle, last = eh&ah, (~eh)&ah, ~ah','counts[strata,target].double() / sizes[strata]','h1a and h1b,h2a and h2b and h2c,h3,h4a and h4b','ci(x)[1]>=bar','a>=500 and b>=100','trdata[k].argmax(-1)','load(threads=1)']:
    assert excerpt in script,excerpt
    n=script[:script.index(excerpt)].count('\n')+1
    add('analyze.py line',n,excerpt)
assert 'first agreed at layer 1' in (orig/'brief.md').read_text() and 'first agreed at layer 1' not in Path('brief.md').read_text()
assert 'return=3.21%' in src[187] and 'stable=67.20% 20.59% 12.21%' in src[187]
assert 'PARTIALLY SUPPORTED 3/4 H1 H2 H3 H4 [True, True, False, True]' in ours
# Scientific notation and method are reviewed in context, not split at the exponent.
assert '1.89e-15' in src[42] and 'M 1.89e-15' in ours
indices=[hits('overrides inputs>=8 '),hits('6 ⏎ marks '),hits('Vt->M1 all '),hits('sample all ')]
assert 'Mt0=81.88%' in src[indices[0]-1]
assert src[indices[1]-1].split()[3:11]==['3432','250','3538','94.35%','14.95%','56.88%','28.18%','92.92%']
assert 'hits-to-M1 58.27% 71.08% 77.09%' in src[indices[2]-1]
assert 'M1=45.70%/' in src[indices[3]-1]
add('The headline should describe first stable agreement, NOT first agreement; the original partition and bet outcomes stand.')
add('Source PREREG, output, code, index, brief, followup and poem SHA256 unchanged, digits concordant.')
result=json.loads(Path('VERDICT.json').read_text())
assert set(result)=={'verdict','notes'} and result['verdict']=='FIX' and isinstance(result['notes'],str)
assert all(tok in ours for tok in tokens(result['notes']))
for event in ['last 20000 of 163840 12.21%', 'returned 5267 of 163840 3.21%', 'firstever 14733 of 163840 8.99%']:
    assert event in ours
add('VERDICT.json schema, evidence, headings and corrected index checked: FIX')
for p in ['brief.md','corrected_index_line.txt','VERDICT.json','receipts.py']:add('Audit artifact',p,sha(p))
w=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
assert sha(w)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
add('Final live SHA256',sha(w))
add('CONCORDANCE COMPLETE')
Path('output.txt').write_text(ours+'\nCONCORDANCE\n'+'\n'.join(notes)+'\n')
for n in notes:
    if 'tables' in n or n.startswith(('Final','The headline','CONCORDANCE','Source PREREG')):print(n)
