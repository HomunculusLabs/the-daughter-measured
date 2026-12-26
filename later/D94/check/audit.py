"""Line-by-line receipt audit and packaging. dpy audit.py [sources|final].
Runs without imports from the model or either analysis; original records read-only.
"""
from pathlib import Path
import sys, re, hashlib, csv, datetime, statistics, math
sys.dont_write_bytecode=True
here=Path(__file__).resolve().parent
assert Path.cwd()==here and here.name=='20261225-burn-D94-v'
original=here.with_name('20261225-burn-D94')
file=Path('output.txt').open('w',encoding='utf8',buffering=1)
def note(*items): print(*items,file=file)
def sha(b):return hashlib.sha256(b).hexdigest()
def rh(name):return sha((original/name).read_bytes())
def exact(name):return (original/name).read_text()
def line(path):return path.read_text().splitlines()
def pull(text):return re.findall(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?',text)
source=exact('output.txt'); data=['']+source.splitlines()
brief=['']+exact('brief.md').splitlines(); idx=exact('index_line.txt')
assert len(idx.splitlines())==1 and brief[2]=='tags: [daughter-eim1, brief, runner-astra]'
assert {'## Verified','## What it means','## Open questions'}<=set(brief)
assert rh('brief.md')=='05bfdeed905bed5216ef6c3204618f3a87e5f27d7a6f68d3c155efe8fa3adafb'
assert rh('index_line.txt')=='d4c4e9ceb32ddd3c8bde6eaf27e53b2f559ccf4b9c796b074d76a72907a964e4'
assert rh('output.txt')=='cdc8cd9ecf956644cc5a583ca9dcd3dabf0f35daea0d3b7956643bbfcfa46a48'
assert sha(Path('PREREG.md').read_bytes())=='66be66133d4a2d7dd694c13e28fcbbaf8ab642359cc9ee56504a5977a7563f2d'
note('D94-v | independent verification | 2026-12-25 | original source locked')
for name in ['PREREG.md','ADDENDUM.md','SUPPLEMENT.md','replay.py','independent.py','stats_ext.py','supplement.py','audit.py']:
    note('local',name,sha(Path(name).read_bytes()))
for p in sorted(original.iterdir()):
    note('original',p.name,rh(p.name),'mtime',datetime.datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat())
prim,tail=source.split('\nEXPLORATORY APPENDIX')
assert sha(prim.encode()) in tail and sha(prim.encode()) in exact('ADDENDUM.md')
assert rh('tails.py') in tail and all(rh(x) in prim for x in ['PREREG.md','analyze.py','features.tsv','tags.tsv'])
assert exact('poem.txt') in prim
assert rh('PREREG.md') in exact('analyze.py')
assert (original/'PREREG.md').stat().st_mtime<(original/'analyze.py').stat().st_mtime<(original/'tags.tsv').stat().st_mtime<(original/'ADDENDUM.md').stat().st_mtime<(original/'output.txt').stat().st_mtime<(original/'brief.md').stat().st_mtime
note('Order and SHA checks consistent (not proof of precommitment outside these records). Primary SHA256',sha(prim.encode()))
weight=Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'
w=sha(weight.read_bytes()); assert w=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90' and w in data[3] and w in data[445]
note('Stock SHA256 before and after original + live',w)
assert sha((here.parent/'20261225-xmas-D70'/'main-stock.jsonl.gz').read_bytes()) in data[6]
# D94-v human-reviewed crosswalk, not a document-wide substring check.
# Each numeric claim must be found among the cited related local records; affirm
auth={
 2:([1,4],'project tag EIM1 (identifier, not a measurement)'),4:([1],'identifier'),6:([446,31,75,76,77,179],'registered result, learned held-out FVE, direction of both tag contrasts, failed context'),
 10:([1,3,4,6,7,8,9,10,11,445],'D70, data and split, stock check, reader and digests'),
 12:([4,19,20,31],'width, bank size, support and update passes'),
 16:([31],'learned-A'),17:([32],'learned-B'),18:([39],'state-0'),19:([36],'signed-PCA'),20:([37],'ReLU-write'),21:([38],'signed-input-axes'),22:([33],'currentId'),23:([4,34],'dense-AllReLU'),
 25:([43,49,51,55,56,57,67,68,69,4],'max of each family, best draw and PCA paired gaps, interval size and unit'),
 29:([4,74,75,76,77,78,79,80],'eligibility, macro r for three banks, bootstrap gaps and reselected card null'),
 31:([75,76,77,89,83,287,185],'removed modes, rows 20 and 40, atom 101 current top characters'),
 33:([164,165,166,167,168,169,174,179,495],'failed gate count, correlations, paired selection, r cuts; 0.60 criterion independently checked in PREREG and code'),
 35:([181,182,183,184,453,257,317,466,477],'train-selected comparisons, exploratory counts, peak contexts and B r')}
# For 0.60 the registration and analyze.py line 430 specify the actual threshold.
reg=exact('PREREG.md'); code=exact('analyze.py')
assert '≥0.60' in reg and 'ab[i]>=.60' in code and 'r>=.40 and r>cut' in code and 'good=len(subset)>=2' in code
assert 'max absolute within-id' in reg and 'mean test r' in reg and '1000 resamples of entire' in reg
assert 'both' in reg and 'out' in reg
allbrief=[]
for i,s in enumerate(brief):
    nums=pull(s)
    if not nums:continue
    refs,what=auth[i]; pool='\n'.join(data[k] for k in refs)
    missing=[n for n in nums if n not in pool]
    assert not missing,(i,s,missing)
    allbrief.extend(nums);note(f'B{i} -> D94 output {refs}: {what}. tokens',', '.join(nums))
for token in pull(idx): assert token in source and token in allbrief,token
note('All numeric tokens with multiplicity: brief',len(allbrief),'index',len(pull(idx)),'missing 0')
note('Index:',idx.rstrip())
# Tie all table columns together, not arbitrary scattered tokens.
for i in range(16,24):
    rr=data[auth[i][0][-1]]; cells=[e.strip() for e in brief[i].split('|')][2:5]
    assert rr.split()[1]==auth[i][1] and rr.split()[2:5]==[a+'='+b.replace('—','-') for a,b in zip(['FVE','within','KL'],cells)]
for i in (68,69,78,79):
    assert data[i].split()[4].split('=')[-1]+' '+data[i].split('CI95=')[1].split(']')[0]+']' in brief[25 if i<70 else 29]
for j,key in enumerate(('state','iso','cov')):
    entries=[x.split() for x in data if x.startswith('RECON '+key+'-') and '/k=' not in x]
    assert len(entries)==[8,4,4][j]
    fve=[float(e[2].split('=')[1]) for e in entries]; assert f'{max(fve):.5f}' in brief[25]
    note(key,'unbudgeted variants removed:',len(entries),'draws, maximal test FVE',max(fve))
for table,prefix in [('tags.tsv','TAG '),('features.tsv','FEATURE ')]:
    tab=exact(table).splitlines(); assert tab[0] in prim
    assert [s[len(prefix):] for s in data if s.startswith(prefix)]==tab[1:]
    note('All',len(tab)-1,table,'data lines reproduced in original output')
with (original/'tags.tsv').open() as f: tags=list(csv.DictReader(f,delimiter='\t'))
assert len({row['row'] for row in tags})==len(tags)==80
for key,num in [('rAtom',75),('rNeuron',76),('rFrozen',77),('rMinusModal-A',75),('rMinusModal-N',76),('rMinusModal-F',77)]:
    avg=statistics.mean(float(r[key]) for r in tags); field='modeRemoved' if 'Modal' in key else 'testMacroR'
    true=float(data[num].split(field+'=')[1].split()[0])
    assert abs(avg-true)<1.01e-5
    note('Mean of rounded table',key,'%.8f'%avg,'reported',f'{true:.5f}')
for row,col,r1,r2,ch in [('20','212','0.76033','0.00929','月'),('40','101','0.88604','0.87095','梨')]:
    rec=next(r for r in tags if r['row']==row); assert (rec['atom'],rec['rAtom'],rec['rMinusModal-A'],rec['modal'])==(col,r1,r2,ch)
    assert all(n in brief[31] for n in (row,col,r1,r2,ch))
with (original/'features.tsv').open() as f: atoms=list(csv.DictReader(f,delimiter='\t'))
assert [int(a['atom']) for a in atoms]==list(range(256))
nonzero=sum(int(a['testN']) for a in atoms); budget=51200*6
note('Actual nonzero coefficients from summed original testN',nonzero,'of',budget,'budgeted, short by',budget-nonzero,'mean',nonzero/51200)
assert f'{nonzero/51200:.4f}' in data[31] and 'at most 6' in brief[12]
assert not any(float(a['rN'])==.5 or float(a['rTag'])==.5 or float(a['rB'])==.7 for a in atoms)
kept=[a for a in atoms if float(a['rN'])<.5 and float(a['rTag'])<.5 and float(a['rB'])>=.7]
assert all(int(a['testN'])>=100 for a in kept)
pure=[a for a in kept if any(a[side].split(':')[-1]=='100' for side in ('currentTop100','prevTop100'))]
assert len(pure)==23 and len(kept)==41 and f'{len(pure)}/{len(kept)}' in brief[35]
for i,prev,fit in ((71,'~:100','0.98497'),(131,' :92,⏎:8','0.92823')):
    a=atoms[i]; assert a in pure and a['currentTop100']=='我:100' and a['prevTop100']==prev and a['rB']==fit
    assert fit in brief[35]
assert all(x in atoms[101]['currentTop100'] for x in '梨玉白青')
contexts=[s.split() for s in data if s.startswith('CONTEXT ')]
assert len(contexts)==10
for row in contexts:
    ra,rb=[float(z.split(':')[-1]) for z in row[3:5]]; agree=float(row[-2].split('=')[-1]); assert not (min(ra,rb)>=.4 and agree>=.6)
assert max(float(r[-2].split('=')[-1]) for r in contexts)<.6
for n in [169,174]:
    t=data[n].split(); assert all(a.split(':')[-1] in brief[33] for a in t[3:(7 if n==169 else 5)]) and t[-2].split('=')[-1] in brief[33]
note('Original R/T/C, example row/member/activation pairings, top-100 subgroup and all context decisions verified from populated records.')
if len(sys.argv)>1 and sys.argv[1]=='final':
    assert 'ANCHOR PASS' in Path('anchor.txt').read_text()
    note('\n--- SOURCE ANCHOR ---\n'+Path('anchor.txt').read_text())
    note('--- INDEPENDENT ANALYSIS ---\n'+Path('independent.txt').read_text())
    note('--- INDEPENDENT SUPPLEMENT (see SUPPLEMENT.md) ---\n'+Path('supplement.txt').read_text())
    note('--- VERIFIER REPLAY: complete measured output, times and primary hashes local to D94-v ---\n'+Path('replay.txt').read_text())
    note('--- RECHECK ---')
    rep=Path('independent.txt').read_text().splitlines()+[r for r in Path('supplement.txt').read_text().splitlines() if r.startswith(('Supplement ', 'After supplement '))]
    def match(prefix):
        hits=[l for l in rep if l.startswith(prefix)]
        assert len(hits)==1,(prefix,hits)
        return hits[0]
    assert w in match('Weights after ') and w in match('Weights before ')
    assert w in match('After supplement ')
    assert 'R True T True C False' in match('Independent gate decisions ')
    assert '153600 draws' in match('1920 unique ')
    pairs=[]
    def cmp(field,original,measured):
        pairs.append((field,str(original),str(measured)))
    def field(s,key):return s.split(key+'=')[1].split()[0]
    for s in data:
        if s.startswith('RECON ') and '/k=' not in s:
            key=s.split()[1]; measured=match(f'R independent {key} ')
            for f in ('FVE','within','KL'):
                if field(s,f)=='-': continue
                receipt=measured
                if f=='KL' and key in ['iso-0','cov-0']:
                    assert field(measured,f)=='-'
                    receipt=match('Supplement '+key+' ')
                cmp(key+' '+f,field(s,f),field(receipt,f))
    for i,key in ((75,'learned-A'),(76,'ReLU'),(77,'state-0')):
        measured=match(f'T {key} train-picked ')
        cmp(key+' T',field(data[i],'testMacroR'),field(measured,'mean'))
        cmp(key+' T without modal',field(data[i],'modeRemoved'),field(measured,'omission'))
    for i,key in ((68,'R learned-A minus state-4 '),(69,'R learned-A minus signed-PCA '),(78,'T learned-A minus ReLU '),(79,'T learned-A minus state-0 ')):
        gap=match(key).removeprefix(key).split(' [')[0]
        cmp(key+'gap',data[i].split()[4].split('=')[1],gap)
        for j,(q,r) in enumerate(zip(data[i].split('CI95=[')[1].split(']')[0].split(', '),match(key).split('[')[1].split(']')[0].split(', '))): cmp(key+'CI endpoint '+str(j),q,r)
    tv=match('T shuffles ')
    for i,name in enumerate(['nullMean','null95','nullMax']):cmp('T '+name,field(data[80],name),tv.split()[3+2*i])
    for words in contexts:
        s=match('C '+words[1]+' ')
        for j,name in enumerate(['A','B','ReLU','state-0']):cmp('C '+words[1]+' '+name,words[j+3].split(':')[-1],field(s,name))
        cmp('C '+words[1]+' AB',words[7].split('=')[1],field(s,'AB'))
        cmp('C '+words[1]+' positives',words[2].split('=')[1],field(s,'positives'))
        assert 'pass=False' in s
    for orig_field,new_field in [('95th','p95'),('largest','max')]:
        cmp('C null '+orig_field,field(data[168],orig_field),match('C max-family ').split(new_field+' ')[1].split(',')[0])
    for i in [71,131]:cmp('Atlas rB '+str(i),atoms[i]['rB'],match(f'Atlas atom {i} ').split('test match ')[1].split(',')[0])
    assert '41/256 qualify, either fixed 23/41' in match('Atlas independent: ')
    diff=[p for p in pairs if p[1]!=p[2]]
    note('Independent numerical comparisons (FVE/within/KL, R/T gaps and CIs, macro and omitted tags, nulls, all C correlations and counts, example cross-fit):',len(pairs),'at printed precision; exact',len(pairs)-len(diff),'differing',len(diff))
    for fieldname,x,y in diff: note('CHECK DIFFERENCE',fieldname,'D94',x,'independent',y,'abs diff',abs(float(x)-float(y)))
    assert w==sha(weight.read_bytes()) and rh('output.txt')==sha(source.encode())
    note('Final stock SHA256',w,'D94 output SHA256',rh('output.txt'))
file.close()
print('Audit OK. Numeric mentions brief/index',len(allbrief),len(pull(idx)), 'missing 0; context records',len(contexts),'tag rows',len(tags),'atoms',len(atoms))
