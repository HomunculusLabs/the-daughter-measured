"""Independent, stdlib-only receipt checks for D78's reported run. No model imports."""
from pathlib import Path
import csv, sys, re, hashlib, math
from collections import Counter

ROOT=Path(__file__).resolve().parent
assert ROOT==Path.cwd()
rd=lambda p:Path(p).read_text(encoding='utf8')
hashfile=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(name):
    with open(name,encoding='utf8') as f: yield from csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE)

def check(condition,desc):
    if not condition: raise ValueError(desc)
    print('PASS',desc)

def inside(v): return v in ('single','few')
def prop(a,b): return f'{a}/{b} ({100*a/b:.1f}%)' if b else '0/0 (NA)'
def cap90(lst):
    vals=sorted([v for v in lst if v>0],reverse=True); tot=sum(vals); run=0
    if not tot:return 0
    for i,w in enumerate(vals):
        run+=w
        if run>=.9*tot-1.e-12: return i+1
    raise ArithmeticError('no 90% cover')

out=rd('output.txt'); log=rd('progress.log'); des=rd('PREREG.md').split('\n## Deviations')[0]
WH='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
check(hashfile(Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')==WH and out.count(WH)>=3 and out.endswith('Weights and design unchanged: PASS\n'),'stock model digest before, after, live: '+WH)
locked=hashlib.sha256(des.encode()).hexdigest()
check(locked in log and out.count(locked)>=2,'design hash identical across full start and fallback start/end: '+locked)
for filename in ('scored.tsv','poems.tsv','census.tsv','read_controls.tsv','directions.tsv','by_char.tsv'):
    check(hashfile(filename) in out,filename+' hash in output')
big=rd('poems.tsv').splitlines(); small=rd('scored.tsv').splitlines(); assert len(big)==480
check(small==big[:120]+big[240:360] and len(set(s.split('\t')[-1] for s in small))==240,'registered first 120 of each original half, no duplicate texts')
check(all(len(x.split('\t')[2])==81 for x in small) and all((s.split('\t')[2])[0]=='~' for s in small),'scored texts and prompt lengths')
check(len(rd('poem.txt').removesuffix('\n'))==81,'ritual length')
for n in (23,62,25,40): assert f'D31 n{n} moments,top,S1,W90,M reproduced' in out
check('Natural reinsertion:' in out and '24 full prefix checks each:' in out and 'D21 maxima vs D02' in out,'kernel, natural insertion, frozen cutoff and D31 checks present')
main=list(rows('census.tsv')); direct=list(rows('directions.tsv')); ctl=list(rows('read_controls.tsv'))
check([int(r['neuron']) for r in main]==list(range(128)) and all(r['layer']=='0' for r in main),'exactly one row per L0 unit n0..n127')
check(len(ctl)==9*128 and len({(r['neuron'],r['draw']) for r in ctl})==len(ctl),'matched read and label-permutation coverage')
check([(int(r['neuron']),int(r['dir_id'])) for r in direct]==[(j,k) for j in range(128) for k in range(29)],'complete natural, Gaussian and borrowed directional profiles')
block=[direct[29*j:29*j+29] for j in range(128)]
for j,group in enumerate(block):
    assert all(r['source']==('own' if i==0 else 'Gaussian' if i<=20 else 'borrowed') for i,r in enumerate(group))
    assert len({r['donor'] for r in group[21:]}-{str(j)})==8
    a=main[j]; own=group[0]; assert own['write']==a['write'] and own['top']==a['top_write']
    assert sum(inside(r['write']) for r in group[1:21])==int(a['gaussian_narrow_of_20'])
    assert sum(inside(r['write']) for r in group[21:])==int(a['borrowed_narrow_of_8'])
    for r in group:
        same=(r['AB_target']==r['BA_target'] and inside(r['AB_discovery_class']) and inside(r['BA_discovery_class']))
        assert int(r['confirmed'])==same
        for split in ('AB_','BA_'):
            transfer=same and int(r[split+'test_remaining'])>=50 and inside(r[split+'rest_class']) and r[split+'rest_top']==r[split+'target']
            assert int(r[split+'transfers'])==transfer
    assert all(own[k+'_transfers']==a['transfer_'+k] for k in ('AB','BA'))
check(all(sorted(int(group[i]['donor']) for group in block)==list(range(128)) for i in range(21,29)),'donor balance, all control counts and both transfer rules independently recounted')

chars=rows('by_char.tsv'); freq=Counter(c for s in small for c in s.split('\t')[-1][:-1]); n=0
for j in range(128):
    group=[next(chars) for _ in range(384)]; n+=len(group); a=main[j]
    assert all(int(r['neuron'])==j and int(r['vocab_id'])==k and int(r['input_count'])==freq[r['char']] for k,r in enumerate(group))
    assert len(set(r['char'] for r in group))==384
    cnt=[int(r['fresh_fires']) for r in group]; k90=cap90(cnt); assert k90==int(a['fresh_K90']) and sum(cnt)==int(a['fresh_fires'])
    inp=group[cnt.index(max(cnt))]; assert inp['char']==a['top_read']
    pref=max((r for r in group if int(r['input_count'])>=5),key=lambda r:float(r['input_mean_act']))['char']
    assert pref==a['max_mean_char']; nt=int(inp['input_count']); hit=max(cnt)/nt>=.90; one=max(cnt)/sum(cnt)>=.90
    label=('silent' if float(a['act_max'])==0 else 'detector' if one and hit and nt>=5 and pref==inp['char'] else 'undersampled' if one and hit and nt<5 else 'context' if float(a['eps2'])<.5 or (one and not hit) else 'multi' if k90<=10 else 'broad')
    assert label==a['read']; assert sum(int(r['frozen_fires']) for r in group)==int(a['own_moments'])
    assert all(int(r['n_A'])+int(r['n_B'])==int(r['frozen_fires']) for r in group)
    assert max(group,key=lambda r:float(r['A_sum_delta_on_target_A_by_input']))['char']==a['cue_A']
    dx=[float(r['output_delta']) for r in group]; assert abs(sum(dx))<1.e-8
    assert all(abs(sum(float(r[f]) for r in group)-1)<1.e-7 for f in ('output_Poff','output_Pon'))
    assert all(abs((float(r['output_Pon'])-float(r['output_Poff']))-x)<1.e-8 for x,r in zip(dx,group))
    for vec,prefix,top,cls in [(dx,'','top_write','write'),([-x for x in dx],'loss_','loss_top','loss_class')]:
        M=sum(x for x in vec if x>0); S=max(vec)/M; w=cap90(vec)
        assert abs(M-float(a['M']))<1.e-8 and abs(S-float(a[prefix+'S1']))<1.e-7 and w==int(a[prefix+'W90'])
        assert group[vec.index(max(vec))]['char']==a[top]
        assert a[cls]==('inert' if M<.001 else 'single' if S>=.5 else 'few' if w<=10 else 'broad')
check(next(chars,None) is None,'independent recount from '+str(n)+' neuron × character rows: input counts and classes, A cue, probability accounting, push and loss classes')

broad=[j for j,r in enumerate(main) if r['D02_read']=='broad']; results=[]
for group,field in [('A','AB_discovery_class'),('B','BA_discovery_class'),('pooled','write')]:
    n=len(broad); actual=sum(inside(block[j][0][field]) for j in broad); control=sum(inside(r[field]) for j in broad for r in block[j][1:21])
    text=f'D02 broad {group}: own vs Gaussian '+prop(actual,n)+' vs '+prop(control,20*n)+f'; gap {100*(actual/n-control/(20*n)):+.1f} pp'
    assert text in out
    line=next(s for s in out.splitlines() if s.startswith(text))
    # Independent Poisson-binomial upper tail of the exact within-neuron label null.
    pmf=[1.]
    for j in broad:
        p=sum(inside(r[field]) for r in block[j][:21])/21
        pmf=[(1-p)*a+p*b for a,b in zip(pmf+[0.],[0.]+pmf)]
    exact=sum(pmf[actual:]); reported=float(re.search('p=([0-9.]+)',line)[1]); lower=float(re.search(r'\[([+-]?[0-9.]+),',line)[1]); assert abs(exact-reported)<.02
    p1=actual/n>=.25; p2=reported<.01 and lower>10
    assert f'P1={p1} P2={p2}' in line; results.append((p1,p2))
    print('PASS',text, f'| exact label-null p={exact:.5g}')
verdict='SUPPORTED' if all(results[0]+results[1]) else 'PARTIALLY SUPPORTED' if any(results[2]) else 'REFUTED'
check('D78 registered verdict: '+verdict in out,'registered verdict '+verdict)
for ix,t in [('AB','A→B'),('BA','B→A')]:
    for name in ('own','Gaussian','borrowed'):
        r0=[r for r in direct if r['source']==name]
        for ty in ('all','word','structure'):
            sample=[r for r in r0 if ty=='all' or ('structure' if r[ix+'_target'] in '。~，？！⏎␣' else 'word')==ty]
            conf=[r for r in sample if int(r['confirmed'])]; eligible=[r for r in conf if int(r[ix+'_test_remaining'])>=50]; survived=sum(int(r[ix+'_transfers']) for r in eligible)
            disc=sum(inside(r[ix+'_discovery_class']) for r in sample)
            assert f'{t} {name} {ty}: discovered {disc}, confirmed {len(conf)}, low support {len(conf)-len(eligible)}; transfer '+prop(survived,len(eligible))+' eligible; '+prop(survived,len(r0))+' all directions' in out
check(True,'all split × control × output group transfer counts')
if '--tables-only' not in sys.argv:
    brief=rd('brief.md'); idx=rd('index_line.txt')
    check(len(idx.splitlines())==1 and verdict in idx and verdict in brief,'single index entry and verdict')
    check(brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D78') and all('\n## '+h+'\n' in brief for h in ('Verified','What it means','Open questions')),'frontmatter, title and headings')
    for name,doc in [('brief.md',brief),('index_line.txt',idx)]:
        tokens=sorted(set(re.findall(r'(?:D|L|n|S|W|K|P|[+-])?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:/\d+)?%?',doc)))
        missing=[x for x in tokens if not re.search(r'(?<![0-9])'+re.escape(x)+r'(?![0-9])',out)]
        check(not missing,f'{name}: {len(tokens)} unique numeric tokens greppable, missing={missing}')
print('ALL PASS')
