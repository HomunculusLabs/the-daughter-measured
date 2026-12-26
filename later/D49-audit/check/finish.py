"""Text-only assembly and independent checks on the receipts. No model imports."""
import hashlib,re,sys,datetime
from pathlib import Path
here=Path.cwd();assert here.name=='20261225-burn-D49-audit-v'
audit=here.parent/'20261225-burn-D49-audit';wave=here.parent/'20261225-wave7-D49'
weight=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
sh=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
logs={z:(here/(z+'.txt')).read_text() for z in ('modelcheck','papertrail','labels','curves','streaks')}
for k,v in logs.items():assert v.splitlines()[-1].startswith('DONE'),k
M,P,L,C,S=logs.values();A=(audit/'output.txt').read_text();X=(wave/'output.txt').read_text();note=(audit/'brief.md').read_text()
# Each audit interval in the prose has to recur, in order, under independent recomputation.
def interval(t):return re.findall(r'([+-]?\d+\.\d+%? \[[+-]?\d+\.\d+, [+-]?\d+\.\d+\])',t)
areas={13:C+M,14:C,15:C,19:S,20:S,23:L,25:L,27:C,31:C}
problems=[];evidence=[]
for j,ln in enumerate(note.splitlines(),1):
    # Normalize the intervening unit for paired change, restore the immediately preceding value.
    for key in interval(ln.replace(' percentage points [',' [')):
        evidence.append(f'brief:{j} direct interval match {key}')
        if key not in areas[j] or key not in A:problems.append((j,key))
assert not problems,problems
for v,items in [(M,['1.054 [1.040, 1.070]','+0.043 [+0.033, +0.053]','21,600','1,728,000','1.33e-14','54.5%']),
                (P,['interrupted prefix bytes 12092','timings and new rows: 377','distinct 203 absent []','unmatched-in-area []']),
                (C,['609/7906','4353/7742','48.2% [47.1, 49.4]','56.2% [55.1, 57.3]','52.8% [51.8, 53.9]','43.6%','46.7%','385 of 2000','2.40','10.54','0.013999999999999997','110.6','3.61','1120/80000','0.1236455']),
                (S,['1,924','1,869','1,406','1,389','non-strict 518 lack two edges 90','non-strict 480 lack two edges 5','4900001, 14','4900002, 77','n=286 poems=83','1.75','2691/5171=52.0%','1.28','3.37','1.22','1.18','0.93']),
                (L,['ready 59 of 200','ready 81 of 200','81 of 120','0.00011257','85.8%','52.2%','16.7%','7 of 57','32 of 63','6 of 11','empty draws 57','154 on 12','56.5%','38.0%','17.0%','2.80%','2.74%','0.49 per 100','2.55 per 100'])]:
    assert all(item in v for item in items),[item for item in items if item not in v]
assert not [x for x in P.splitlines() if 'unmatched-in-area' in x and not x.endswith('[]')]
assert all(sh(f) in P for f in (audit/'output.txt',audit/'brief.md',audit/'index_line.txt',wave/'output.txt',weight,here/'PREREG.md'))
assert sh(weight)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
assert 'P1 minimum 4.0 repetition above -0.035 True P2 both upper bounds <1.5 True inside opening lower >=12.4% AND >=2x False' in C
assert 'lower > -0.15 False' in L and 'P3 both upper bounds <1.5' in S
assert 'PARTIALLY SUPPORTED (2 of 3 predictions hold)' in X and 'PARTIALLY SUPPORTED 2 of 3' in A
stamp=datetime.datetime.now().astimezone().isoformat()
summary=['D49-audit-v | independent verifier | '+stamp,'D49-audit/brief.md and index_line.txt are the subjects; this does not endorse the unqualified wave-7 wording.','D49 voting result: PARTIALLY SUPPORTED 2 of 3. P1 fails only on the sense floor; P2 and P3 pass. Stress x8 is not a vote. P3 ABC and two-edge sensitivity also pass.','No changed criterion: applied P1-P3 as registered including disclosed full-odds sampling change; counted both literal streak alternatives. Same bootstrap streams for exact reported bounds. New 4x synthetic weighting of P3 targets is a sensitivity check on detection only, not an observed model effect.','Native model replay subset + full cache rescore; raw text + cached odds + labels for independent reanalysis. No audited scripts imported, no new ratings, timings are archived observations.','Controls: zero bonus, pointer-off, location specificity, conditional swaps and alternative denominators; small selective effects, reader bias, mediation and equivalence remain unresolved.','The D49-audit PREREG includes dated clarifications and the chance-formula repair; arithmetic independently rederived using an explicit unequal-pair matrix. Final file times are not a preregistration seal.','Independent interval checks: '+str(len(evidence))]+evidence
for name,v in logs.items():summary+=['','== '+name+'.txt '+sh(here/(name+'.txt'))+' ==',v.rstrip()]
summary.extend(['','== local verification source hashes ==']+[p.name+' '+sh(p) for p in sorted(here.glob('*.py'))]+['Final model sha256 '+sh(weight)+' unchanged'])
(here/'output.txt').write_text('\n'.join(summary)+'\n');print('\n'.join(summary[:8]));print(summary[-1]);print('completed evidence file',sh(here/'output.txt'))
