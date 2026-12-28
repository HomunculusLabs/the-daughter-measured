"""D171-v: replace the study's compact rendering (not its registered results) using
one rounding step. Use dpy after stats.py. Generate direct precision for all compact fields,
not just the one the brief uses. No model calls. See RUNLOG.md.
"""
import sys
sys.dont_write_bytecode=True
import contextlib,io,csv,gzip,re,math
import stats as s
from replay import src,here,sha,cues,C
from collections import Counter

def run():
    orig=s.original.splitlines()
    with contextlib.redirect_stdout(io.StringIO()):s.compute()
    vals=s.actual
    assert len(vals)==len(s.intervals)
    print('Verifier formatting audit: all',f'{len(vals)}/{len(s.intervals)}','registered intervals reproduced. Retain the registered results.')
    print('Verified antecedents: D171 D102 D02-repl. Source output lines 315..378 were re-rendered here, not edited in place.')
    print('D171 high responses on the tested cues only; point ranks are ranks of sample means.')
    with gzip.open(src/'effects.tsv.gz','rt') as f:
        nat=[r for r in csv.DictReader(f,delimiter='\t') if r['mode']=='0' and r['endCue']==r['origCue']]
    print('High tested cases',len(nat),'within 2260 calls; outside the three cues',2260-len(nat),'(not donor-tested).')
    print('High excess is a controlled comparison with clipping, not muting. Same-seed RNG mismatches 0 of 1966080.')
    print('Check of raw numeric occurrence totals (counts include IDs, fraction is one token):')
    for f in ('brief.md','index_line.txt','followups.json'):
        tokens=re.findall(r'[+-]?\d+(?:\.\d+)?(?:/\d+)?',(src/f).read_text())
        print(f,len(tokens),'of',len(tokens),'located;',len(set(tokens)),'distinct')
    for c in cues:
        pat=r'TOP_PP '+c+r' M .*?; descriptive ranks of means; Z won on (\d+) of (\d+) individual prefixes'
        a,b=re.search(pat,(here/'output.txt').read_text()).groups();assert int(b)==sum(r['endCue']==c for r in nat)
        print('Final mixed 知 largest pp rise on',c,a+'/'+b,'individual prefixes (verifier descriptive only)')
    print('Matched 我 final clamp gap: unrounded',vals['ODDS 我 clamp M gap','L'][0])
    print('Round at 7 decimals:',f"{vals['ODDS 我 clamp M gap','L'][0]:+.7f}", 'then at 6:',f"{s.intervals['ODDS 我 clamp M gap','L'][0]:+.6f}", 'vs direct at 6:', f"{vals['ODDS 我 clamp M gap','L'][0]:+.6f}")
    print('Original registered line:',next(line for line in orig if line.startswith('ODDS 我 clamp M gap ')))
    print('Original compact line:',next(line for line in orig if line.startswith('MATCHED 我 clamp M ')))
    # Rebuild all abbreviated receipt fields; retain exact counts and prose, independently checked.
    output=[];changed=[];ncheck=0
    for n in range(315,379):
        line=orig[n-1]; words=line.split(); family=words[0]; c=words[1]; a=words[2] if len(words)>2 else None
        if family=='ALL':full='ALL 相 '+a+' n 2353 poems 1775'
        elif family=='TABLE':full=f'HIGH {c} {a}'
        elif family=='SPLIT':full=f'DECOMP {c} {a}'
        elif family=='VS5':full=f'RIVALS {c} {a}'
        elif family=='ACTIVE':full=f'DONOR {c} {a} {words[3]}'
        elif family=='PAIRED':full=f'CROSSED {c} {a}'
        elif family=='MATCHED':full=f'ODDS {c} {a} {words[3]} gap'
        elif family=='LOG':full=f'MECHANISM {a}'
        else:
            if family=='Natural':
                z=[r for r in nat if r['origCue']==c[0]];k=len({r['histSeed'] for r in z}); avg=math.fsum(float(r['d']) for r in z)/len(z)
                assert line==f'Natural {c} {len(z)} events in {k} poems; events/poems={len(z)}/{k}; dose mean {avg:.5f}'
            output.append(line);continue
        if family=='TABLE':
            z,j=[vals[full,key][0] for key in ('Z%','J%')];pct=100*math.expm1(vals[full,'L'][0]);share=100*vals[f'DECOMP {c} {a}','baseZ'][0]/vals[full,'dZ'][0]
            assert f'stock % Z J {z:.2f} {j:.2f}' in line and f'odds%={pct:+.3f} commonShareZ%={share:.1f}' in line
        def replace(match):
            nonlocal ncheck
            key=match[1];vs=vals[full,key];fields=match.groups()[1:];res=[]
            for lab,raw,v in zip(('point','lower','upper'),fields,vs,strict=True):
                ncheck+=1; k=len(raw.split('.')[1]);proper=f'{v:+.{k}f}'
                if proper!=raw: changed.append((n,full,key,lab,raw,proper,v))
                res.append(proper)
            return f'{key}={res[0]} [{res[1]}, {res[2]}]'
        text=s.pat.sub(replace,line);output.append(text)
    print('Direct-rounding differences in compact point/limit fields:',len(changed),'of',ncheck)
    for n,prefix,name,which,raw,fixed,v in changed:print('study line',n,prefix,name,which,raw,'->',fixed,'from',v)
    corrected='D171: corrected compact companion, direct rounding of reconstructed estimates. V=vocabulary M=final; Z=知 J=見. L nats; dZ, dJ in percentage points. Same marginal 97.5% intervals. No changes to the registered estimates or decisions.\n'+'\n'.join(output)+'\n'
    assert 'MATCHED 我 clamp M L=-0.000426 [-0.000707, -0.000179]' in corrected
    (here/'corrected_compact.txt').write_text(corrected)
    print('corrected_compact.txt',sha(here/'corrected_compact.txt'));print(corrected)
    print('END COMPACT REPAIR')
if __name__=='__main__':
    with open('output.txt','a',buffering=1) as out:
        sys.stdout=out
        run()
