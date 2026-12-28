"""Claim-to-line concordance, integrity checks, and assembly of verifier output. Run via dpy after the model passes."""
import sys
sys.dont_write_bytecode=True
import re, hashlib, difflib, datetime, json
from pathlib import Path
from contextlib import redirect_stdout
p=Path.cwd();assert p.name=='20261225-burn-D37-repl-v'
r=p.parent/'20261225-burn-D37-repl'
o=p.parent/'20261224-wave4-D37'
u=p.parent/'20261225-burn-D37-repl.cut1'
raw=(r/'output.txt').read_text(); lines=['']+raw.splitlines()
num=re.compile(r'[-+]?\d+(?:\.\d+)?(?:e[+-]?\d+)?')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def static():
    print('D37-repl-v | 2026-12-25 | same-engine fresh-instance verification')
    for name,hash0 in [('brief.md','97a738fc1d6b4cbc5ac6649e7e89d30bc697c71396a038b04a0c89aca993a34f'),('output.txt','88bff10ed93b6ffebe26ec64222fd1a337903bfc18e3284d8fd9a13730cf4a3e'),('index_line.txt','439141bddaa0b53587b968ead359ec7a3ec780e6a573ee2e94a9a3c675a1fc23')]:
        assert sha(r/name)==hash0;print('Audited',name,hash0)
    model=Path('~/Projects/daughter-eim1');weight=model/'weights'/'daughter-eim1'/'model.safetensors'
    core=['analyze.py','anchor_raw.py','setup_d37.py','measures.py','engine.py','contrasts.py']
    for path in [weight,model/'daughter.py',r/'PREREG.md']+[r/n for n in core]+sorted(r.glob('*.pt'))+sorted(r.glob('fresh-*.gz'))+[o/f'corpus-{a}.txt.gz' for a in ['intact','table','m0','m1','ptr']]:
        dig=sha(path);assert dig in raw,path
        print('Matches source output SHA256',path.name,dig)
    for n in ['anchor.log','fresh.log','poem.txt']:assert (r/n).read_text() in raw
    assert sha(weight) in lines[1] and sha(weight) in lines[177]
    assert sha(r/'PREREG.md') in lines[2] and sha(r/'PREREG.md') in lines[178]
    stages=['PREREG.md','setup_d37.py','anchor_raw.py','anchor.log','anchor-stats.pt','fresh.log','fresh-stats.pt','output.txt','index_line.txt','brief.md','verify.txt']
    tick=[(r/n).stat().st_mtime_ns for n in stages];assert tick==sorted(tick)
    assert max((r/n).stat().st_mtime_ns for n in core)<(r/'anchor.log').stat().st_mtime_ns
    for n,x in zip(stages,tick):print('mtime',n,datetime.datetime.fromtimestamp(x/1e9).astimezone().isoformat())
    print('Chronology consistent with registration before code and before recorded results. Not an external timestamp.')
    # Compare the actual executable texts with both possible sources for verbatim reuse.
    def stripped(q):return [s.strip() for s in q.read_text().splitlines() if s.strip() and not s.lstrip().startswith('#')]
    for other in (o,u):
        longest=max((difflib.SequenceMatcher(None,stripped(r/n),stripped(f),autojunk=False).find_longest_match().size,n,f.name) for n in core for f in other.glob('*.py'))
        print('Max consecutive exact code lines (nonblank, noncomment, outer spaces stripped) vs',other.name,longest)
    prior=(u/'PREREG.md').read_text();assert '93751001..93755000' in prior
    print('Distinct declared fresh seed ranges: cut1 93751001..93755000; replication 174392001..174396000. The model scripts use archived D37 texts and this run’s own draws; source similarity is not proof of mental independence.')
    for file in core:assert '.cut1' not in (r/file).read_text()
    assert 'Phase 1 headline groups 16/16 PASS' in lines[75] and 'REPLICATED' in lines[174]
    brief=(r/'brief.md').read_text();index=(r/'index_line.txt').read_text()
    assert len(index.splitlines())==1 and 'REPLICATED' in index and 'REPLICATED' in brief
    for mark in ('tags: [daughter-eim1, brief, runner-astra]','## Verified','## What it means','## Open questions'):assert mark in brief
    print('Numeric concordance. Source lines refer to D37-repl/output.txt, not this audit log.')
    # These line neighborhoods refer to the statements being made, rather than using
    # arbitrary substring hits elsewhere in the output. D-numbers/path digits included.
    ref={2:[7],4:[3],6:[117,139],12:[3,7,10,11,12,13,14,15,27,59,75,89],14:[37,53,54],15:[3,38,42,60,65,71,74],
         19:[7,9,89,113,114,115],21:[116],25:[116,132],26:[116,133],27:[116,134],28:[116,135],29:[116,136],
         31:[128,137,138],33:[117,118,119,120,132,140],35:[117,149,150,153],36:[123,125],37:[3,142,143,144],
         41:[157],45:[159],46:[161],48:[161,162,163,170],50:[167,168,169],52:[98,99,100,101,102,103,104,105,106,107,108,141]}
    for name,doc,keys in [('brief',brief,ref),('index',index,{1:[3,75,116,117,133,139,161,168]})]:
        total=0
        for ln,s in enumerate(doc.splitlines(),1):
            tokens=num.findall(s)
            if not tokens: continue
            sources=keys[ln]; evidence='\n'.join(lines[i] for i in sources)
            st=set(num.findall(evidence)); missing=[v for v in tokens if v not in st]
            assert not missing,(name,ln,missing,evidence)
            for value in re.findall(r'[-+]?\d+(?:\.\d+)?%|\d+/\d+',s):assert value in evidence,(name,ln,value)
            print(f'{name}:{ln} <- {",".join(map(str,sources))} |', ' '.join(tokens));total+=len(tokens)
        print(f'{name}: {total}/{total} numeric tokens supported by the cited rows incl. identifiers.')
    # Check the maximum reported gate errors with exact roles in the correct phase.
    worst=max(float(lines[i].split('max |ΔP| ')[1].split()[0]) for i in range(103,109))
    assert all('8 pages' in lines[i] for i in range(103,109))
    assert all('stock generate identical 3/3' in lines[i] for i in range(98,103))
    assert worst==1.05e-15 and float(lines[141].split()[-1])==3.61e-16
    print('Original comparison diagnostics: 3/3 seeds in every fresh arm, 8 fresh pages per read condition, worst 1.05e-15, bare 3.61e-16. These are transcript maxima of the worker’s specific implementation, not claimed as errors of this implementation.')
    print('Registration references (D37-repl PREREG.md): L7 definitions; L11-15 old targets, L19 fresh gates, L23 A, L25 B, L27 C, L29 diagnostics. Original D37 PREREG.md:L54-71, L86-93 and exploratory L136-138; original output.txt:L16-55, L67-79, L141-172, L259-269.')
    print('Provenance for learned projections vs fixed descriptors: D15 output.txt:L236-270, L273-282, L293-297 (inference from frozen count and ties).')
    print('PASS static and line-specific audit')

if __name__=='__main__':
    if '--static' in sys.argv: static()
    else:
        with (p/'output.txt').open('w') as f,redirect_stdout(f):
            static()
            for file in ['stock.log','audit.log','multinomial.log']:
                log=(p/file).read_text()
                assert 'PASS elapsed' in log.splitlines()[-1],file
                print('\nVERIFIER RECEIPT',file);print(log)
            totals=re.findall(r'^(anchor|fresh) (\d+) draws across (\d+) arms, (\d+) mismatches', (p/'multinomial.log').read_text(), re.M)
            assert [k for k,_,_,_ in totals]==['anchor','fresh']
            assert all((a,b,c)==('1600000','5','0') for _,a,b,c in totals)
            n=sum(int(a) for _,a,_,_ in totals)
            print(f'Combined: {n} ({n:,}) stock torch.multinomial decisions checked, 0 mismatches across both panels.')
            print('Verifier model and source checks complete. No sibling scripts executed. No preregistration thresholds changed.')
            print('2026-12-25 verifier-only implementation repairs (METHOD.md): line reference to D37, exact product order vs transposed GEMM (1e-14 bound), and signed-zero formatting for intact minus itself. Probability tolerance 1e-9 unchanged.')
        verdict=json.loads((p/'VERDICT.json').read_text());assert sorted(verdict)==['notes','verdict']
        assert verdict['verdict'] in ['PASS','FIX','FAIL'] and isinstance(verdict['notes'],str) and verdict['notes']
        report=(p/'output.txt').read_text()
        for value in num.findall(verdict['notes']):assert value in report,value
        print(verdict['verdict'],'| VERDICT.json schema and notes numeric check passed | output.txt |',sha(p/'output.txt'))
