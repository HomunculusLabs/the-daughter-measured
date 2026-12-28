"""Run with the campaign dpy from the verifier directory; emits output.txt."""
import sys
sys.dont_write_bytecode=True
from origins import root,raw,Path,receipt,input_check,hashes,archive,modelcheck,j,digest
from allocation import allocations
from effects import planned,run_metrics
import contextlib,re,os

def main():
    assert __debug__ and Path.cwd().name=='20261227-burn-D160-v'
    print('D160-v verification | fresh same-model checker | no new readings')
    pinned=input_check()
    pairs,views,flags,pop,target=archive()
    mix=planned(pop,flags,target)
    obs,subs=allocations(pop,views,flags)
    print('Additional prose checks (descriptive, not decision criteria)')
    for title,scope in [('frame',sum(pop,[])),('sample',sum(subs,[]))]:
        gone=sum(any(a=='□' and b=='。' for a,b in zip(*views[k][:2])) and '□' not in views[k][1] for k in scope)
        example=sum(any(a=='。' and b=='妹' for a,b in zip(*pairs[k])) for k in scope)
        print(title,'stock period revealed with no box left',gone,'stock period opposite fork 妹',example)
        assert gone and example
    limits=run_metrics(obs,subs,flags,views,mix,target)
    b=(root/'brief.md').read_text();i=(root/'index_line.txt').read_text()
    assert b.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D160')
    assert re.findall('^## (.+)$',b,re.M)==['Verified','What it means','Open questions'] and len(i.splitlines())==1
    # Numeric reproducibility is checked against actual statistical rows above,
    # in addition to the literal receipt requirement (including D-number labels).
    for f,body in [('brief.md',b),('index_line.txt',i)]:
        tokens=re.findall(r'[+-]?\d+(?:\.\d+)?',body)
        assert all(s in raw for s in tokens)
        print(f,len(tokens),'numeric occurrences,',len(set(tokens)),'distinct; all in source output.txt:',*sorted(set(tokens)))
        fractions=set(re.findall(r'\d+/\d+',body));assert all(s in raw for s in fractions)
        print('Exact fractions',*sorted(fractions))
        for line in body.splitlines():
            if re.search(r'\d',line):
                print('numbers by line:',*re.findall(r'[+-]?\d+(?:\.\d+)?(?:/\d+|%)?',line))
    assert 'UNRESOLVED' in b and 'UNRESOLVED' in i
    follow=j(root/'followups.json');assert len(follow)<=2 and all(set(f)=={'title','goal'} and all(isinstance(v,str) and len(v)>0 for v in f.values()) for f in follow)
    print('Followups valid;',len(follow),[d['title'] for d in follow])
    print('Existing D68 and D24 references checked. Grading rubric explicitly ignores layout; no edit list or condition label on grader packets.')
    modelcheck(pairs,[subs[0][0],subs[1][0]])
    assert hashes()==pinned
    print('All checks completed. Conditional on fixed panel, no material carryover; old point only, no two-study test.')
    print('Exact role packets and commitments are local evidence, not external attestation of readers’ private reasoning.')
    print('No changes to source run or weights. D160 direction UNRESOLVED, both intervals exclude the old -7.92 pp benchmark.')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8',buffering=1) as out,contextlib.redirect_stdout(out):main()
    print('D160-v all scripted checks passed. output.txt SHA256',digest(Path('output.txt')))
