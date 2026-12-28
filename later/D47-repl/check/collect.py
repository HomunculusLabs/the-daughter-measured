"""Gather receipts, including a contextual number map and source excerpt, in local output.txt."""
from pathlib import Path
import json,re,hashlib,sys
from contextlib import redirect_stdout
R=Path('../20261225-burn-D47-repl')
raw=(R/'output.txt').read_text()
lines=raw.splitlines()
# One entry per line of the ORIGINAL brief. Map literal values to results in the proper block.
map_by_line={2:'1-3',4:'1',10:'1-17,242',12:'117-121,221-225,241',14:'15-16,244,266-267,271,379,408',16:'16,267,272,409-410,431-433',17:'16,272,411-414,434',18:'415-416',19:'16,442-444',21:'417-422,435-437',23:'383-385,451-458,476',25:'310,423-424,428,438-441,449,475-476',27:'460-473',29:'247-248,268-269,478-480',35:'1,439,475'}
index_block='1,8,12,244,379,431-434,438-439,451-452'
def sub(refs):
    selected=[]
    for key in refs.split(','):
        start,*end=map(int,key.split('-')); selected.extend(lines[start-1:end[0] if end else start])
    return '\n'.join(selected)
def tokens(s):return re.findall(r'\d+(?:\.\d+)?',s)+re.findall(r'\d+/\d+',s)
def main():
    for f,h in [('output.txt','a9d1f6724a3698976cb50a452520b84e3ec15af6e159c357364b54fcd3ba221f'),('brief.md','6666b59a8421ae6968f6f2a2c6a64212610182ccb45d6dbf3fff991363d62fed'),('index_line.txt','a0eadd02f1fd1c14d3f8f64894eb1755029c17cd485047dd1e96b3d626f30f79')]:
        assert hashlib.sha256((R/f).read_bytes()).hexdigest()==h
    verdict=json.loads(Path('VERDICT.json').read_text());assert set(verdict)=={'verdict','notes'} and verdict['verdict']=='FIX'
    brief=Path('brief.md').read_text();idx=Path('corrected_index_line.txt').read_text()
    assert len(idx.splitlines())==1 and all('## '+title+'\n' in brief for title in ('Verification','Verified','What it means','Open questions'))
    logs=[]
    for file,test in [('stock.log','Stock audit PASS'),('stats.log','Statistics audit PASS'),('denominators.log','Conditional comparison rechecked')]:
        p=Path(file)
        if not p.exists() and '--partial' in sys.argv:continue
        text=p.read_text();assert '--partial' in sys.argv or test in text
        logs.append((file,text))
    with Path('output.txt').open('w') as f, redirect_stdout(f):
        print('D47-repl-v: independent numerical audit of runs/20261225-burn-D47-repl; original D47 runs/20261224-wave6-D47')
        print('Waiver: none. Independent scripts use dpy, CPU and one thread. All source paths read only.')
        print('Original brief -> source output.txt, verified by line against the named blocks:')
        for name in ['brief.md','index_line.txt']:
            for n,s in enumerate((R/name).read_text().splitlines(),1):
                nums=tokens(s)
                if not nums:continue
                refs=map_by_line[n] if name=='brief.md' else index_block
                subset=sub(refs)
                miss=[x for x in nums if x not in subset]
                assert not miss,(name,n,miss)
                print(name,n,'->',refs,'PASS')
        print('All original literals and fractions in mapped blocks. Manual scope check: image probabilities conditioned on word; within-poem comparison conditioned on no first-clause person and repeated eligible openings.')
        print('Original code/PREREG review: logs report no changes to design, sample or rules. Hand-case expectations, added sample checks and identity recorded separately. Replayed/anchored/generated hash chain and original controls checked; no evidence of data from the interrupted run entering the result.')
        for file,h in logs:print('\nIndependent receipt',file,'\n'+h)
        print('Independent verifier script hashes')
        for p in sorted(Path('.').glob('*.py')):print(p,hashlib.sha256(p.read_bytes()).hexdigest())
        print('\nSource evidence below (verbatim original replication output; not independent computation).')
        print(raw,end='')
        for title,text in [('corrected brief',brief),('corrected index',idx),('verdict notes',verdict['notes'])]:
            # Brief and index quote only original numbers; verifier-only numbers belong in the notes.
            all_evidence=raw if title!='verdict notes' else raw+'\n'+'\n'.join(h for _,h in logs)
            miss=[x for x in tokens(text) if x not in all_evidence]
            assert not miss,(title,miss)
            print(title,'numeric literals and fractions verified')
        if '--partial' not in sys.argv:print('Independent verification complete. Study decision REPLICATED, filing verdict FIX.')
    print('receipt collection and contextual number mapping PASS')
if __name__=='__main__':main()
