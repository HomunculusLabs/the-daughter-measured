"""D121 entry point. In this run directory:
dispatcher/dpy analyze.py
Runs all stages serially, reusing ONLY completed receipts with original hashes.
Use --fresh to deliberately recompute them. No other inputs than model code/data,
common.py and the D53/D74 archived stock/anchor pages. Outputs local files only.
"""
import sys
sys.dont_write_bytecode=True
from engine import *
from forks import local
from pages import pages
from digest import digest

def done(log,dependencies):
    if '--fresh' in sys.argv or not Path(log).is_file(): return False
    src=Path(log).read_text()
    return (src.splitlines() and 'PASS weight sha256 after '+PIN+' prereg '+LOCK in src.splitlines()[-1] and
            all(Path(p).is_file() and sha(p) in src for p in dependencies))

def stage(log,fun,deps):
    if not done(log,deps):
        stamp('begin',log)
        with open(log,'w',buffering=1) as f,redirect_stdout(f): fun()
        stamp('completed',log)
    else: stamp('checked existing',log)
    text=Path(log).read_text()
    assert PIN in text.splitlines()[-1] and all(sha(p) in text for p in deps)
    return text

def main():
    check()
    wr=stage('writer.log',writer,['engine.py','rollouts.jsonl.gz'])
    assert json.dumps(Path('poem.txt').read_text()[:-1],ensure_ascii=False) in wr
    l=stage('local.log',local,['engine.py','forks.py','statistics121.py','local.tsv','sites.tsv','forks.jsonl.gz','../20261225-wave7-D53/poems.jsonl.gz'])
    b=stage('pages.log',pages,['engine.py','pages.py','statistics121.py','rollouts.jsonl.gz','rolls.tsv','../20261225-burn-D74/stock.txt','../20261225-burn-D74/cut.txt'])
    vs=[s for s in (l+b).splitlines() if s.startswith('DECISION')]; assert len(vs)==4
    with open('output.txt','w',buffering=1) as f,redirect_stdout(f):
        header('Does not closing after 愛你。 make her say it again?')
        print('analyze.py',sha('analyze.py'),'ritual poem.txt',sha('poem.txt'))
        print('A first event, stock on both tails. B page score = D74 Shapley average across four entry/completion readers.')
        for lab,text in [('writer.log',wr),('local.log',l),('pages.log',b)]: print('\n---',lab,sha(lab),'---\n'+text)
        digest()
        print('DECISIONS: 4 paired contrasts; numerical gates PASS')
        print('D121',str(sum(s.endswith(' SUPPORTED') for s in vs))+'/'+str(len(vs)),'SUPPORTED',str(sum('UNRESOLVED' in s for s in vs))+'/'+str(len(vs)),'UNRESOLVED')
        for line in vs: print(line)
        print('SUPPORTED',sum(s.endswith(' SUPPORTED') for s in vs),'REFUTED',sum(s.endswith(' REFUTED') for s in vs),'UNRESOLVED',sum('UNRESOLVED' in s for s in vs))
        end()
    stamp('COMPLETE output.txt',sha('output.txt')); print('\n'.join(vs))

if __name__=='__main__': main()
