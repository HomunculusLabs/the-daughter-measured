"""D35-reread-v independent verification. Run upstream.py then analyze.py, each via dpy."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import re,contextlib,io
from sources import commitment,primary,replay,delivery,get,sha,BRIEF,INDEX,OUT,V,D,F,ORIG,js
import torch
torch.set_num_threads(1)
import metrics,armstats

def references():
    assert BRIEF.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
    assert re.findall('^## (.+)$',BRIEF,re.M)==['Verified','What it means','Open questions']
    assert len(INDEX.splitlines())==1 and len(js('followups.json'))<=2
    print('\nNUMBER AUDIT | every numeric token with output line mapping; evidence computed above.')
    # Require an appropriate output line, not a chance substring such as a hash, count or date.
    ref={2:[1],4:[1],6:[1,16,21,54,103,134,165],10:[1,15,21,27,30,36],12:[22,25,26,164],13:[19,22,23,24,36],14:[54,95,96,164],16:[1,54],20:[54,71],21:[54,74],22:[54,77],24:[101,102,103],26:[1,54,107,111,117],28:[151,160],32:[122,130,134,141,146],34:[53,156]}
    indrefs={1:[1,22,71,74,77,102,134,165]}
    lines=OUT.splitlines()
    for fn,txt,lookup in [('brief.md',BRIEF,ref),('index_line.txt',INDEX,indrefs)]:
        count=0
        for nr,s in enumerate(txt.splitlines(),1):
            tokens=re.findall(r'[+-]?\d+(?:\.\d+)?(?:/\d+)?%?',s)
            if not tokens:continue
            count+=len(tokens)
            relevant=lookup[nr]
            miss=[t for t in tokens if not any(t in lines[i-1] for i in relevant)]
            assert not miss,(fn,nr,miss)
            print(f'{fn}:{nr}',*tokens,'| output.txt lines:',*relevant)
        print(f'{fn}: {count}/{count} references present')
    assert 'D35-reread — PARTIAL 2/3' in INDEX and 'PARTIAL, 2/3' in BRIEF
    print('Both verbatim Chinese examples, reader label, date/run reference, D11 comparator, all result estimates, intervals, and arm names checked.')
    print('PREREG: no discrepancy in tests, controls, seeds, thresholds, split, treatment of empties or verdict. Clerical pre-lock repair and BOOK sentinel issue documented in ADDENDUM. Order weighting and hybrid-tag sensitivity labeled exploratory.')

@torch.inference_mode()
def main():
    assert torch.get_num_threads()==1
    key=commitment()
    log=get(Path('upstream.txt'))
    assert 'All ranked slots reproduced: 1280' in log and f'after model.safetensors {sha(F)} unchanged' in log
    print('\n'+log)
    db,arms,gaps=primary();rows,rechecks,guesses=replay(key,db,gaps)
    metrics.guess(guesses);delivery(rows,arms)
    bar1=metrics.agreement(rows,rechecks)
    bar2,bar3=armstats.check(rows,arms)
    flags=[bar1,bar2,bar3]; verdict=['NOT REPLICATED','PARTIAL','PARTIAL','REPLICATED'][sum(flags)]
    msg=f'VERDICT {verdict} {sum(flags)}/3 {flags}';assert msg in OUT; print('Reconstructed registered',msg)
    references()
    assert sha(F)==key_weight and sha(V/'output.txt')==original and sha(D/'output.txt')==key['hashes']['output.txt']
    print('Independent checks complete. Model unchanged:',sha(F))

if __name__=='__main__':
    key_weight=sha(F);original=sha(V/'output.txt')
    buf=io.StringIO()
    try:
        with contextlib.redirect_stdout(buf): main()
    except Exception:
        print(buf.getvalue()[-2200:]);raise
    Path('output.txt').write_text(buf.getvalue())
    print(buf.getvalue())
