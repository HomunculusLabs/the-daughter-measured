"""Non-model filing receipts. Numeric tokens must be on the right rows, not just somewhere in the D98 log."""
import sys
sys.dont_write_bytecode=True
from checks import *
# Path -> line in brief -> output row(s) establishing the number, in prose order.
refs={'brief.md':{
2:[1],4:[1],8:[569],10:[1,9,1],12:[17,45,568],
16:[20,68,25],17:[22,81,29],18:[24,94,27],20:[47,48,165,33],21:[57,144],22:[1,112,129,187,116],
24:[308,568,309],28:[310],29:[312],30:[316],31:[319],33:[326,333,335,468,470,472,361,363],35:[405,407,421],
37:[12,210,221],39:[192,231,214,215,229],40:[216,261,233],41:[266,285,287,288],43:[577,578],45:[582,583],47:[10,11]},
'index_line.txt':{1:[1,569,48,308,312,310,214,215,577]}}
num=r'[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?'

def desk():
    print('D98-v fresh verification | 2026-12-25 | D98 | D53 | D42',flush=True)
    print('PREREG.md',sha('PREREG.md'));gate('REVIEW')
    print('D98 output sha256',sha(orig/'output.txt'))
    assert sha(orig/'output.txt')=='8208a6664050a70aa6face09538172a95c1338ef1f26614cb5e1ab1e9b758b8a'
    for src in ['PREREG.md','analyze.py','natural.py','circuit.py','EXPLORATORY.md','extra.py']:
        h=sha(orig/src);assert h in log
        print('D98 hash in original output',src,h)
    main=log.split('\nD98 EXPLORATORY sign-slot experiment')[0]
    digest=hashlib.sha256(main.encode()).hexdigest();assert digest in (orig/'EXPLORATORY.md').read_text()
    print('D98 original report before post hoc supplement',digest)
    assert sha(orig/'pairs-U.jsonl') in (orig/'extra.py').read_text()
    assert min((orig/f).stat().st_mtime for f in ['natural.py','circuit.py','analyze.py','output.txt'])>(orig/'PREREG.md').stat().st_mtime
    print('Timestamps consistent with prereg first; local hashes not a third-party timing proof.')
    assert 'ALL CROSSCHECKS PASS' in (orig/'crosscheck.txt').read_text()
    assert repr((orig/'poem.txt').read_text()) in log
    assert 'VERDICT PARTIALLY SUPPORTED 1/4 A=True B=False C=False D=False limited_support=False' in log
    assert 'GATES PASS; main verdict unchanged.' in log
    print('D98 main and supplementary gates, poem, crosscheck and result lines present')
    source=log.splitlines()
    for path,key in refs.items():
        text=(orig/path).read_text();print('verify',path,sha(orig/path))
        if path=='brief.md':
            assert text.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D98')
            assert all(('\n## '+h+'\n') in text for h in ['Verified','What it means','Open questions'])
        else:assert len(text.splitlines())==1
        total=0
        for adr,txt in enumerate(text.splitlines(),1):
            nums=re.findall(num,txt)
            if not nums: continue
            rows=key[adr];total+=len(nums)
            matches=set(x for r in rows for x in re.findall(num,source[r-1].replace('EIM-1','EIM1')))  # tag spelling, not a negative quantity
            # Prose omits explicit plus signs on positive attenuation percentages only.
            if adr in (37,39,41) and path=='brief.md':
                matches.update(re.findall(r'attenuation=\+(\d+\.\d+)%',' '.join(source[r-1] for r in rows)))
            absent=set(nums)-matches
            assert not absent,(adr,absent)
            print(f'{path}:{adr}', 'output rows',','.join(map(str,rows)),'|',' '.join(nums))
        print(path,'numeric tokens (including IDs and duplicates)',total,'not on designated evidence rows',0)
    print('D98 receipt checks PASS',flush=True)

if __name__=='__main__':
    desk()
    print('---- Natural and cohort validation from check_natural.py ----')
    n=Path('natural.log').read_text();print(n,flush=True)
    print('---- Source-independent model verification from replay.py ----',flush=True)
    import replay
    replay.run()
    assert 'FULL NATURAL + COHORT AUDIT PASS' in n
    print('D98-v independent computations COMPLETE',flush=True)
