"""Final packaging checks; run via dpy after compact.py and writing the deliverables."""
import sys
sys.dont_write_bytecode=True
from replay import here,src,check,sha
import json,re,hashlib

def validate():
    report=(here/'output.txt').read_text()
    assert 'END COMPACT REPAIR' in report
    assert (here/'corrected_compact.txt').read_text() in report
    assert (here/'corrected_compact.txt').read_text().count('MATCHED 我 clamp M L=-0.000426 [-0.000707, -0.000179]')==1
    assert (here/'brief.md').read_text().startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D171')
    assert re.findall('^## (.*)$',(here/'brief.md').read_text(),re.M)==['Verified','What it means','Open questions','Verification']
    assert len((here/'corrected_index_line.txt').read_text().splitlines())==1
    v=json.loads((here/'VERDICT.json').read_text());assert set(v)=={'verdict','notes'} and v['verdict']=='FIX' and v['notes']
    assert json.loads((here/'source-snapshot.json').read_text())==[list(x) for x in check('PACKAGE')]
    for name in ['brief.md','corrected_index_line.txt','VERDICT.json']:
        doc=(here/name).read_text();numbers=re.findall(r'[+-]?\d+(?:\.\d+)?(?:/\d+)?',doc)
        failures=[x for x in numbers if not re.search(r'(?<![.\d])'+re.escape(x)+r'(?!\d|\.\d)',report)]
        print('Package',name,'numeric occurrences',len(numbers),'missing',failures,'sha256',sha(here/name))
        assert failures==[]
    print('PACKAGE PASS; corrected compact, brief, index, verdict. Checked unchanged underlying data and original followups.json retained in D171.')
if __name__=='__main__':
    import contextlib,io
    buf=io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):validate()
    except BaseException:print(buf.getvalue());raise
    print(buf.getvalue())
    with open('output.txt','a') as f:f.write(buf.getvalue())
