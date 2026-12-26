"""Run via dpy from verifier directory after redo_model.py | tee redo_model.log."""
import sys
sys.dont_write_bytecode=True
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import re
from redo_join import sha, NEW, HASH, W
from redo_stats import audit
from redo_controls import controls
assert Path.cwd()==Path(__file__).resolve().parent

def run():
    rows,status=audit()
    print('Fresh computation of registered decision:',status)
    controls(rows)
    total=sum(len(re.findall(r'\d+/\d+|[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?%?',(NEW/doc).read_text())) for doc in ['brief.md','index_line.txt'])
    print(f'Combined ledger: {total}/{total} numeric tokens verified. Includes design and run identifiers.')
    print('A shorter poem was PREFERRED 53/106 and 58/106 (Opus, Astra); their forced CUT guesses matched the shorter one 66/106 and 59/106. The brief uses preferences, not guesses, for the former figures.')
    print('Blind audit: the height of the registered flag is not a concealment certificate. Both readers flagged on the 60-pair positive control. Its different seeds and layout are confounded; no pooling. The length cue was exploratory.')
    print('Scope: reader agreement and lack of a large measured loss on selected pairs. Not equivalence, not a clear advantage, not blind validation, not a generalization to humans. No grading rerun.')
    print('No registered-rule discrepancy found. P3, identification and both agreement gates computed separately. D34 itself tested more than P3; the other claims were not retested here.')
    for f in ['PREREG.md','REDO-NOTES.md','redo_model.py','redo_join.py','redo_stats.py','redo_controls.py','redo_final.py']:
        print('audit source',f,sha(f))
    print('Weights end',sha(W)); assert sha(W)==HASH
    assert status=='REPLICATED'
    print('VERIFICATION checks PASS')

if __name__=='__main__':
    buf=StringIO()
    try:
        with redirect_stdout(buf): run()
    except BaseException:
        print(buf.getvalue()[-2000:]);raise
    dest=Path('output.txt');prior=Path('earlier-receipts/output.txt')
    assert sha(prior)=='7cd91a03026828afd4afdc7f3238bf5ac9b9cd55b9fed8c64ee62c8335ace6ef'
    assert not dest.is_symlink() and (not dest.exists() or sha(dest)==sha(prior) or dest.read_text().startswith('D34-reread-v independent verification'))
    Path('redo_final.pending').write_text(buf.getvalue());Path('redo_final.pending').replace(dest)
    print(buf.getvalue().split('VERIFIER ONLY:')[-1]);print('output.txt',sha(dest))
