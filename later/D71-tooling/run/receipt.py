"""Assemble D71 receipts, no model calls. CLI negatives stop before reader construction."""
import sys
sys.dont_write_bytecode=True
from core import *
from pathlib import Path
import datetime as dt
freeze=check_manifest(); out=[]
def log(*parts): out.append(' '.join(map(str,parts)))
for src in ['calibration.log','planning.log','diagnostic.log','rehearsal.log','seal.log','verify.log']:
    log('-----',src,'-----'); log(Path(src).read_text().rstrip())
log('----- post-seal checks -----')
for case,args,rc,fragment in [
    ('writer-lint-not-prose',['admit.py','lint','cards/batch-01.jsonl','cards/batch-01.jsonl'],1,'rejected 60'),
    ('no-ratings',['gates.py','validate','NO-T','NO-T-DIR','NO-S','NO-S-DIR'],2,'independent ratings file required'),
    ('no-twin-pool',['gates.py','sheet','NO-T','NO-T-DIR','NO-S','NO-S-DIR'],2,'NO-T'),
    ('no-stamp-attestation',['admit.py','stamp','cards/batch-01.jsonl','NO-DRAFT','astra','unavailable','unavailable'],2,'--attest-independent-stock-free')]:
    p=subprocess.run([sys.executable,'-B',*args],capture_output=True,text=True)
    buf=(p.stdout+p.stderr).strip(); require(p.returncode==rc and fragment in buf,case+' '+buf)
    log('negative CLI PASS',case,'exit',p.returncode,buf.splitlines()[-1])
if '--replay' in sys.argv:
    original=Path('rehearsal.log').read_text().splitlines(); more=Path('replay.log').read_text().splitlines()
    diagnostic='reference-only mutation screen '+norm(obj('archive_check.json')['cases'])
    require(more==original[:-2]+[diagnostic]+original[-2:],'replay differs')
    log('dpy rehearsal.py --full re-executed, identical case results plus fresh archive scan diagnostic',sha('replay.log'))
    log(diagnostic)
require(freeze==check_manifest(),'changed while verifying')
log('D69 FROZEN supplied on-disk full SHA-256',PSHA)
log('D71-tooling freeze SHA-256',freeze,'original weights SHA-256',sha(W))
log('PREREG seal identity, D36/D66 target and twin, D58 anchor, D68 bank and D24 rubric; S1 S2 S3 T')
log('batches per initial arm',len([x for x in tsv('batches.tsv') if x['arm']=='S' and x['phase']=='initial']))
log('D2@230 band',config()['D2_at_230'],'distinct-pair measurement all mixed references',obj('leave_one_out.json')[0]['bundle_D2'],'vs limit',format(config()['D2_at_230'][1],'.2f'))
log('D69 compressed-scale summary: 0.75 ±0.05; D58 S5 verse scope only:')
log(next(x for x in D58.read_text().splitlines() if '7 of 36 =' in x))
log('Emitted',dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'))
Path('output.txt').write_text('\n'.join(out)+'\n')
print('\n'.join(out[-14:]))
