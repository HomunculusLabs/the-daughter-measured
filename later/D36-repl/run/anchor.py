"""Phase 1 only: execute the archived experiment unmodified, redirect file location.
Run: dispatcher/dpy anchor.py
The caller then runs analyze.py (same wrapper); no imports between the two.
"""
import sys
sys.dont_write_bytecode = True
import csv
import hashlib
import json
import os
from pathlib import Path
import re
from contextlib import redirect_stdout
import time
import traceback

ROOT = Path.cwd().resolve()
OLD = ROOT.parent / '20261224-wave4-D36'
WD = Path.home()/'Projects/daughter-eim1/weights/daughter-eim1'
W = WD/'model.safetensors'
EXPECTED_W = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
EXPECTED_P = 'cd001e6346f6e308ee2b23f57ee39e7f9b5dd1c0227d7fb27fc47b4f6b04180d'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def protect(event, args):
    if event == 'open':
        path, mode, flags = args
        if isinstance(path, (str, bytes, os.PathLike)) and flags & (os.O_RDWR|os.O_WRONLY|os.O_CREAT|os.O_APPEND|os.O_TRUNC):
            assert Path(os.fsdecode(path)).resolve().is_relative_to(ROOT), ('outside', path)
    if event in ('subprocess.Popen', 'os.system', 'socket.connect'):
        raise RuntimeError(event)

def run():
    assert ROOT == Path(__file__).resolve().parent
    assert ROOT != OLD and (ROOT/'PREREG.md').is_file()
    sys.addaudithook(protect)
    start = time.monotonic()
    def say(*a):
        line = ' '.join(map(str,a))
        print(line, flush=True)
        with open('anchor.txt','a', encoding='utf8') as log: print(line, file=log)
    Path('anchor.txt').write_text('', encoding='utf8')
    if Path('anchor.ok').exists(): Path('anchor.ok').unlink()
    say('D36-repl 20261225-burn-D36-repl / phase 1: Opus runs/'+OLD.name+' / Astra exact replay of main, not extra.py')
    say('time start', time.strftime('%FT%T%z'), 'PREREG.md sha256 before',sha('PREREG.md'))
    say('model.safetensors before',sha(W),'config.json',sha(WD/'config.json'))
    assert sha(W)==EXPECTED_W and sha('PREREG.md')==EXPECTED_P
    script=OLD/'analyze.py'
    assert sha(script)=='dacdf143866dc50fd5161931359a42da96a5a45ea86f654b94e664d6b99f4500'
    assert sha(OLD/'output.txt')=='732972979defbbde3d358bc851be940bc465254b1ab3dc32ea9588dad124172a'
    say('original main sha256',sha(script),'reference full stdout sha256',sha(OLD/'output.txt'))
    # Give the script a local __file__. Thus RUN is this run, LANE is unchanged.
    with open('replay.txt','w',encoding='utf8', buffering=1) as capture, redirect_stdout(capture):
        exec(compile(script.read_bytes(),str(script),'exec'),{'__file__':str(ROOT/'replay-main.py'),'__name__':'__main__'})
    say('time end replay',time.strftime('%FT%T%z'),'elapsed s',round(time.monotonic()-start,2))
    old=(OLD/'output.txt').read_bytes()
    raw=Path('replay.txt').read_bytes()
    end=rb'weights sha256 unchanged at the end; runtime [0-9]+ s\n'
    def normalized(blob):
        match = re.search(end,blob)
        assert match
        return blob[:match.start()]+b'weights sha256 unchanged at the end; runtime # s\n'
    b1,b2=normalized(old),normalized(raw)
    assert raw.endswith(re.search(end,raw).group())
    say('main exact excluding elapsed seconds:',b1==b2,'lines',len(b2.splitlines()),'normalized sha256',hashlib.sha256(b2).hexdigest())
    if b1!=b2:
        import difflib
        Path('difference.txt').write_text(''.join(difflib.unified_diff(b1.decode().splitlines(True),b2.decode().splitlines(True))))
    checks=[b1==b2]
    for f in ['displacement.tsv','fake-pairs.json']:
        ok=Path(f).read_bytes()==(OLD/f).read_bytes()
        say('byte-identical',f,ok,sha(f))
        checks.append(ok)
    with open('displacement.tsv',encoding='utf8') as f:
        table={r['character']:r for r in csv.DictReader(f,delimiter='\t')}
    judged=[c for c,r in table.items() if r['call']!='not judged']
    low=''.join(c for c in judged if table[c]['call']=='too rare')
    high=''.join(c for c in judged if table[c]['call']=='too common')
    doubtful=sum(table[c]['call'].startswith('perhaps') for c in judged)
    d19=sum(r['in_D19_list']=='yes' for r in table.values())
    say(f'D19={d19}, Han={len(table)}, judged={len(judged)}, low={len(low)} ({low}), high={len(high)} ({high}), doubtful={doubtful}, in line={len(judged)-len(low)-len(high)-doubtful}')
    checks.append((d19,len(judged),len(low),high)==(49,368,29,'個酒杯滴'))
    for c,pair in zip('妹姊白髮貓幸酒',['8/49','19/58','68/163','17/47','0/18','0/9','30/20']):
        item=table[c]
        value=item['training_count']+'/'+item['place_suggests']
        say('replayed read/place',c,value,'place',item['place'])
        checks.append(value==pair)
    text=raw.decode()
    for x in ('57,330, `~` 1,689','floor: 2,673','row 7 p 0.00005','987 [861, 1,353]', '8.5% [6.2, 11.3]','3,478 [383, 5,980]','in the 186 fake pairs where it does:', 'most in one pair 1; her list has 4'):
        checks.append(x in text)
    say('Selected lines from replay.txt: exploratory refit and simulations, NOT the failed initial model')
    lines=text.splitlines()
    for k in (6,7,15,17,254,255,256,287,293,294,295,298,299,306,307,315,320,321,322,323,326,327,328,334,335,342,348,349,350,370,375,377,400,408,409,415):
        say('L'+str(k),lines[k-1])
    worlds=json.loads(Path('fake-pairs.json').read_text())
    assert len(worlds)==400
    sup=[r['high'] for r in worlds if r['sup']]
    both=[r['high'] for r in worlds if not r['sup']]
    checks.extend([len(sup)==186,max(sup)==1])
    for name,trial in [('nested',sup),('both',both)]:
        say('original high-count test >=4, all simulated',name,f'{sum(v>=4 for v in trial)}/{len(trial)}','maximum',max(trial))
    say('weights sha256 after replay',sha(W),'PREREG.md after replay',sha('PREREG.md'))
    checks.extend([sha(W)==EXPECTED_W,sha('PREREG.md')==EXPECTED_P])
    say('PHASE 1 ANCHOR', 'PASS' if all(checks) else 'FAILED',sum(checks),'of',len(checks))
    if not all(checks): raise AssertionError(checks)
    Path('anchor.ok').write_text(json.dumps({f:sha(f) for f in ['anchor.txt','replay.txt','displacement.tsv','fake-pairs.json','PREREG.md','anchor.py']},indent=2)+'\n')

if __name__=='__main__':
    try: run()
    except BaseException:
        with open('anchor.txt','a') as log:
            traceback.print_exc(file=log)
            print('ANCHOR INCOMPLETE OR FAILED; inspect log',file=log)
        raise
    finally:
        Path('output.txt').write_bytes(Path('anchor.txt').read_bytes())
