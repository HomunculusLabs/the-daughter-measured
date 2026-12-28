"""D103 stock corpus. Run here via dispatcher/dpy sample.py
or directly use dpy analyze.py (also samples if absent). No cache outside this run.
"""
import sys
sys.dont_write_bytecode = True
import os, hashlib, json, time, traceback, contextlib
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent
assert Path.cwd().resolve() == HERE
sys.path.insert(0, str(HERE.parents[1] / 'tools'))
import torch as t
from common import WDIR, load
import daughter

FIRST, B, P, T = 1032719001, 48, 10, 81
BASE_W = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
REG = '655be588fbccd81d3bfadc444bbd2085f12b879552e5740fa48d93ae82aef149'
WEIGHTS = Path(WDIR) / 'model.safetensors'
CONFIG = Path(WDIR) / 'config.json'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def check(label):
    w, r = sha(WEIGHTS), sha('PREREG.md')
    print(label, 'weights sha256', w)
    print(label, 'PREREG.md sha256', r)
    assert w == BASE_W and r == REG

def model():
    t.set_num_interop_threads(1)
    m = load(threads=1)
    print('torch',t.__version__,'device',m.embed.device,'dtype',m.embed.dtype,'threads',t.get_num_threads(),'interop',t.get_num_interop_threads(),'nice',os.nice(0))
    assert t.get_num_threads()==t.get_num_interop_threads()==1
    assert m.embed.dtype==t.float64 and m.embed.device.type=='cpu' and os.nice(0)>=15
    return m

class Both:
    def __init__(self, out):
        self.out = out
        self.console = sys.stdout
    def write(self, text):
        self.console.write(text)
        self.out.write(text)
        if '\n' in text: self.flush()
        return len(text)
    def flush(self):
        self.console.flush()
        self.out.flush()

def parse(m, text):
    ids = m.encode(text)
    assert len(ids)==T and ids[0]==m.id['~'] and 1 not in ids and m.decode(ids)==text
    return ids

@t.no_grad()
def generate(m):
    tick = time.monotonic()
    print('D103 stock generation',datetime.now().astimezone().isoformat())
    for fn in ['sample.py',daughter.__file__,CONFIG]: print(Path(fn).name,'sha256',sha(fn))
    print('fresh seeds',f'{FIRST}..{FIRST+B*P-1}',B*P,'poems. prompt ~ + 80 draws, temp 0.85; stock per-seed RNG')
    with open('fresh.jsonl','w',encoding='utf-8') as out:
        for j in range(B*P):
            seed = FIRST+j
            text = m.generate('~',80,temperature=0.85,seed=seed)
            parse(m,text)
            print(json.dumps(dict(seed=seed,text=text),ensure_ascii=False),file=out)
            if (j+1)%40 == 0:
                out.flush()
                print('generated',j+1,'elapsed',f'{time.monotonic()-tick:.1f}')
    print('fresh.jsonl sha256',sha('fresh.jsonl'))
    Path('poem.txt').write_text(m.generate('~',80,temperature=0.85,seed=20261227)+'\n',encoding='utf-8')
    print('outside measurements: poem.txt seed 20261227 sha256',sha('poem.txt'))


def run(m=None):
    with open('sample.txt','w',encoding='utf-8') as out, contextlib.redirect_stdout(Both(out)):
        check('SAMPLER START')
        try:
            if m is None: m = model()
            generate(m)
        except Exception:
            traceback.print_exc(file=sys.stdout)
            raise
        finally: check('SAMPLER END')
        print('sampling PASS')

if __name__=='__main__': run()
