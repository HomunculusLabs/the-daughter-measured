"""Generate only; from the run directory via dpy. No weight or repo changes."""
import sys
sys.dont_write_bytecode = True
import hashlib, importlib.util, json, os, time
from pathlib import Path
from datetime import datetime

HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
LANE = HERE.parents[1]
OLD = HERE.parent / '20261224-wave4-D35'
sys.path[:0] = [str(LANE), str(OLD)]
from tools.common import WDIR, ROOT, load
import torch
torch.set_grad_enabled(False)
WEIGHT = Path(WDIR) / 'model.safetensors'
EXPECT = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
BASE, GOAL, BLOCK, B = 81500000, 38400, 9600, 128
RITUAL = 20261225

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def gate():
    actual = sha(WEIGHT)
    assert actual == EXPECT, actual
    return actual

def check_model(m):
    assert torch.get_num_threads() == 1 and m.embed.device.type == 'cpu'
    assert m.embed.dtype == torch.float64 and m.id['~'] == 0 and m.id['＊'] == 1
    assert os.nice(0) >= 15

def replay(m, seed):
    # Stock generator, stock forward. Remove only the pointer BEFORE the joint softmax.
    scores = m._scores
    def no_copy(x, name, index):
        if name == 'pointer':
            return x.new_full((x.size(0),x.size(1),x.size(1)), -torch.inf)
        return scores(x, name, index)
    m._scores = no_copy
    try:
        return m.generate('~', n=80, temperature=0.85, seed=seed)
    finally:
        del m._scores

def main():
    t0 = time.monotonic()
    with open('generation.log', 'x', encoding='utf8') as log:
        def say(*args):
            print(*args, file=log, flush=True)
            print(*args, flush=True)
        say('start', datetime.now().astimezone().isoformat(), HERE.name, 'EIM-1')
        say('prereg sha256', sha('PREREG.md'))
        say('weights sha256 before', gate())
        say('config sha256', sha(WEIGHT.with_name('config.json')))
        say('daughter.py sha256', sha(Path(ROOT)/'daughter.py'))
        path = OLD/'analyze.py'
        say('D35 generator', path.parent.name, 'sha256', sha(path))
        assert sha(path) == '20e12ec03e838ac4fcb47f90e5414d2795e5881ce88d4a2890321f7a717a627c'
        spec = importlib.util.spec_from_file_location('cached35', path)
        d = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(d)
        assert (d.TEMP, d.CHARS) == (0.85, 80)
        m = load(threads=1)
        check_model(m)
        say('CPU', m.embed.device, m.embed.dtype, 'torch',torch.__version__,'threads',torch.get_num_threads(),'nice',os.nice(0))
        say('prompt ~ | 80 new draws | T 0.85 | unknown id 1 masked | pointer off | planned', GOAL,'block',BLOCK,'batch',B)
        ritual = m.generate('~', 80, temperature=0.85, seed=RITUAL)
        Path('poem.txt').write_text(ritual+'\n', encoding='utf8')
        say('ritual stock pointer ON only, not in pool', RITUAL, json.dumps(ritual,ensure_ascii=False))
        compared, done = [], 0
        with open('pool.jsonl', 'x', encoding='utf8') as out:
            for n in range(0,GOAL,B):
                if done and time.monotonic()-t0 >= 21*60:
                    say('Time guard: use completed prefix; no new batches')
                    break
                seeds = range(BASE+n, BASE+n+B)
                samples = d.batch(m,seeds,pointer=False)
                assert len(samples) == B
                if n % BLOCK == 0 or (n+B) % BLOCK == 0:
                    for i in ([0, B//2] if n % BLOCK == 0 else [-1]):
                        assert replay(m,seeds[i]) == samples[i][0], seeds[i]
                        compared.append(seeds[i])
                        say('cached vs uncached no-pointer generate PASS',seeds[i])
                for seed,(text,_) in zip(seeds,samples):
                    assert text.startswith('~') and len(text)==81 and '＊' not in text
                    print(json.dumps(dict(seed=seed,text=text),ensure_ascii=False),file=out)
                done += B
                out.flush()
                if done == B or done % (B*15)==0:
                    say('checkpoint poems',done,'elapsed_s', f'{time.monotonic()-t0:.2f}')
        say('generated',done,'poems | seeds',BASE,'through',BASE+done-1,'inclusive | new characters',done*80)
        say('uncached crosschecks passed',len(compared))
        say('pool.jsonl sha256',sha('pool.jsonl'))
        say('weights sha256 after generation',gate())
        say('GENERATION COMPLETE')

if __name__=='__main__':
    main()
