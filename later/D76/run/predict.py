"""Use D76's compact text-only rule. No torch, no model weights.
Run: dpy predict.py '~我愛你。我'  (one estimated next-step copy share per prefix).
In-domain: stock generated characters, prompt ~, total visible length 1..80.
No tokenization: supply actual model characters, not unknown spellings.
"""
import math
import sys
from pathlib import Path


def read_rule():
    lines = (Path(__file__).resolve().parent/'output.txt').read_text(encoding='utf8').splitlines()
    first = next(i for i,line in enumerate(lines) if line.startswith('coefficients for H ('))
    items = (line.split() for line in lines[first+1:first+16])
    return {key:float(value) for key,value in items}


H = read_rule()


def estimate(prefix):
    if not prefix.startswith('~') or len(prefix)>80:
        raise ValueError('expected a prefix starting with ~ of length 1..80')
    ch = prefix[-1]
    earlier = [i for i,c in enumerate(prefix[:-1]) if c==ch]
    distinct = len({prefix[i+1] for i in earlier})
    name = {' ':'space', '\n':'newline'}.get(ch, ch)
    value = H['intercept'] + H.get(name, 0.)
    value += H['log_length']*math.log(len(prefix))
    value += H['log1p_age']*math.log(len(prefix)-prefix.rfind('~'))
    if earlier:
        value += H['reciprocal_gap']/(len(prefix)-1-earlier[-1])
    for k in range(1,min(len(prefix),3)+1):
        count = sum(prefix.startswith(prefix[-k:],j) for j in range(len(prefix)-k))
        value += H[f'log1p_n{k}']*math.log1p(count)
    value += H['log1p_distinct_followers']*math.log1p(distinct)
    return max(0., min(1., value))


if __name__ == '__main__':
    if len(sys.argv)!=2:
        raise SystemExit(__doc__)
    text = sys.argv[1]
    estimate(text)
    print('t\tread\tH (estimated, before mask/temperature)')
    for t,ch in enumerate(text):
        print(f'{t}\t{ch!r}\t{estimate(text[:t+1]):.5f}')
