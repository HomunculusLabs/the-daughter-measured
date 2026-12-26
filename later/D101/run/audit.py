"""Post-result D101 checks specified in AUDIT.md; no adjustment to the decision rule."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from collections import Counter
from contextlib import redirect_stdout
import io
import gzip
import itertools
import re
import json
import math

import torch
from analyze import sha, WANT, WT, REG, DATA, NUM, HERE, PAIRS, LEADS, BASIC, T
from tools.common import load


LABEL = '[Supplementary checks — exploratory; see AUDIT.md]'


def direct_scan(m):
    slot = r'([一二兩三四])'
    gap = rf'((?:(?![{NUM}])[\u3400-\u9fff]){{0,2}}[，。？！ \n]*第?)'
    rx = re.compile('(?=' + slot + gap + slot + r'\2' + slot + ')')
    groups = {'一二三','二三四','三二一','四三二'}
    # Known test strings: overlapping, count-units, normalized 兩, punctuation, rejected unequal gaps and stanza breaks.
    def hits(row):
        for f in rx.finditer(row):
            w = (f[1]+f[3]+f[4]).replace('兩','二')
            if ''.join(sorted(w)) in ('一三二', '三二四'):
                yield f,w
    # The order here follows Unicode code points, not numeric value.
    assert sorted('一二三') == list('一三二') and sorted('二三四') == list('三二四')
    for sample,n in [('~一二三四',2),('~一朵花，兩朵花，三朵花',1),('~第四，第三，第二，第一',2),('~一二~三',0),('~一，二三',0),('~一年二年三',1),('~一十二十三',0)]:
        assert len(list(hits(sample)))==n
    raw, actual = Counter(), []
    for name,rel,first,n,expected in DATA:
        path = HERE.parent / rel
        assert sha(path)==expected
        with gzip.open(path,'rt',encoding='utf8') as stream:
            for i,line in enumerate(stream):
                obj = json.loads(line)
                row = obj if name=='D53' else obj['text']
                if name=='D68': assert obj['seed']==first+i and obj['label']=='stock (original weights)'
                for hit,word in hits(row):
                    raw[word] += 1
                    if word in groups:
                        actual.append((first+i,row,hit.start(1),hit.start(4),word,hit[2]))
        assert i+1==n
    print('overlapping regex: strict shapes any order',raw.total(),sorted(raw.items()))
    assert raw.total()==9 and len(actual)==5
    print('All ordered hits in seed order. P and rank are for the final glyph given the actual preceding page. Context is JSON escaped without edits.')
    isolated = spaced = 0
    for seed,row,a,b,word,sep in actual:
        assert row == m.generate('~',80,temperature=T,seed=seed)
        ids = torch.tensor([m.encode(row[:b])])
        assert 1 not in ids
        lp = m.forward(ids)[0,-1]
        lp[1] = -math.inf
        p = torch.softmax(lp/T,0)
        target = m.id[row[b]]
        edge = (a>0 and row[a-1] in NUM) or (b+1<len(row) and row[b+1] in NUM)
        isolated += not edge
        spaced += bool(sep)
        print(f'{seed} {word} third={row[b]} P={p[target]:.9f} rank={1+int((p>p[target]).sum())} top={json.dumps(m.vocab[int(p.argmax())],ensure_ascii=False)} adjacent_NUM={edge}',
              'hit='+json.dumps(row[a:b+1],ensure_ascii=False),
              'context='+json.dumps(row[max(0,a-8):b+9],ensure_ascii=False),'replay PASS')
    print(f'replay={len(actual)}/{len(actual)} spaced_or_same_frame={spaced}/{len(actual)} neither_edge_NUM={isolated}/{len(actual)} length_4_runs=0 (no 二三四 or 四三二)')
    assert raw['二三四']==raw['四三二']==0


def swaps(m):
    print('paired-score check: direct per-switch log odds from stock forward, no sampling or softmax constants')
    def gap(leads):
        # Keep all row-wise odds; combining rows explicitly removes the unigram bias.
        odds = []
        for prefix in leads:
            ids = torch.tensor([m.encode(prefix+c) for c,_ in PAIRS]); assert 1 not in ids
            p = m.forward(ids)[:,-1,:]/T
            block = []
            for i,j in itertools.combinations(range(len(PAIRS)),2):
                a,b = m.id[PAIRS[i][1]],m.id[PAIRS[j][1]]
                block.append((PAIRS[i]+'+'+PAIRS[j], float((p[i,a]-p[i,b])+(p[j,b]-p[j,a]))))
            odds.append(block)
        return {b[0][0]:math.fsum(v for _,v in b)/len(leads) for b in zip(*odds)}
    a = gap([s+x for s in LEADS for x in BASIC]); b = gap(LEADS); c = gap(['~'])
    for name,vals in [('E',a),('empty',b),('F',{key:a[key]-b[key] for key in a}),('tilde+measure only',c)]:
        avg = math.fsum(vals.values())/(2*len(vals))
        n = sum(v>0 for v in vals.values())
        print(name,f'direct gap={avg:+.6f} wins={n}/{len(vals)}')
        if name!='F': print('non-winning switches',*(f'{k}:{v:+.6f}' for k,v in vals.items() if v<=0))
        if name=='E': assert n==35 and round(avg,6)==1.478080
        if name=='empty': assert n==35 and round(avg,6)==1.420318
        if name=='F': assert n==18 and round(avg,6)==.057762
    active = (m.W['descriptors'][:96,m.encode(BASIC)]>.3).any(-1).nonzero().flatten().tolist()
    print(f'active tag rows among {BASIC} inputs={active} number active={len(active)}/96')


@torch.inference_mode()
def main():
    path = Path('output.txt')
    data = path.read_text(encoding='utf8')
    assert LABEL not in data and data.endswith('ALL INTEGRITY GATES PASS\n')
    assert 'D101 PARTIALLY SUPPORTED 2/5 B=FAIL C=FAIL D=PASS E=PASS F=FAIL' in data
    buf = io.StringIO()
    with redirect_stdout(buf):
        print('\n'+LABEL)
        print('registered block sha256',sha(path),'AUDIT.md sha256',sha('AUDIT.md'),'audit.py sha256',sha('audit.py'))
        assert sha('PREREG.md')==REG and sha(WT)==WANT
        print('supplement start stock sha256',sha(WT))
        m = load(threads=1)
        assert torch.get_num_threads()==1 and m.embed.device.type=='cpu'
        direct_scan(m)
        swaps(m)
        assert sha('PREREG.md')==REG and sha(WT)==WANT
        print('supplement end stock sha256',sha(WT),'PREREG sha256',sha('PREREG.md'))
        print('SUPPLEMENTARY INTEGRITY GATES PASS')
    assert path.read_text(encoding='utf8')==data
    with path.open('a',encoding='utf8') as f:
        f.write(buf.getvalue())
    print(buf.getvalue())


if __name__ == '__main__':
    main()
