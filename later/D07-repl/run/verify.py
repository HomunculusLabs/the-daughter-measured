"""Mechanical checks of transcript, ledgers and quotation coverage. Run via dpy verify.py."""
import sys
sys.dont_write_bytecode = True
import hashlib, json, csv, re
from pathlib import Path
from statistics import fmean
from contextlib import redirect_stdout
import torch as t

t.set_num_threads(1)
t.set_num_interop_threads(1)
NUM = re.compile(r'\d+(?:\.\.\d+|\.\d+)?(?:e[+\-]\d+)?%?')


def read(f):
    return Path(f).read_text(encoding='utf-8')


def digest(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def check():
    txt = read('output.txt')
    def quoted(line):
        assert line in txt, line
    w = Path.home() / 'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'
    for item in ['analyze.py','anchor.py','PREREG.md', 'poem.txt','anchor.jsonl','fresh.jsonl','blocks.tsv','shuffles.tsv',w]:
        val = digest(item)
        quoted(val)
        if item in ['PREREG.md',w]:
            assert txt.count(val)==2
        print(Path(item).name, val, 'OK')
    print('output.txt sha256',digest('output.txt'))
    quoted('PRIMARY ANCHOR 13 of 13 PASS')
    quoted('reader gates PASS')
    assert 'Traceback' not in txt and 'MISMATCH' not in txt
    for corpus,n,start in [('anchor',100,1),('fresh',300,737102501)]:
        batch=[json.loads(line) for line in read(corpus+'.jsonl').splitlines()]
        assert [ex['seed'] for ex in batch] == list(range(start,start+n))
        assert all(len(ex['text'])==81 and ex['text'].startswith('~') and '＊' not in ex['text'] for ex in batch)
        print(corpus, len(batch), 'poems, seed and length checks OK')
        if corpus=='anchor':
            orig=read('../20261224-wave1-D07/output.txt')
            assert batch[0]['text'] in orig
            assert len(set(''.join(ex['text'] for ex in batch[:10]))) == 129
        else:
            unique = len(set(''.join(ex['text'] for ex in batch)))
            quoted(f'pooled types {unique} of 384')
    def rows(path):
        with open(path,encoding='utf-8') as f:
            return [(int(r[0]),int(r[1]),tuple(map(float,r[2:]))) for r in list(csv.reader(f,delimiter='\t'))[1:]]
    def avg(rs):
        return [fmean(z) for z in zip(*rs)]
    def h3(r):
        return min(r[1:3]) >= 1.10*r[0]
    def fmt(v):
        return ' / '.join(f'{n:.5f}' for n in v[:4])
    starts = list(range(737102501,737102801,10))
    b = rows('blocks.tsv')
    assert [(x,y) for x,y,_ in b]==[(s,i) for s in starts for i in range(10)]
    batches = [[r for s,i,r in b if s==z] for z in starts]
    assert all(abs(page[0]-group[0][0]) < 1e-8 for group in batches for page in group)
    nat = [p[0] for p in batches]
    alt = [avg(p[1:]) for p in batches]
    natural = avg(nat)
    quoted('natural mean '+fmt(natural))
    quoted('block average rotated PR '+fmt(avg(alt)))
    quoted(f'H2 (max <=32): {sum(max(r[:4])<=32 for r in nat)}/30')
    quoted(f'H3 (both post-block >=1.10 times input): {sum(map(h3,nat))}/30')
    quoted(f'rotated H3 {sum(h3(r) for group in batches for r in group[1:])}/270')
    quoted(f'natural {natural[4]:.5f}; swapped {avg(alt)[4]:.5f} nats')
    indices=t.randint(30,(10000,30),generator=t.Generator().manual_seed(737105000)).tolist()
    def bootstrap(x):
        samples=sorted(fmean(x[i] for i in subset) for subset in indices)
        def q(p):
            pt=p*(len(samples)-1)
            j=int(pt)
            return samples[j]+(samples[j+1]-samples[j])*(pt-j)
        return f'{fmean(x):.5f} [{q(.025):.5f}, {q(.975):.5f}]'
    nll=bootstrap([s[-1]-r[-1] for s,r in zip(alt,nat)])
    quoted('NLL increase nats (95% CI) '+nll)
    for j,layer in enumerate(['L0','L1','final'],1):
        effect=bootstrap([100*(r[j]-s[j])/r[j] for r,s in zip(nat,alt)])
        quoted(f'{layer} natural minus rotated, % of natural (95% CI): '+effect)
    print('Paired block ledger and bootstrap OK, natural',fmt(natural),'rotated',fmt(avg(alt)))
    print('Final natural-minus-rotated percent, NLL cost:',effect,nll)
    perm=rows('shuffles.tsv')
    seeds=range(737104001,737104100)
    assert [(x,y) for x,y,_ in perm]==[(seed,s) for seed in seeds for s in starts]
    banks=[[r for x,y,r in perm if x==z] for z in seeds]
    assert all(abs(pr[0]-ref[0]) < 1e-8 for bank in banks for pr,ref in zip(bank,nat))
    stackpr=[avg(group) for group in banks]
    for j,layer in enumerate(['L0','L1','final'],1):
        controls = [row[j] for row in stackpr]
        ge = sum(x>=natural[j] for x in controls)
        quoted(f'{layer} trained {natural[j]:.5f}; control mean {fmean(controls):.5f} min {min(controls):.5f} max {max(controls):.5f}; >=trained {ge}/99 p={(1+ge)/100:.2f}')
    npass=sum(min(fmean(r[d]/r[0] for r in group) for d in (1,2))>=1.10 for group in banks)
    quoted(f'shuffled H3 mean-ratio pass {npass}/99')
    quoted(f'block pass {sum(h3(r) for s,x,r in perm)}/{len(perm)}')
    print('All',len(perm),'shuffled block entries reaggregated OK')
    verdict=txt.strip().split('D07-repl verdict: ')[-1]
    assert verdict in ['REPLICATED','PARTIALLY','FAILED']
    have=set(NUM.findall(txt))
    for path in ['brief.md','index_line.txt']:
        file=read(path)
        if path.endswith('.md'):
            assert file.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
            for heading in ['## Verified','## What it means','## Open questions']:
                assert heading in file.splitlines()
        else:
            assert len(file.splitlines())==1
        assert verdict in file
        numbers=NUM.findall(file)
        missing=[n for n in numbers if n not in have or n not in txt]
        print(path, len(numbers),'number tokens, missing',missing)
        assert not missing
    print('Mechanical checks PASS (not a separate scientific review)')


if __name__=='__main__':
    with open('verify.txt','w',encoding='utf-8') as f, redirect_stdout(f):
        check()
    print(read('verify.txt'))
