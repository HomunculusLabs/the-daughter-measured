"""D38 item reconstruction and one-shot blinding. No scores or cue estimates exposed."""
import hashlib
import json
import gzip
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
SRC = HERE.parent / '20261224-wave4-D38'
P24 = HERE.parent / '20261224-wave3-D24' / 'output.txt'
WEIGHT = Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'
EXPECTED = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(p, t):
    with Path(p).open('x', encoding='utf8') as f:
        f.write(t)

def render(t):
    return t.replace('\n','⏎')

def anchor(t):
    return ''.join(c for c in t if c not in '~。，？！ ⏎\n')[:2]

def last(t):
    a = [x.strip(' \n') for x in t[1:].split('~')[:-1]]
    return next(x for x in reversed(a) if 10 <= len(x) <= 30)

def d24_plants():
    # Reconstruct sampling, not D24 judgments. The mark field is deliberately skipped.
    z = P24.read_text().split('SHEET 1 UNBLINDED',1)[1].split("\nthe brief's example",1)[0]
    rows = []
    for b in re.split(r'\n(?=#\d+ )', z)[1:]:
        h, a, b = [l for l in b.split('\n') if l.strip()][:3]
        kind, seed = re.match(r'#\d+ (\w+) seed (\d+)',h).groups()
        texts = dict(re.match(r'  (\w+) +\d  (.*)',l).groups() for l in [a,b])
        rows.append((kind, int(seed), texts))
    pairs = [(s, t) for k,s,t in rows if k=='matched' and s!=240001]
    pool = [a for k,s,t in rows if k=='heat' for a in t]
    assert len(pool)==120 and len(pairs)==119
    rng = random.Random(38)
    rng.shuffle(pool)
    rng.shuffle(pairs)
    return [(s,t['OFF' if j%2 else 'ON'],[0 if j%2 else 4],True) for j,(s,t) in enumerate(pairs[:30])]

def source():
    with gzip.open(SRC/'poems.json.gz','rt') as f:
        poems = json.load(f)
    out = {}
    for q in [1,2,3]:
        raw = poems[f'sheet {q}']
        k = 3 if q==3 else 5
        if q==1:
            data = {390001+j:[col[j][0] for col in raw] for j in range(80)}
        else:
            data = {s:[last(t) for t in row] for s,row in raw}
        assert len(data)==[0,80,100,120][q] and all(len(r)==k for r in data.values())
        order, inserts = list(data), d24_plants() if q==1 else []
        rng = random.Random(382024 + q-1)
        rng.shuffle(order)
        rng.shuffle(inserts)
        sheet, n, seen = [], 0, set()
        for j in range(k):
            batch=[]
            for i,s in enumerate(order):
                t=data[s][(i+j)%k]
                if (s,t) in seen:
                    continue
                seen.add((s,t))
                batch.append((s,render(t),[a for a,x in enumerate(data[s]) if x==t],False))
            batch.extend(inserts[j::k])
            rng.shuffle(batch)
            sheet.append(f'== block {j+1} ==')
            for s,t,arms,plant in batch:
                n+=1
                out[q,n]=dict(sheet=q,old=n,seed=s,text=t,at=arms,plant=plant)
                sheet.append(f'{n}  {t}')
        assert ('\n'.join(sheet)+'\n').encode() == (SRC/f'sheet{q}.txt').read_bytes(), f'sheet {q} display mismatch'
    return out

def splitshuffle(rows):
    # Fresh random order, repair close twin pairs without consulting content or arm.
    rnd=random.SystemRandom()
    rnd.shuffle(rows)
    def clear(i,r):
        return all(z==i or rows[z]['seed']!=r['seed'] for z in range(max(i-20,0),min(len(rows),i+21)))
    for i in range(len(rows)):
        if not clear(i,rows[i]):
            choices=[j for j in range(len(rows)) if abs(i-j)>20 and clear(i,rows[j]) and clear(j,rows[i])]
            j=rnd.choice(choices)
            rows[i],rows[j]=rows[j],rows[i]
    assert all(clear(i,r) for i,r in enumerate(rows))
    return rows

def main():
    assert not Path('key.json').exists()
    assert sha(WEIGHT)==EXPECTED
    paths=[SRC/f'{fn}{i}.txt' for fn in ['sheet','ratings','guess'] for i in [1,2,3]]+[SRC/'poems.json.gz',P24]
    hashes={str(p.relative_to(HERE.parent)):sha(p) for p in paths}
    rows=source()
    key=[]
    log={'weight_start':sha(WEIGHT),'source':hashes,'local':{}}
    for code in ('S','P'):
        part=splitshuffle([v for v in rows.values() if (v['sheet']==1)==(code=='P')])
        view=[]
        for i, r in enumerate(part,1):
            key.append(dict(id=f'{code}{i}',**r))
            view.append(f"{i} {r['text']}")
        save(code+'.txt','\n'.join(view)+'\n')
        print(code, 'blind rows',len(view))
    for p in ['PREREG.md','blind.py','S.txt','P.txt']:
        log['local'][p]=sha(p)
    b=json.dumps(key,ensure_ascii=False,indent=1)+'\n'
    log['key_sha256']=hashlib.sha256(b.encode()).hexdigest()
    save('key.json',b)
    save('setup.json',json.dumps(log,indent=2)+'\n')
    print('Source displays: byte-identical; spacing passed. key_sha256 (memory only):',log['key_sha256'])

if __name__=='__main__':
    main()
