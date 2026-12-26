"""Recover the source rows and old ratings ONLY AFTER the full lock passes."""
import sys
sys.dont_write_bytecode=True
from blind import HERE,SRC,EXPECTED,WEIGHT,Path,sha,json,anchor,source
from lock import judgments
from collections import Counter,defaultdict

KEYHASH='84a784810b2053304c92fd7cdc11ca97d115f30597f92df217c597e01e0d13fc'
REGHASH='64bdaed78ad8e9acbbf2cc66fb7468b036cc84349d629855e91f251ca9792ff5'

def checked():
    setup=json.loads(Path('setup.json').read_text())
    assert sha('PREREG.md')==REGHASH
    seal='marks-locked.sha256'
    locked={p:h for h,p in (s.split('  ') for s in Path(seal).read_text().splitlines())}
    assert all(sha(p)==h for p,h in locked.items())
    marks,files=judgments()
    assert set(locked)==set(files+list(setup['local'])+['setup.json','lock.py'])
    assert len(marks)==1139
    print('PREREG.md sha256',sha('PREREG.md'))
    print('marks-locked.sha256',sha(seal),'PASS all files | scores and text checks present for',len(marks))
    print('setup.json sha256',sha('setup.json'))
    print('weights before blinding',setup['weight_start'])
    assert setup['weight_start']==sha(WEIGHT)==EXPECTED
    # No reads of key, old scores, or guesses occur until this point.
    assert sha('key.json')==setup['key_sha256']==KEYHASH
    print('key.json sha256 matches in-memory commitment',KEYHASH)
    key=json.loads(Path('key.json').read_text())
    for p,h in setup['source'].items():
        assert sha(HERE.parent/p)==h
        print('source',p,h)
    src=source()
    assert len(src)==len(key)==len(marks)
    assert {k['id'] for k in key}==set(marks)
    assert {(k['sheet'],k['old']) for k in key}==set(src)
    shown={f'{c}{n}':s for c in 'SP' for n,s in (l.split(' ',1) for l in Path(c+'.txt').read_text().splitlines())}
    assert shown=={k['id']:k['text'] for k in key}
    old={}
    for q in (1,2,3):
        digits=''
        for line in (SRC/f'guess{q}.txt').read_text().splitlines():
            if not line.strip():continue
            k,*parts=line.split()
            assert int(k)==len(digits)+1
            digits+=''.join(parts)
        assert len(digits)==sum(qq==q for qq,n in src)
        for line in (SRC/f'ratings{q}.txt').read_text().splitlines():
            if not line.strip():continue
            n,a,b,head=line.split()
            n=int(n)
            assert (q,n) not in old and head==anchor(src[q,n]['text'])
            assert a+b in ('2-','1s','1r','1h','0r','0s','0h')
            old[q,n]=(int(a),b,int(digits[n-1]))
    assert set(src)==set(old)
    pos=defaultdict(list)
    for k in key:
        idx=k['sheet'],k['old']
        assert k==dict(id=k['id'],**src[idx])
        k['opus'],k['orig_fault'],k['guess']=old[idx]
        v=marks[k['id']]
        k['astra'],k['fault']=int(v[0]),v[1]
        k['pos']=int(k['id'][1:])
        pos[k['seed']].append(k['pos'])
    gap=min(b-a-1 for row in pos.values() for a,b in zip(sorted(row),sorted(row)[1:]))
    assert gap>=20
    print('PASS re-render all saved sheets byte for byte; every id, source row and text linked once')
    print('minimum intervening items same seed:',gap)
    for q in (1,2,3):
        rows=[k for k in key if k['sheet']==q]
        pool=[k for k in rows if not k['plant']]
        by=Counter((k['seed'],a) for k in pool for a in k['at'])
        seeds=sorted(set(s for s,a in by))
        assert by==Counter((s,a) for s in seeds for a in range(3 if q==3 else 5))
        print('sheet',q,'shown',len(rows),'nonplant',len(pool),'plants',len(rows)-len(pool),'cells',len(by),'seeds',len(seeds),'range',min(seeds),max(seeds),'cell copies',len(by)-len(pool))
    print('full reading',len(key),'= poems',sum(k['sheet']==1 for k in key),'+ stanzas',sum(k['sheet']!=1 for k in key),'| nonplant unique displays',sum(not k['plant'] for k in key),'| expanded nonplant cells',sum(len(k['at']) for k in key if not k['plant']))
    return key

if __name__=='__main__': checked()
