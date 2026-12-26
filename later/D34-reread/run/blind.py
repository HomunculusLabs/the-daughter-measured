"""D34 reread: make one anonymous booklet, then seal decisions and guesses separately.
Usage (via dpy): blind.py make | grades | guesses. No phase opens key.json for reading.
"""
import sys
sys.dont_write_bytecode = True
import json, hashlib, re, random, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
SRC = HERE.parent / '20261224-wave4-D34'
W = Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
WSHA = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
FROZEN = {'sheet1.txt': '049d5dd37832dfc192123772a6887b50fa7e0b0eaffd297849a331bdb75a0477',
          'sheet2.txt': 'd9ef4ef2599db3a2cfccdbe44f33647bec026052f082ab4bfa900b9d402049af',
          'ratings1.txt': 'bff70d681ad42c9eb5031eba95cbb659046c659a5b439e98fbff4995eb4bef24',
          'ratings2.txt': 'f6e1c465bf4d8e74aad95dda452a894efcbb2b0cc1478657dad9098fc841b3d5',
          'guess1.txt': '32f7d70590ff1d935e965d2a53e108419993b5cfeceea6380414dcaef00d3eaa',
          'guess2.txt': 'ed12e4102339fd2ccecc9c984b31aaa68114ed2e384477ed1ad5b9c168f3c587',
          'analyze.py': 'bcb8d8012ffdaedd15237961e5d494b1c88f11efd7c3aca3905ce60e53295ec7'}
BLOCKS = [f'read{i:03}.txt' for i in range(1,181,20)]

def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')

def sha(b):
    return hashlib.sha256(b).hexdigest()

def filehash(x):
    return sha(Path(x).read_bytes())

def pack(x):
    return (json.dumps(x, ensure_ascii=False, sort_keys=True, indent=2)+'\n').encode()

def emit(path,b):
    with Path(path).open('xb') as f:
        f.write(b)

def commit(path,d):
    b=pack(dict(time=now(),**d))
    emit(path,b)
    print(path,sha(b),b.decode())

def source_hashes():
    got = {f:filehash(SRC/f) for f in FROZEN}
    assert got==FROZEN and filehash(W)==WSHA
    return dict(got, **{'output.txt':filehash(SRC/'output.txt')})

def originals(k):
    # Script-only match: no item, side, or summary data sent to stdout.
    n = {1:120,2:60}[k]
    a = (SRC/f'sheet{k}.txt').read_text().strip('\n').split('\n\n')
    ref = (SRC/'output.txt').read_text().split(f'SHEET {k} UNBLINDED',1)[1].split('SHEET 2 UNBLINDED')[0]
    h = re.findall(r'^#(\d+) seed (\d+)  preferred: (ON|CUT|tie)  reason: (.)  guess: (right|wrong)\n([^\n]+)\n([^\n]+)',ref,re.M)
    assert len(a)==len(h)==n
    out={}
    for i,(block,record) in enumerate(zip(a,h),1):
        j,seed,pref,why,right,*lines = record
        title,*rows = block.split('\n')
        assert int(j)==i and title==f'#{i}' and len(rows)==2
        poems={}; tags=[]; oldmarks={}; arms=[]
        for row,line in zip(rows,lines):
            tag,text=row.split('  ',1)
            assert re.fullmatch('[a-z]{2}',tag) and tag not in tags
            arm,mark,copy = re.fullmatch(r'  (ON |CUT) ([012])  (.*)',line).groups()
            arm=arm.strip()
            assert copy==text and len(text)>0
            poems[arm]=text; oldmarks[arm]=int(mark); tags.append(tag); arms.append(arm)
        assert set(arms)=={'ON','CUT'} and poems['ON'][:40]!=poems['CUT'][:40]
        out[i]=dict(seed=int(seed),tags=tags,arms=arms,text=poems,oldmarks=oldmarks,oldpref=pref,why=why,right=right=='right')
    assert len(set(t['seed'] for t in out.values()))==n
    return out

def make():
    assert not any(Path(x).exists() for x in ['key.json','book.txt','make.lock'])
    src=source_hashes(); rng=random.SystemRandom(); key=[]; book=[]
    for k in (1,2):
        srcrows=originals(k)
        order=list(srcrows.keys()); rng.shuffle(order)
        for j in order:
            row=srcrows[j]; i=len(key)+1
            arms=row['arms'].copy(); rng.shuffle(arms)
            key.append(dict(id=i,sheet=k,number=j,seed=row['seed'],A=arms[0],B=arms[1]))
            book.append(f"{i:03} A {row['text'][arms[0]]}\n    B {row['text'][arms[1]]}\n")
    assert len(key)==len(book)==180
    b=''.join(book).encode(); kb=pack(key)
    emit('key.json',kb); emit('book.txt',b)
    commit('make.lock',dict(inputs=src,weights=WSHA,prereg=filehash('PREREG.md'),blind_code=filehash('blind.py'),key_sha256=sha(kb),book_sha256=sha(b),pairs=len(book)))

def check_book():
    t=json.loads(Path('make.lock').read_text())
    assert filehash('book.txt')==t['book_sha256'] and filehash('PREREG.md')==t['prereg'] and filehash('blind.py')==t['blind_code']
    return t

def grades():
    g={}
    for start,f in zip(range(1,181,20),BLOCKS):
        rows=Path(f).read_text().splitlines()
        assert len(rows)==20,f
        for i,row in enumerate(rows,start):
            j,a,b,w,r,note=row.split(maxsplit=5)
            assert i==int(j) and a in ('0','1','2') and b in ('0','1','2') and w in ('A','B','=') and note.strip(), i
            assert (a==b and w=='=' and r=='-') or (r in ('s','h','r') and ((a>=b and w=='A') or (b>=a and w=='B'))),i
            g[i]=dict(A=int(a),B=int(b),choice=w,why=r,note=note)
    assert len(g)==180
    return g

def guesses():
    out={}
    rows=Path('guesses.txt').read_text().splitlines()
    assert len(rows)==9
    for i,line in zip(range(1,181,20),rows):
        start,*parts=line.split(); x=''.join(parts)
        assert int(start)==i and re.fullmatch('[AB]{20}',x),i
        out.update(enumerate(x,i))
    assert len(out)==180
    return out

def grade_lock(check=False):
    check_book(); x=grades()
    d=dict(previous=filehash('make.lock'),files={f:filehash(f) for f in BLOCKS},pairs=len(x),marks=len(x)*2)
    if not check:
        commit('grades.lock',d)
    else:
        ref=json.loads(Path('grades.lock').read_text()); ref.pop('time')
        assert ref==d
    return x

def guess_lock(check=False):
    g=grade_lock(True); x=guesses()
    d=dict(previous=filehash('grades.lock'),guesses_sha256=filehash('guesses.txt'),guesses=len(x))
    if not check:
        commit('guesses.lock',d)
    else:
        ref=json.loads(Path('guesses.lock').read_text()); ref.pop('time')
        assert ref==d
    return g,x

if __name__=='__main__':
    {'make':make,'grades':grade_lock,'guesses':guess_lock}[sys.argv[1]]()
