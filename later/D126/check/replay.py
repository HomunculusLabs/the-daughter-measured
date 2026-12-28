"""Run only through the campaign dpy from D126-v. Reproduce original gates in a disposable tree here.
No source may be run from, or outputs written into, the neighboring run. No links.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import gzip, hashlib, json, os, runpy, shutil, tempfile, contextlib, time
here=Path.cwd().resolve()
assert here.name=='20261227-burn-D126-v' and Path(__file__).resolve().parent==here
orig=here.parent/'20261227-burn-D126'
lane=here.parents[1]
model=Path.home()/'Projects/daughter-eim1'
weights=model/'weights/daughter-eim1/model.safetensors'
sha=lambda b: hashlib.sha256(b).hexdigest()
wh=sha(weights.read_bytes()); assert wh=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
os.environ['TMPDIR']=str(here)
start=time.monotonic()
with (here/'replay.txt').open('w',buffering=1) as r,contextlib.redirect_stdout(r):
    print('D126-v isolated source replay; no imports from D126. All input copies temporary under verifier.')
    print('preregistration verifier',sha((here/'PREREG.md').read_bytes()))
    print('live weights start',wh)
    assert sha((orig/'output.txt').read_bytes())=='1cba4a2497d52fbba1fa0800a3f3404def07398cccbf4fe60a812622aea53ba6'
    txt=(orig/'output.txt').read_text(); first=(orig/'attempt1.txt').read_text()
    prereg=(orig/'PREREG.md').read_bytes()
    for marker in (b'\n## Locked comparison',b'\n## Run log'):
        h=sha(prereg.split(marker)[0]); assert h in first and h in txt
        print('prereg prefix through before',marker,'matched first and final',h)
    for f in (orig/'report.py',orig/'calibration.py',model/'daughter.py',weights,orig/'poems.jsonl',orig.parent/'20261224-wave4-D31/kernel.py'):
        h=sha(f.read_bytes()); assert h in first and h in txt
        print('both attempts',f.name,h)
    print('attempt1 terminated log after poems; no effect vector reported. Original pre-repair source/traceback not retained in run.')
    assert 'D126 verdict:' not in first and sha(txt.split('\nSupplement | ')[0].encode()) in txt
    assert sha((orig/'receipts.py').read_bytes())=='1b10b57f576f99e778f55433bcb171762c9c621c670a027e52519a43b6b54196'
    with tempfile.TemporaryDirectory(dir=here) as tmp:
        root=Path(tmp); dest=root/'runs'/orig.name; dest.mkdir(parents=True)
        for f in ['PREREG.md','calibration.py','report.py','analyze.py','supplement.py','receipts.py','brief.md','followups.json','index_line.txt']:
            src=orig/f
            if f in ['PREREG.md','calibration.py','report.py','analyze.py','supplement.py']: assert sha(src.read_bytes()) in txt
            shutil.copyfile(src,dest/f)
        for f in ['tools/common.py','runs/20261224-wave4-D31/kernel.py','runs/20261225-burn-D78/by_char.tsv','runs/20261225-burn-D78/census.tsv','runs/20261225-burn-D78/poems.tsv']:
            (root/f).parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(lane/f,root/f)
        os.chdir(dest)
        try:
            sys.path[:0]=[str(dest),str(root)]
            from tools.common import load
            m=load(threads=1)
            print('stock generate() from original seeds, threads=1 nice',os.nice(0))
            with Path('poems.jsonl').open('w',encoding='utf-8') as file:
                for seed in range(126270001,126270513):
                    text=m.generate(text='~',n=80,temperature=0.85,seed=seed)
                    file.write(json.dumps({'seed':seed,'text':text},ensure_ascii=False)+'\n')
            assert Path('poems.jsonl').read_bytes()==(orig/'poems.jsonl').read_bytes()
            print('every stock draw 512/512 byte-identical',sha(Path('poems.jsonl').read_bytes()),flush=True)
            del m
            for name in ['analyze.py','supplement.py','receipts.py']:
                runpy.run_path(str(dest/name),run_name='__main__')
            for f in ['poem.txt','output.txt']:
                bits=(dest/f).read_bytes()
                if bits!=(orig/f).read_bytes():
                    import difflib
                    print('\n'.join(difflib.unified_diff((orig/f).read_text().splitlines(),bits.decode().splitlines())))
                    raise AssertionError(f)
                print('exact replay',f,'bytes',len(bits),'sha256',sha(bits))
            with gzip.open(dest/'breaks.tsv.gz','rb') as a,gzip.open(orig/'breaks.tsv.gz','rb') as b:
                table=hashlib.sha256();rows=0
                while True:
                    x=a.read(2**20); y=b.read(2**20)
                    assert x==y
                    if not x:break
                    rows+=x.count(b'\n');table.update(x)
            print('all uncompressed TSV bytes identical, data rows',rows-1,'sha256',table.hexdigest())
            print('Replayed output.txt follows, original headers and numbers; independent code in verify.py.')
            print((dest/'output.txt').read_text(),end='')
        finally: os.chdir(here)
    assert sha(weights.read_bytes())==wh
    print('live weights end',wh)
    print('exact replay PASS, seconds',round(time.monotonic()-start,2))
print('D126-v replay PASS')
