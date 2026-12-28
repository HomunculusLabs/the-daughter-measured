"""D176: run by campaign dpy from this directory, then dpy analyze.py.
Reads stock + archived generation routine, generating a NEW ordered panel.
"""
import sys
sys.dont_write_bytecode=True
import os, datetime, time, traceback, json, gzip, hashlib, shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
assert ROOT==Path.cwd()
OLD=ROOT.parent/'20261227-burn-D109'
sys.path.insert(0,str(ROOT.parents[1]))
HOME=Path.home()/'Projects/daughter-eim1'
WEIGHT=HOME/'weights/daughter-eim1/model.safetensors'
HERE=ROOT/'d26_draw.py'
PINS={WEIGHT:'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
      WEIGHT.with_name('config.json'):'36905e2a909714a867c95c0b68c1d2563d7e7048c81532bddb2acd359bc80092',
      ROOT/'PREREG.md':'41e6cd26e7643340f053a6e896275d4293d95b47e9fee9926d52a7af722c191f',
      HOME/'daughter.py':'f1afeb0d0acbd0552134c7456c0be9619642d320530636df6fdfe314b4d35dfb',
      ROOT.parents[1]/'tools/common.py':'99b8ab5645c1c93a8c4d10b030f6e2fb8fce088603328debcd12e6d91d8e6cc5',
      OLD/'d26_draw.py':'b9380445c1f9b56d1d4f95646368acc9534749132d817a8173296a2019eaad7c',
      OLD/'prefixes.tsv':'dbb2dca020a519867b0d3987e5235a49b0ae7f7507db39664892ebd3d95fe9da'}
START,N,BATCH=2176100001,32000,160
PERSON='你妳我他她吾汝君自人誰兒女童姊姐娘妹'
TRIPLE=(31,45,87)

def stamp():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def sha(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def pins(log,phase):
    log('D176',phase,stamp())
    for p,h in PINS.items():
        x=sha(p); log(p.name,'sha256',x,'PASS' if x==h else 'FAILED'); assert x==h,p

def model(log):
    try:
        import torch as t
        t.set_num_interop_threads(1)
        from tools.common import load
        m=load(threads=1)
    except Exception:
        log('blocked: venv/model load',traceback.format_exc()); raise
    log('D176 daughter-eim1 runner-astra','torch',t.__version__,m.embed.device,'threads',t.get_num_threads(),'interop',t.get_num_interop_threads(),'nice',os.nice(0),m.embed.dtype)
    assert t.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==t.float64
    assert m.id['~']==0 and m.id['＊']==1 and len(m.vocab)==384 and m.c['width']==128
    assert 1 not in m.encode(PERSON+'疼。')
    return m

def generate(log):
    pins(log,'START generation'); log('prepare.py',sha('prepare.py'))
    m=model(log); import torch as t
    # Upstream file has an import-time check for its containing directory as cwd.
    if not HERE.exists(): shutil.copyfile(OLD/'d26_draw.py',HERE)
    assert sha(HERE)==PINS[OLD/'d26_draw.py']
    import d26_draw
    assert Path(d26_draw.__file__).resolve()==HERE
    log('Generation only: unmodified D26-repl draw via D109, local copy',sha(HERE))
    log('plan',N,'new stock ~ poems; 80 steps, T=0.85, id 1 blocked, batch',BATCH,'first seed',START)
    t0=time.monotonic(); count=0
    with t.inference_mode(),open('poems.part','wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,compresslevel=2,mtime=0) as f:
        for offset in range(0,N,BATCH):
            poems=d26_draw.draw(m,START+offset,BATCH,log if offset==0 else None)
            assert len(poems)==BATCH
            for s in poems:
                assert s.startswith('~') and len(s)==81 and 1 not in m.encode(s)
                f.write((json.dumps([START+count,s],ensure_ascii=False)+'\n').encode()); count+=1
            if count==BATCH or count%3200==0:log('drew',count,'elapsed s',round(time.monotonic()-t0,2))
            if '2026-12-27T13:34:00-05:00'<=stamp()<'2026-12-27T13:44:00-05:00' and count<N:
                log('WALL LIMIT PARTIAL, only complete batches',count); break
    dest=Path('poems.jsonl.gz'); Path('poems.part').replace(dest)
    log('Generated',count,'seeds',f'{START}..{START+count-1}',dest.name,sha(dest))
    Path('poem.txt').write_text(m.generate('~',80,temperature=.85,seed=20261227)+'\n',encoding='utf8')
    log('poem.txt ritual only 20261227',sha('poem.txt'))
    pins(log,'END generation'); log('generation PASS')
    return {'count':count,'digest':sha(dest),'prepare':sha('prepare.py'),'prereg':sha('PREREG.md')}

if __name__=='__main__':
    with open('generation.txt','w',encoding='utf8',buffering=1) as f:
        def log(*a):print(*a,file=f);print(*a,flush=True)
        try: meta=generate(log)
        except Exception:
            log(traceback.format_exc()); pins(log,'generation failure'); raise
    meta['log']=sha('generation.txt')
    Path('ready.json').write_text(json.dumps(meta,sort_keys=True)+'\n',encoding='utf8')
