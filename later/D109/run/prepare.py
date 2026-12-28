"""D109. From this run directory use the campaign dpy on prepare.py, then analyze.py.
The calibration panel is separate from the new experiment. Read old files only;
import the inspected, hash-pinned incremental sampler for generation only.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import copy, csv, datetime, gzip, hashlib, importlib.util, json, os, time, traceback
ROOT = Path(__file__).resolve().parent
assert Path.cwd() == ROOT
OLD = ROOT.parent / '20261225-burn-D26-repl'
HOME = Path.home() / 'Projects/daughter-eim1'
WEIGHT = HOME / 'weights/daughter-eim1/model.safetensors'
PINS = {WEIGHT:'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
        ROOT/'PREREG.md':'1ea86146947c08095f98204f338e05d11ae53fd7f856acd6328b183d1eabffe3',
        HOME/'daughter.py':'f1afeb0d0acbd0552134c7456c0be9619642d320530636df6fdfe314b4d35dfb'}
PERSON='你妳我他她吾汝君自人誰兒女童姊姐娘妹'
HURT=(31,45,87)
TAGS=(10,11,31,45,79,87)
START,N,BATCH=2109100001,14400,160
sys.path.insert(0,str(ROOT.parents[1]))

def now(): return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def pins(log,label):
    log(label,now())
    for p,s in PINS.items():
        actual=sha(p); log(p.name,'sha256',actual,'PASS' if actual==s else 'FAIL')
        assert actual==s, p.name

def load(log):
    try:
        import torch as t
        t.set_num_interop_threads(1)
        from tools.common import load as stock_load
        m=stock_load(threads=1)
    except Exception:
        log('blocked: venv or model load',traceback.format_exc()); raise
    log('D109 dpy torch',t.__version__,'cpu threads',t.get_num_threads(),'interop',t.get_num_interop_threads(),'nice',os.nice(0),m.embed.dtype,'vocab',len(m.vocab))
    assert m.embed.dtype==t.float64 and m.embed.device.type=='cpu' and t.get_num_threads()==1
    assert m.id['~']==0 and m.id['＊']==1 and len(m.vocab)==384
    assert len(PERSON)==len(set(PERSON)) and all(c in m.id for c in PERSON)
    d=m.W['descriptors'][:96]
    assert t.equal(d>0.30,d>d.amin(dim=1,keepdim=True))
    tags=tuple((d[:,m.id['疼']]>.30).nonzero().flatten().tolist()); assert tags==TAGS
    log('疼 tags',','.join(map(str,tags)),'ON >0.30 equals >row minimum. PERSON',PERSON,len(PERSON))
    return m

def edit(m,cut):
    # Only a new lookup tensor, never edit the weights or the output map.
    j=m.id['疼']; w=m.W; card=w['descriptors'][:,j].clone()
    for r in cut:
        assert r in TAGS
        card[r]=w['descriptors'][r].min()
    other=copy.copy(m); other.embed=m.embed.clone()
    other.embed[j]=w['input.word'][:,j]+w['input.meaning']@card
    return other

def anchor(m,log):
    import torch as t
    table=OLD/'fresh-sites.tsv'; archive=OLD/'fresh.jsonl.gz'
    assert sha(table)=='35aecac33586a61777fb3f9b7316011a13b9c79de8958b9c3222db898778bf78'
    assert sha(archive)=='f927984137853491f48e1be635127b754b1e2a666cc8d58102ee2a9fe1b8ba12'
    with table.open(encoding='utf8') as f: rows=list(csv.DictReader(f,delimiter='\t'))
    with gzip.open(archive,'rt',encoding='utf8') as f: poems=[json.loads(l) for l in f]
    assert len(rows)==300 and len(poems)==20000
    ids=t.tensor([m.encode(poems[int(x['seed'])-1726030001]) for x in rows]); pos=t.tensor([int(x['position']) for x in rows]); person=m.encode(PERSON)
    assert (ids[t.arange(len(pos)),pos]==m.id['疼']).all()
    def read(mod):
        out=t.empty(len(pos),len(m.vocab),dtype=t.float64)
        for idx in pos.argsort().split(40):
            logp=mod.forward(ids[idx,:int(pos[idx].max())+1]); out[idx]=logp[t.arange(len(idx)),pos[idx]].exp()
        return out
    base=read(m); err=0.
    log('CALIBRATION ONLY D26-repl',len(rows),'archived sites (not first-only), T=1 with ＊, all occurrences edited at input')
    for name,cut in [('HURT',HURT),('tag45',(45,))]:
        d=(read(edit(m,cut))-base)*100
        net=d[:,person].sum(1); tv=d.abs().sum(1)*.5
        for key,actual in [('pp_',net),('tv_pp_',tv)]:
            expected=t.tensor([float(x[key+name]) for x in rows],dtype=t.float64)
            err=max(err,float((actual-expected).abs().max()))
        log(name,'PERSON',f'{net.mean():+.2f}','TV',f'{tv.mean():.2f}','pp')
        if name=='HURT': assert (f'{net.mean():+.2f}',f'{tv.mean():.2f}')==('+0.46','6.19')
        else: assert f'{net.mean():+.2f}'=='-2.07'
    assert err<1e-8
    log('D26-repl anchor PASS, maximum site error pp',f'{err:.4g}')

def generate(m,log):
    src=OLD/'sample.py'; assert sha(src)=='b9380445c1f9b56d1d4f95646368acc9534749132d817a8173296a2019eaad7c'
    # The original module asserts its containing directory is cwd at import.
    # Use an unmodified, hash-checked local copy so we never leave this run.
    import shutil
    local=ROOT/'d26_draw.py'
    if not local.exists(): shutil.copyfile(src,local)
    assert sha(local)==sha(src)
    spec=importlib.util.spec_from_file_location('d26_draw',local)
    draw=importlib.util.module_from_spec(spec); spec.loader.exec_module(draw)
    log('D26-repl/sample.py draw sha256',sha(src))
    log('FRESH prompt ~ T=0.85 id 1 blocked, 80 draws per seed, planned',N,'batch',BATCH,'first seed',START)
    dest=ROOT/'new.jsonl.gz'; tmp=ROOT/'new.jsonl.gz.part'; t0=time.monotonic()
    # Only a wall-time guard during this particular 45-minute worker session, not a statistical stop.
    count=0
    with tmp.open('wb') as buf, gzip.GzipFile(filename='',mode='wb',fileobj=buf,compresslevel=2,mtime=0) as f:
        for i in range(0,N,BATCH):
            batch=draw.draw(m,START+i,BATCH,log if not i else None)
            assert len(batch)==BATCH
            for k,s in enumerate(batch):
                assert len(s)==81 and s[0]=='~' and 1 not in m.encode(s)
                f.write((json.dumps([START+i+k,s],ensure_ascii=False)+'\n').encode())
            count+=len(batch)
            if count==BATCH or count%1600==0 or count==N: log('drawn',count,'elapsed seconds',round(time.monotonic()-t0,2))
            if '2026-12-27T12:00:00-05:00'<=now()<'2026-12-27T12:09:00-05:00' and count<N:
                log('WALL GUARD PARTIAL',count,'of',N); break
    tmp.replace(dest)
    log('fresh actual',count,'seeds',f'{START}..{START+count-1}','archive sha256',sha(dest))
    (ROOT/'poem.txt').write_text(m.generate('~',80,temperature=.85,seed=20261227)+'\n',encoding='utf8')
    log('separate ritual poem.txt seed 20261227 sha256',sha('poem.txt'))
    return count,sha(dest)

def prepare(log):
    pins(log,'START preparation'); log('prepare.py sha256',sha('prepare.py'))
    m=load(log); import torch as t
    with t.inference_mode():
        anchor(m,log)
        count,digest=generate(m,log)
    pins(log,'END preparation'); log('PREP PASS')
    return dict(count=count,digest=digest,script=sha('prepare.py'),prereg=sha('PREREG.md'))

if __name__=='__main__':
    with open('preparation.txt','w',encoding='utf8',buffering=1) as fp:
        def record(*a):
            print(*a,file=fp); print(*a,flush=True)
        try: meta=prepare(record)
        except Exception:
            record(traceback.format_exc()); pins(record,'preparation exception'); raise
    meta['log']=sha('preparation.txt')
    Path('ready.json').write_text(json.dumps(meta,sort_keys=True)+'\n',encoding='utf8')
