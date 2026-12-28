"""D152-v: stock and interrupted D07 audit. Run only under the campaign's dpy."""
import sys, os, csv, json, hashlib, math, time
from pathlib import Path
from collections import Counter
from contextlib import redirect_stdout
sys.dont_write_bytecode = True
here=Path.cwd()
assert here==Path(__file__).resolve().parent and here.name=='20261227-burn-D152-v'
os.environ['TMPDIR']=str(here)
source=here.with_name('20261227-burn-D152')
old=here.with_name('20261225-burn-D07-repl.cut1')
modelroot=Path.home()/'Projects/daughter-eim1'
weights=modelroot/'weights/daughter-eim1/model.safetensors'
sys.path.insert(0, str(here.parents[1]/'tools'))
clock=time.monotonic()
def hashof(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def checkfiles():
    for p, expect in [(weights,'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'),(source/'PREREG.md','13213e706b3bb8372a533f2bec963fd737876d0495dbfa72c54f9e669dcb355c'),(here/'PREREG.md','f5398cd523f4826de6a0d247863c69e93a1cebbe52e6be3e66285652266c8cd9')]:
        print('pin',p.parent.name,p.name,hashof(p)); assert hashof(p)==expect

def readtsv(p):
    with p.open() as stream: return list(csv.DictReader(stream, delimiter='\t'))
def show(c):return {' ':'␠','\n':'⏎'}.get(c,c)

def load_model():
    global th
    import torch as th, common
    th.set_num_interop_threads(1)
    m=common.load(threads=1)
    print('CPU stock',th.__version__,'nice',os.nice(0),'threads',th.get_num_threads(),'interop',th.get_num_interop_threads())
    assert th.get_num_threads()==th.get_num_interop_threads()==1 and os.nice(0)>=15
    assert m.embed.device.type=='cpu' and m.embed.dtype==th.float64
    return m

def tables(m):
    given=m.W['descriptors'].T @ m.W['input.meaning'].T
    own=m.W['input.word'].T.contiguous()
    combined=given+own
    print('transposed composition E=P+W vs stock max abs',float((combined-m.embed).abs().max()))
    assert th.allclose(combined,m.embed,rtol=0,atol=1e-12)
    assert combined.size()==(384,128) and len(set(m.vocab))==len(m.vocab)==384
    return combined,given,own

def direct(x,p):
    # x = [draw, type, feature] or [type, feature]; p = probabilities by type
    mu=(x*p[...,None]).sum(-2,keepdim=True)
    a=(x-mu)*p.sqrt()[...,None]
    c=a.transpose(-2,-1)@a
    return c.diagonal(dim1=-2, dim2=-1).sum(-1).square()/c.square().sum((-1,-2))

def hist(m,poems):
    counter=Counter(''.join(poems))
    assert set(counter)<=set(m.vocab) and '＊' not in counter
    return th.tensor([counter[c] for c in m.vocab],dtype=th.float64)

def sample(m,path,seed,n,replay):
    data=[json.loads(x) for x in (path/'fresh.jsonl').read_text().splitlines()]
    assert len(data)==n
    poems=[]
    for i,entry in enumerate(data):
        assert set(entry)=={'seed','text'} and entry['seed']==seed+i
        s=entry['text']; assert len(s)==81 and s.startswith('~') and m.decode(m.encode(s))==s
        if i in replay: assert s==m.generate('~',n=80,temperature=0.85,seed=seed+i),seed+i
        poems.append(s)
    print('Stock replay',path.name,len(replay),'of',len(data),'seeds',seed,'..',seed+n-1,'matched; bare ~, 80 draws T=0.85, retained 81, unique texts',len(set(poems)))
    return poems

def audit():
    print('D152-v independent replay, ceremony and cut1 count alignment audit')
    checkfiles()
    out=(source/'output.txt').read_text()
    original=(old/'output.txt').read_text()
    assert hashof(old/'output.txt')=='9d131be63d3b37fc1249e3a1abb231dfae81d0ae0951dc8983e93ba368dc35ef'
    for folder,files,record in [(old,['analyze.py','PREREG.md','assignments.tsv','fresh.jsonl'],original),(source,['analyze.py','PREREG.md','fresh.jsonl','poem.txt']+[p.name for p in source.glob('draws-*.tsv')],out)]:
        for p in [folder/f for f in files]+[weights,modelroot/'daughter.py']:
            h=hashof(p); print(folder.name,p.name,h); assert h in record
    assert hashof(modelroot/'weights/daughter-eim1/config.json') in original
    assert out.count(hashof(weights))==out.count(hashof(source/'PREREG.md'))==2
    assert 'COMPLETE. Hashes unchanged.' in out and 'FAILED OR INCOMPLETE' not in out
    times=[(source/f).stat().st_mtime_ns for f in ('PREREG.md','analyze.py','fresh.jsonl','output.txt','brief.md')]
    print('Source mtime_ns prereg, analysis, fresh, output, brief',times)
    assert times==sorted(times)
    try: m=load_model()
    except Exception as err: print('blocked:',repr(err)); raise
    with th.inference_mode():
        e,_,_=tables(m); dot=m.id['。']
        oldpoems=sample(m,old,73070001,200,[0,100,199]); counts=hist(m,oldpoems)
        p=counts/counts.sum(); obs=direct(e,p).item()
        print(f'cut1 full stops {int(counts[dot])}/{int(counts.sum())} observed PR {obs:.5f}')
        assert f'input PR={obs:.5f}' in original and f'cut1 observed PR={obs:.5f}' in out
        # Follow original count direction, not the new worker's inverse assignment.
        xc=e-e.mean(dim=0); lengths=th.linalg.vector_norm(xc,dim=-1,keepdim=True); unit=xc/lengths
        rows=readtsv(old/'assignments.tsv'); seeds=list(range(73074001,73075000)); assert [int(x['seed']) for x in rows]==seeds
        allp=th.stack([th.randperm(len(p),generator=th.Generator().manual_seed(seed)) for seed in seeds])
        pr=[]
        for a in allp.split(32):
            # swap donor names rather than indices
            fixed=th.where(a==dot,a[:,dot,None],a); fixed[:,dot]=dot
            pr.append(th.stack([direct(e,p[a]),direct(e,p[fixed]),direct(unit[a]*lengths,p)]))
        ns=[]
        for col,v in zip(('permute_counts','fix_stop','keep_lengths'),th.cat(pr,dim=1)):
            raw=th.tensor([float(x[col]) for x in rows],dtype=th.double)
            err=(raw-v).abs().max().item(); assert err<1e-8
            k=int((v<=obs).sum());ns.append(k)
            lo,hi=[v.quantile(q).item() for q in (0.025,0.975)]
            print(f'cut1 {col}: max direct err {err:.3e}, mean={v.mean():.5f} central95=[{lo:.5f}, {hi:.5f}] <=stock {k}/{len(v)}')
            assert f'{k}/{len(v)}' in original and f'{k}/{len(v)}' in out and f'{lo:.5f}, {hi:.5f}' in out
            assert (lo<=obs<=hi)==(col=='fix_stop')
        assert ns==[0,191,0]
        print('cut1 PASS at elapsed',round(time.monotonic()-clock,2))
        poems=sample(m,source,91520001,240,range(240)); assert not set(poems).intersection(oldpoems)
        c=readtsv(source/'counts.tsv'); assert len(c)==len(m.vocab)
        for label,subset in [('all',poems),('first',poems[:120]),('last',poems[120:])]:
            h=hist(m,subset); total=int(h.sum()); assert total==81*len(subset)
            for i,row in enumerate(c):
                assert int(row['id'])==i and row['token']==show(m.vocab[i]) and int(row[label])==int(h[i])
            pr=direct(e,h/h.sum())
            flat=e[m.encode(''.join(subset))]; sv=th.linalg.svdvals(flat-flat.mean(0))
            svpr=sv.square().sum().square()/sv.pow(4).sum()
            assert abs(svpr-pr)<1e-8
            print(f'{label} {int((h>0).sum())}/{len(h)} types, 。 {int(h[dot])}/{total} = {h[dot]/total:.2%}, weighted PR {pr:.5f}, expanded SVD PR {svpr:.5f}, err {abs(svpr-pr):.3e}')
        ceremony=m.generate('~',80,temperature=0.85,seed=20261227)
        assert (source/'poem.txt').read_text()==ceremony+'\n' and json.dumps(ceremony,ensure_ascii=False) in out
        print('poem.txt exact stock ritual 20261227, not in sample',ceremony not in poems)
        assert ceremony not in poems
    checkfiles(); print('REPLAY PASS',round(time.monotonic()-clock,2),'s')

if __name__=='__main__':
    with open('replay.log','w',buffering=1) as f, redirect_stdout(f): audit()
    print('D152-v stock + cut1 replay PASS; replay.log')
