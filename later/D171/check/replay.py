"""D171-v: verify source pins, prior, corpus and eligibility with unmodified stock.forward.
Run in -v via the burn dpy wrapper. Do not import study code.
"""
import sys
sys.dont_write_bytecode = True
import csv, gzip, hashlib, json, math, os, re, statistics, time, traceback
from collections import Counter
from pathlib import Path
from datetime import datetime
here = Path(__file__).resolve().parent
assert __debug__ and here == Path.cwd() and here.name == '20261227-burn-D171-v'
src = here.parent / '20261227-burn-D171'
old = here.parent / '20261225-burn-D02-repl'
tools = here.parents[1] / 'tools'
modeldir = Path('~/Projects/daughter-eim1')
wdir = modeldir/'weights/daughter-eim1'
weights = wdir/'model.safetensors'
S,N,K = 1971710000,24576,80
cues='相不我'; zjs='知見'; C=0.714310359104622; U=97; T=.85
sys.path.insert(0, str(tools))

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(label):
    print(label, datetime.now().astimezone().isoformat(), 'D171-v')
    assert sha(here/'PREREG.md')=='f29d3a75456ec83f70ebd228b1fbfe7072adc6821c19d23aa46d3c4f3770159a'
    assert sha(src/'PREREG.md')=='65ad7fb42df5d971a91ac2d1efa2cf79807036652d29832fc51bd77dcb76226f'
    assert sha(weights)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    assert sha(src/'output.txt')=='be86cbd38b00c10d4f4191032ad27d6fffe2c63ded4b1916c35a8bddd045e90a'
    print(label,'PREREG-v',sha(here/'PREREG.md'),'PREREG',sha(src/'PREREG.md'),'model.safetensors',sha(weights))
    pins=[weights,wdir/'config.json',modeldir/'daughter.py',tools/'common.py',old/'stream.py',old/'cuts-C.tsv']
    names=sorted(src.iterdir()); output=(src/'output.txt').read_text()
    for x in pins+names:
        h=sha(x)
        if x.name not in ('output.txt','brief.md','index_line.txt','verify_numbers.py','followups.json','design.py'):
            assert h in output, x
        if x in pins or x.name in ('PREREG.md','generate.py','analyze.py','report.py','intervene.py'):
            for item in ['PRE','POST']+(['GEN_PRE','GEN_POST','RECEIPTS_PRE','RECEIPTS_POST'] if x in pins or x.name in ('PREREG.md','generate.py') else []):
                assert f'{item} {x.name} sha256 {h}' in output.splitlines(), (item,x)
    return [(x.name,sha(x)) for x in pins+names]

def prelim():
    pins = check('START')
    for pair in pins: print('pin',*pair)
    (here/'source-snapshot.json').write_text(json.dumps(pins))
    o=(src/'output.txt').read_bytes()
    before=o.split(b'\nBEGIN COMPACT D171 ')[0]
    ext_sha=hashlib.sha256(before).hexdigest()
    assert ext_sha in (src/'EXTENSIONS.md').read_text() and ext_sha.encode() in o
    assert (src/'generation.txt').read_bytes() in o
    print('Verified registered transcript before extension',ext_sha)
    files='design.py PREREG.md generate.py generation.txt output.txt brief.md'.split()
    times=[(src/f).stat().st_mtime for f in files]; assert times==sorted(times)
    for f,s in zip(files,times):print('mtime',f,datetime.fromtimestamp(s).astimezone().isoformat())
    print('PREREG hash in generation start and end; local chronology consistent, not externally notarized.')
    with (old/'cuts-C.tsv').open() as f:
        r,=[v for v in csv.DictReader(f,delimiter='\t') if (v['layer'],v['neuron'])==('1','97')]
        assert r['target']=='相' and r['threshold_ge']==str(C)
        print('D02-repl cut',r,'C seeds 183758000..183758479')
    prev=(src.parent/'20261227-burn-D102/output.txt').read_text()
    seedline,=[s for s in prev.splitlines() if s.startswith('Fresh seeds=')];print('D102',seedline)
    assert '1271020000..1271026399' in seedline and S>1271026399
    line,=[s for s in prev.splitlines() if s.startswith('OUTPUT natural 相 clip 見 rank=')]
    vals=[float(re.search(f"'{ch}':([+.0-9]+)",line)[1]) for ch in zjs]
    print('D102',line);print('D102 natural 相 clip, 知 %.3f 見 %.3f'%tuple(vals))
    assert ('知 %.3f 見 %.3f'%tuple(vals)) in o.decode()
    normal=statistics.NormalDist()
    print('Rates from D102 sample expected events', {c:k*N/6400 for c,k in zip(cues,(513,41,29))})
    for n in (64,40):print('Design',n,'poems/sets approx 97.5% half-width SD',normal.inv_cdf(.9875)/math.sqrt(n),'80% MDE in SD',(normal.inv_cdf(.9875)+normal.inv_cdf(.8))/math.sqrt(n))
    f=json.loads((src/'followups.json').read_text());assert 0<len(f)<=2 and all(set(i)=={'title','goal'} for i in f)
    assert len((src/'index_line.txt').read_text().splitlines())==1
    assert (src/'brief.md').read_text().startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D171')
    assert re.findall('^## (.+)$',(src/'brief.md').read_text(),re.M)==['Verified','What it means','Open questions']
    txt=o.decode()
    for name in ['brief.md','index_line.txt','followups.json']:
        doc=(src/name).read_text(); nums=re.findall(r'[+-]?\d+(?:\.\d+)?(?:/\d+)?',doc)
        print(name,'raw numeric occurrences',len(nums),'distinct',len(set(nums)))
        bad=[]
        for j,s in enumerate(doc.splitlines(),1):
            ns=re.findall(r'[+-]?\d+(?:\.\d+)?(?:/\d+)?',s)
            if ns: print('token ledger',name,j,' '.join(ns))
            bad.extend(a for a in ns if not re.search(r'(?<![.\d])'+re.escape(a)+r'(?!\d|\.\d)',txt))
        print('not located:',bad);assert not bad

def model():
    import torch as t
    from common import load, WDIR
    assert Path(WDIR)==wdir
    m=load(threads=1)
    print('dpy: torch',t.__version__,m.embed.dtype,m.embed.device,'threads',t.get_num_threads(),'nice',os.nice(0))
    assert m.embed.dtype==t.float64 and t.get_num_threads()==1 and os.nice(0)>=15 and m.embed.device.type=='cpu'
    assert m.id['＊']==1 and len(m.vocab)==384 and m.id['相']==64
    return m,t

def pages(m,t):
    texts=[]
    with gzip.open(src/'poems.jsonl.gz','rt') as f:
        for seed,obj in enumerate(map(json.loads,f),start=S):
            assert set(obj)=={'seed','text'} and obj['seed']==seed and obj['text'][0]=='~' and len(obj['text'])==K+1
            texts.append(obj['text'])
    assert len(texts)==N
    ids=t.tensor([m.encode(x) for x in texts]); assert not (ids==1).any()
    return texts,ids

def ledger(m,t):
    with gzip.open(src/'eligibility.tsv.gz','rt') as f:
        reader=csv.reader(f,delimiter='\t');assert next(reader)==['seed','pos','cue','act','VZ','VJ','MZ','MJ']
        return t.tensor([[int(k)-S,int(p),m.id[c],*map(float,other)] for k,p,c,*other in reader],dtype=t.float64)

def sample():
    m,t=model()
    with t.inference_mode():
        texts,ids=pages(m,t); expected=ledger(m,t)
        start=time.monotonic()
        probes=[*range(0,N,N//8),N-1]
        for i in probes: assert m.generate('~',K,T,S+i)==texts[i]
        assert m.generate('~',K,T,20261227).encode()==(src/'poem.txt').read_bytes()
        print('PASS stock.generate exact seeds',[S+i for i in probes],'+ poem.txt 20261227 excluded')
        print('Fresh seeds',S,'..',S+N-1,'T',T,'K',K,'~ +',K,'draws, blocked id 1, all',N,'pages')
        # Replay every step with the actual stock generator, conditioned on the saved preceding draws.
        # No streaming reader, generation cache or D171 functions are used. The mask is causal.
        count=Counter(); tested=bad=elig=0; mindist=float('inf'); maxerr=t.zeros(5,dtype=t.float64)
        for s in range(0,N,32):
            x=ids[s:s+32,:K]; cache={}; y=m.forward(x,cache)
            a=cache['layers.1.mlp'][:,:,U]; mindist=min(mindist,float((a-C).abs().min()))
            count.update(m.decode(x[a>=C].tolist()))
            i,j=t.where(t.isin(x,t.tensor(m.encode(cues))))
            v=y[i,j].exp().scatter_add_(1,x[i],-cache['copy'][i,j])
            assert (v>0).all(); v=v.log()/T; v[:,1]=-t.inf
            y[:,:,1]=-t.inf; mix=(y/T).softmax(-1)
            e=expected[elig:elig+len(i)]; elig+=len(i)
            assert t.equal(t.stack((s+i,j,x[i,j]),1),e[:,:3].long())
            calc=t.cat((a[i,j,None],v.softmax(1)[:,m.encode(zjs)],mix[i,j][:,m.encode(zjs)]),1)
            maxerr=t.maximum(maxerr,(e[:,3:]-calc).abs().amax(0))
            for row,p in enumerate(mix):
                g=t.Generator().manual_seed(S+s+row)
                got=t.multinomial(p,1,generator=g).view(-1)
                want=ids[s+row,1:]
                if not t.equal(got,want):
                    g.manual_seed(S+s+row)
                    got=t.cat([t.multinomial(px,1,generator=g) for px in p])
                tested+=K; bad+=int((got!=want).sum())
            if (s+len(x))%4096==0:print('replay',s+len(x),'bad',bad,'elapsed',round(time.monotonic()-start,2),flush=True)
        print('Stock RNG verification',tested,'draws',bad,'mismatches. Eligibility',elig,'max abs errors (a VZ VJ MZ MJ)',maxerr.tolist())
        print('n97 >=',C,'input t=0..79, nearest distance',mindist,'tally',count,'total',count.total(),'true',count['相'],'false',count.total()-count['相'])
        assert tested==K*N and bad==0 and elig==len(expected) and maxerr.max()<1e-9 and mindist>1e-9
        assert count==Counter(相=1985,不=139,我=115,看=6,的=4,時=3,聽=3,得=2,初=2,你=1)
        for c in cues: assert count[c]==int(((expected[:,2]==m.id[c]) & (expected[:,3]>=C)).sum())
    check('REPLAY-END'); print('REPLAY PASS')

if __name__=='__main__':
    with open('output.txt','w',buffering=1) as out:
        sys.stdout=out
        try: prelim();sample()
        except BaseException:traceback.print_exc(file=out);raise
