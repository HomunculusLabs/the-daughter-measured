"""D84-v stage I. dpy intake.py; no code imported from the worker."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import os, csv, json, gzip, hashlib, re, collections, itertools, datetime, time
import torch
wd=Path(__file__).resolve().parent
assert wd==Path.cwd() and wd.name=='20261225-burn-D84-v'
sys.path.insert(0,str(wd.parents[1]))
from tools.common import load, WDIR
out=wd/'output.txt'; src=wd.parent/'20261225-burn-D84'; d47=wd.parent/'20261224-wave6-D47'
modelFile=Path(WDIR)/'model.safetensors'
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
sha=lambda x:hashlib.sha256(x).hexdigest()
def checksum(f):return sha(f.read_bytes())
def record(*x):
    with out.open('a',encoding='utf8') as f: print(*x,file=f)
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def weightcheck(tag):
    h=checksum(modelFile);record(now(),tag,'weight SHA256',h);assert h==expected

def receipts():
    record(now(),'D84-v verifier prereg sha256',checksum(wd/'PREREG.md'),'intake.py',checksum(wd/'intake.py'))
    o=(src/'output.txt').read_text(); lines=['']+o.splitlines()
    reg=(src/'PREREG.md').read_bytes(); main=reg.partition(b'\n## Dated notes')[0]
    record('D84 frozen core',sha(main),'with dated supplement',sha(reg));assert sha(main) in lines[2] and sha(reg) in lines[576]
    assert sha(main) in reg.decode() and sha(main)=='a26fad15dc50c2d53b5fda56c9d040af0fdc17e3c0425e9f60c4c89262bd814d'
    for name in ['PREREG.md','analyze.py','paths.py','crosscheck.py','verify.py','poems-D84.jsonl.gz','neurons.tsv','primary-sites.tsv','natural-sites.tsv','poem.txt','output.txt','brief.md','index_line.txt']:
        p=src/name;h=checksum(p);record('D84',name,h,'mtime',datetime.datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat())
        if name in ('analyze.py','paths.py','PREREG.md','poem.txt'): assert h in o
    assert checksum(Path(WDIR).parents[1]/'daughter.py') in o and checksum(d47/'poems-fresh-on.jsonl.gz') in o
    assert sha(gzip.decompress((src/'poems-D84.jsonl.gz').read_bytes())) in lines[21]
    assert (src/'neurons.tsv').read_text() in o and 'FAILED' not in o and all('PASS' in x for x in lines if x.startswith('GATE '))
    # Explicit mapping to relevant rows only, not unrelated substring hits.
    refs={2:[1],4:[1],6:[73,96,209],10:[203],14:[1,14,16,19,22,29],16:[1,31,36,42],17:[31],
        25:[73],26:[74],27:[75],28:[76],29:[90],30:[94],32:[48,73,80,84,114,201],
        34:[94,*range(96,105),111,129,204,*range(209,217)],36:[23,51,60,61,67,68,200],
        40:[132,145,469,472,513,534],41:[76,135,165,178,180,181,182],42:[33,34,35,43,45],
        44:[],46:[584,586,589,599,600,593,601,612,619,627],48:[590,616],50:[3,10,20,572,640],58:[181,184]}
    rx=re.compile(r'D\d+|L\d+[Hn]\d+|[+\-]?\d+\.\d+(?:e[+\-]?\d+)?%?|\d+/\d+|\d+%?')
    for file,table in [('brief.md',refs),('index_line.txt',{1:[1,22,31,73,84,94,96,129,203]})]:
        text=(src/file).read_text();n=0
        for j,s in enumerate(text.splitlines(),1):
            nums=rx.findall(s)
            if not nums:continue
            pool='\n'.join(lines[k] for k in table[j]);miss=[v for v in nums if v not in pool and not (v.startswith('+') and re.search(r'(?<![-.\d])'+re.escape(v[1:]),pool))]
            record('D84',file,j,'claims',' '.join(nums),'-> D84 output rows',table[j],'missing',miss)
            assert not miss,(j,miss);n+=len(nums)
        record(file,'all numeric tokens covered',n)
    record('D84 source code crosswalk: anchor/site selection analyze.py:93-119,303-311,464-484; stock/weight checks 288-301,459-492; probabilities 164-193; patch ops 195-251; games 253-285; discovery, controls 313-353; seeds, stats, bets 355-457; exploratory paths.py:16-79; gate crosscheck.py:53-109.')
    record('Selected original output lines for claims and gates, NOT verifier recomputation:')
    for k in sorted(set(itertools.chain.from_iterable(refs.values()))|{2,3,4,5,6,7,9,11,12,15,17,18,23,26,198,199,200,201,202,572,575,576,583,638,640}):record('source',k,lines[k])
    record('END ORIGINAL EXCERPTS')

def readpoems(p):
    with gzip.open(p,'rt',encoding='utf8') as f: z=list(map(json.loads,f))
    assert all(len(t)==81 and t.startswith('~') and '＊' not in t for t in z)
    return z

def corpus():return readpoems(d47/'poems-fresh-on.jsonl.gz'),readpoems(src/'poems-D84.jsonl.gz')
def table(name):
    with (src/(name+'.tsv')).open(encoding='utf8') as f:return list(csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE))
NON='~＊。，？！\n '
img='月花春青日白風天輕晚夜枝雨落冬梨秋葉水雪光紅流朵吹雲空星霜舟冷山飛寒夏塵依荷桃香淚蝶漢潮樹煙草木橋江滴'
def build(poems,seed):
    # Direct boundary criteria rather than running a clause counter.
    g=torch.Generator().manual_seed(seed)
    for mode,mark in enumerate(['。','。~']):
        sites=[];matcher=re.compile(mark+'(?=[^'+re.escape(NON)+'])')
        for i,t in enumerate(poems):
            for hit in matcher.finditer(t):
                stop=hit.start()+1; prefix=t[:stop]
                if not mode and not set(prefix.rsplit('~',1)[1]).difference(NON):continue
                sites.append((i,prefix,(hit.end()-1)//10))
        noise=torch.rand(len(sites),dtype=torch.float64,generator=g)
        ranked=sorted(range(len(sites)),key=lambda j:sites[j][0]+noise[j].item())
        yield [sites[next(js)] for _,js in itertools.groupby(ranked,key=lambda j:sites[j][0])]
def lists(old,fresh):
    a,b=build(old,20261224+50);i,n=build(fresh,84047)
    seen={v for _,v,_ in a[:512]};p=[r for r in i if r[1] not in seen]
    return a,b,i,p,n

def data_checks(m):
    old,fresh=corpus();assert len(old)==10000 and len(fresh)==2048
    a,b,i,p,n=lists(old,fresh)
    record('Independent boundary draw; D47',len(a),len(b),'D84 before',len(i),'excluded',len(i)-len(p),'primary',len(p),'distinct prefixes',len(set(v for _,v,_ in p)),'natural',len(n))
    assert (len(a),len(b),len(i),len(p),len(n))==(9592,8914,1964,1959,1840)
    assert not set(old).intersection(fresh)
    for arm,seq in [('primary',p),('natural',n)]:
        rows=table(arm+'-sites');assert [(int(r['seed'])-84026001,json.loads(r['prefix_json']),int(r['position_bin'])) for r in rows]==seq
        assert all(int(r['prefix_length'])==len(x) for r,(_,x,_) in zip(rows,seq));assert len(set(r['seed'] for r in rows))==len(rows)
    record('Both saved site ledgers match independently sampled poem, text, length and bin in order; no identical poems between corpora. Overlap of primary and natural seeds:',len({x[0] for x in p}&{x[0] for x in n}))
    checks=sorted({0,6,128,511,1023,2047,*range(51,2048,151)})
    for k in checks:assert fresh[k]==m.generate('~',80,temperature=.85,seed=84026001+k)
    assert m.generate('~',80,temperature=.85,seed=20261225)+'\n'==(src/'poem.txt').read_text()
    record('Stock generation checks including original 6/6 and seed 20261225 ritual PASS, fresh offsets',checks)
    return a,b,p,n

def boot(X,seed,draws=2000):
    n=len(X);g=torch.Generator().manual_seed(seed);parts=[]
    for k in range(0,draws,32):
        ids=torch.randint(n,(min(32,draws-k),n),generator=g)
        parts.append(X[ids].mean(dim=1))
    return torch.cat([X.mean(0,keepdim=True)]+parts)
def ci(x):
    low,high=torch.quantile(x[1:],torch.tensor([.025,.975],dtype=torch.float64)).tolist()
    return f'{float(x[0]):.3f} [{low:.3f}, {high:.3f}]'
def resample():
    raw=table('primary-sites');col=lambda key:torch.tensor([float(r[key]) for r in raw],dtype=torch.float64)
    hnames=['L0H0','L0H1','L1H0','L1H1'];score=lambda s:(col(s+'_loss')+col(s+'_rescue'))/2
    X=torch.stack([col(n+'_image') for n in 'TCA']+[col('last_input'),score('top8'),col('T_off-image')-col('C_off-image')]+[score(k) for k in hnames],1)
    for seed,draws in [(84098,2000),(473661,10000)]:
        t,c,a,inp,grp,off,*heads=boot(X,seed,draws).T
        delta=t-c;stats=[t/a,100*delta,inp/delta,grp/delta,off/delta]+[v/delta for v in heads]
        rec=[ci(f) for f in stats]
        record('rebootstrap ledger',seed,draws,'T/A; T-C pp; residual; top8; pointer-off retained; four signed heads in order',*rec)
        if seed==84098:
            relevant=(src/'output.txt').read_text().splitlines()
            for got,ix in zip(rec,[42,31,60,94,43,73,74,75,76]):assert got in relevant[ix-1],(got,ix)
        else:
            dist=stats[5];record('Alternate uncertainty: head fraction mean %.8f paired bootstrap SE %.8f; half contained:'%(dist[0],dist[1:].std()),float(dist[1:].quantile(.025))<.5<float(dist[1:].quantile(.975)))
    # Secondary sensitivity: keep one of each distinct primary prefix rather than one per seed.
    sub=X[sorted({r['prefix_json']:i for i,r in enumerate(raw)}.values())].mean(dim=0)
    record('distinct-prefix reweighting point check T/A %.6f T-C pp %.6f L0H0 fraction %.6f top8 fraction %.6f'%(sub[0]/sub[2],100*(sub[0]-sub[1]),sub[6]/(sub[0]-sub[1]),sub[4]/(sub[0]-sub[1])))

def anchor(m,a,b):
    # Stock full forward only. Conditional by restricting logits before softmax.
    I=torch.tensor([ch in img for ch in m.vocab]);skip=torch.tensor([ch in NON for ch in m.vocab]);assert int(I.sum())==51 and int(skip.sum())==8
    freq=torch.bincount(torch.tensor([x[2] for x in b])).double()/len(b)
    batches=collections.defaultdict(list)
    for _,s,k in a:batches[len(s)].append((s,k))
    bybin=torch.zeros(8,3,dtype=torch.float64)
    for n in sorted(batches):
        for st in range(0,len(batches[n]),48):
            ss=[s for s,k in batches[n][st:st+48]]
            # A is the penultimate prediction in a T forward. No causal access to the future.
            base=torch.tensor([m.encode(s+'~') for s in ss]);ref=base.clone();ref[:,-1]=m.id['。']
            u=m.forward(base)[:,-2:]; v=m.forward(ref)[:,-1:]
            q=torch.cat([u,v],1).masked_fill(skip,-torch.inf).div(.85).softmax(-1)
            bybin[(n-1)//10]+=q[:,:,I].sum((0,2))
    ans=freq@(bybin/torch.bincount(torch.tensor([x[2] for x in a]))[:,None]);answer=' '.join(f'{100*z:.1f}%' for z in ans)
    record('D47 E2/E5 stock forward at drawn sites, place-standardized A T C',answer,'precise',ans.tolist());assert answer=='8.5% 19.0% 8.0%'

if __name__=='__main__':
    torch.set_grad_enabled(False);receipts();weightcheck('before intake')
    m=load(threads=1); assert m.embed.dtype==torch.float64 and torch.get_num_threads()==1
    data=data_checks(m);resample();record(now(),'Running D47 stock anchor');anchor(m,*data[:2]);weightcheck('after intake');record('STAGE I COMPLETE');print('Stage I PASS',now())
