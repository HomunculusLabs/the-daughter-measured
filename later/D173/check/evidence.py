"""D173-v. File provenance, sample integrity and full draw replay. No imports from D173."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib, re, json, datetime, os
import torch
sys.path.insert(0,str(Path('../../tools').resolve()))
from common import load, WDIR
SRC=Path('../20261227-burn-D173')
W=Path(WDIR)/'model.safetensors'
PIN='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
OUT=Path('output.txt')
ORIG=(SRC/'output.txt').read_text()
N=2048
T=80
V=384
BATCH=32
banks={'recipient':2717300000,'A':2717310000,'B':2717320000}

def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def log(*items):
    print(*items,flush=True)
    with OUT.open('a') as f:print(*items,file=f)
def clock():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')

def getmodel():
    assert digest(W)==PIN and Path.cwd().name=='20261227-burn-D173-v'
    torch.set_default_dtype(torch.float64)
    m=load(threads=1)
    assert torch.get_num_threads()==1 and os.nice(0)>=15 and m.embed.device.type=='cpu' and m.embed.dtype==torch.float64
    assert m.id['~']==0 and m.id['＊']==1 and len(m.id)==V
    log('CPU | threads',torch.get_num_threads(),'nice',os.nice(0),'torch',torch.__version__,'weights before',digest(W))
    return m

def evidence():
    log(clock(),'D173-v, same-engine preregistered check. Verifier PREREG',digest('PREREG.md'))
    assert digest('PREREG.md')=='43b5f29a8c8305f1e316d8fa88b7133edd53def4d6c1abb4a333048f79368413'
    assert digest(SRC/'output.txt')=='8af6a9d998f09b95427839679e7468063ed43be6cc6684bc04778eb98d8d1ef8'
    assert digest(SRC/'PREREG.md')=='2a123a226b7c243dacc5e87329ab2206b213dea1da545734720befe4d1ea07d6'
    for p in sorted(SRC.iterdir()):
        d=digest(p); status='review snapshot'
        if p.name not in ['brief.md','index_line.txt','followups.json','output.txt','design.py','check_receipts.py']:
            assert d in ORIG,p
            status='digest in output'
        log(p.name,d,status)
    for p in [W,W.with_name('config.json')]:
        assert ORIG.count(digest(p))>=4
        log(p.name,digest(p),'sampling/analysis gates')
    reg=(SRC/'PREREG.md').read_bytes(); sam=(SRC/'sampling.txt').read_text(); att=(SRC/'attempt1.txt').read_text()
    assert ORIG.startswith(sam) and att.startswith(sam)
    for div in (b'2026-12-27 12:57 EST:',b'### 2026-12-27 13:04 EST'):
        prefix=reg.split(div)[0].rstrip(b'\n')
        choices=[sha(prefix+b'\n'*j) for j in range(3)]
        hit=[d for d in choices if d in reg.decode()]
        assert len(hit)==1
        log('registration prefix',div.decode(),hit[0])
    assert hit[0] in sam and hit[0] in att
    assert digest(SRC/'attempt1.txt') in reg.decode()
    firstsrc=re.search('before analysis analyze.py ([0-9a-f]{64})',att)[1]
    assert firstsrc in reg.decode();log('first analyze.py digest referenced (not its text)',firstsrc)
    for fname in ('summary.py','sample.py','recipient.jsonl','A.jsonl','B.jsonl','poem.txt'):
        assert digest(SRC/fname) in att
    def aline(x):return [s for s in x.splitlines() if re.match(r'^(LEV|FLIP|COV|POINT|CI) A ',s)]
    assert aline(ORIG)==aline(att)
    log('Matching A result rows between attempts',len(aline(ORIG)))
    assert (SRC/'sampling.txt').stat().st_mtime<(SRC/'attempt1.txt').stat().st_mtime<(SRC/'PREREG.md').stat().st_mtime<(SRC/'output.txt').stat().st_mtime<(SRC/'brief.md').stat().st_mtime
    log('Timestamps consistent with described appended correction; no independent timestamp for pre-sample text.')
    brief=(SRC/'brief.md').read_text(); idx=(SRC/'index_line.txt').read_text()
    assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D173')
    assert re.findall('^## (.*)$',brief,re.M)==['Verified','What it means','Open questions'] and len(idx.splitlines())==1
    follow=json.loads((SRC/'followups.json').read_text())
    assert isinstance(follow,list) and len(follow)<=2 and all(set(x)=={'title','goal'} and all(isinstance(v,str) and v for v in x.values()) for x in follow)
    log('followups.json valid records',len(follow),'titles',[x['title'] for x in follow])
    for k,s in [('brief.md',brief),('index_line.txt',idx),('followups.json',str(follow))]:
        tokens=re.findall(r'-?\d+(?:\.\d+)?%?',s)
        missing=set(t for t in tokens if t not in ORIG)
        log(k,'number tokens',len(tokens),'missing',len(missing),sorted(missing));assert not missing
        for i,line in enumerate(s.splitlines(),1):
            vals=re.findall(r'-?\d+(?:\.\d+)?%?',line)
            if vals:log(k,i,'literal tokens:',*vals)
    log('Registered paired page approximation 80% at 99%',f'{(2.576+.842)/N**.5:.5f}', 'P(any donor, .001)',f'{1-.999**N:.5f}')

def corpus(k):
    rows=[]
    for i,line in enumerate((SRC/(k+'.jsonl')).read_text().splitlines()):
        seed,ids=json.loads(line)
        assert seed==banks[k]+i and len(ids)==T+1 and ids[0]==0 and 1 not in ids and min(ids)>=0 and max(ids)<V and all(type(z)==int for z in ids)
        rows.append(ids)
    assert len(rows)==N
    return rows

@torch.inference_mode()
def samplecheck():
    OUT.write_text('')
    evidence();m=getmodel()
    seen=set();seeds=set()
    for k,start in banks.items():
        rows=corpus(k);pages=set(map(tuple,rows));assert not seen&pages;seen.update(pages)
        assert not seeds.intersection(range(start,start+N));seeds.update(range(start,start+N))
        for i in [0,1,2,3,11,511,1024,2047]:
            assert m.generate('~',n=T,temperature=.85,seed=start+i)==m.decode(rows[i]),(k,i)
        log(k,'stock generate() first 4 and spread rows 11 511 1024 2047 exact')
        # Causal teacher forcing supplies every categorical distribution, then replay all PRNG streams.
        ids=torch.tensor(rows);n=0
        for j in range(0,N,BATCH):
            lp=m.forward(ids[j:j+BATCH,:T]);lp[:,:,1]=-torch.inf
            for u,prob in enumerate((lp/.85).softmax(-1)):
                rng=torch.Generator().manual_seed(start+j+u)
                pred=torch.cat([torch.multinomial(p,1,generator=rng) for p in prob.unbind()])
                assert pred.equal(ids[j+u,1:]),(k,j+u)
                n+=pred.numel()
        log(k,'seed range',start,start+N-1,'all',N,'poems, temperature 0.85; exact draws',n,'mismatches 0')
    log('Distinct pages',len(seen),'and seeds',len(seeds),'across recipient, A, B. Disjoint.')
    assert (SRC/'poem.txt').read_text()==m.generate('~',n=80,temperature=.85,seed=20261227)
    log('Ritual poem exact seed 20261227')
    assert digest(W)==PIN;log('weights after',digest(W),clock(),'EVIDENCE PASS')
if __name__=='__main__':samplecheck()
