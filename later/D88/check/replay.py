"""D88-v: stock teacher forcing of ALL proposed paths; no producer imports.
Run here with dispatcher/dpy replay.py
Outputs replay.log + scored.jsonl (reconstructed edges, stock log scores).
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from collections import defaultdict, Counter
import hashlib, json, time, math
home = Path.cwd()
assert home.name == '20261225-burn-D88-v'
src = home.with_name('20261225-burn-D88')
sys.path.insert(0, str(home.parents[1] / 'tools'))
from common import load, WDIR
import torch

expected = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
files = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in src.iterdir() if p.is_file()}
output = (src/'output.txt').read_text()
start=time.monotonic()
logfile = open('replay.log','w')
def log(*words):
    print(*words, file=logfile, flush=True)
    print(f'[{time.monotonic()-start:.1f}s]',*words,flush=True)
def weightcheck(label):
    actual=hashlib.sha256((Path(WDIR)/'model.safetensors').read_bytes()).hexdigest()
    log('weights',label,actual)
    assert actual==expected and output.count(actual)==2

def proposals(name):
    with (src/name).open() as fi:
        for line in fi: yield json.loads(line)

arms = [('raw',.05,8),('marked',.05,8),('raw',.10,4),('raw',.85,1)]

@torch.inference_mode()
def run():
    log('D88-v model check | independent stock causal replay, no incremental decoder or reused CDFs')
    weightcheck('before')
    Path('source_initial.json').write_text(json.dumps(files,indent=2,sort_keys=True)+'\n')
    m=load(threads=1)
    assert torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==torch.float64
    log('torch',torch.__version__,'threads',torch.get_num_threads(),'device',m.embed.device,'dtype',m.embed.dtype)
    alphabet=m.vocab
    N=len(alphabet)
    assert alphabet==json.loads((src/'alphabet.json').read_text()) and N==384 and len(set(alphabet))==N
    assert alphabet[1]=='＊' and all(m.encode(c)==[i] and len(c)==1 and m.decode([i])==c for i,c in enumerate(alphabet))
    period=m.c['period']; stride=period//2
    log('Vocab',N,'unique single tokens incl ＊; id 1 masked post-mixing. Period',period,'stride',stride)
    assert (period,stride)==(128,64)
    # Ask stock _push which full windows end in the 257-step document.
    w=[]; bounds=[]; states=[]
    for index in range(257):
        w=m._push(w,index)
        if len(w)==period: bounds.append((w[0],w[-1]+2))
        if index>=period and len(w)==stride+1: states.append((index+1,w[0],w[-1]+1))
    log('Stock _push 0-based half-open context+last choice slices',bounds,'slide states (length, start, stop)',states)
    assert bounds==[(0,129),(64,193),(128,257)] and [a for a,b,c in states]==[129,193,257]
    # Group identical *conditioning* 128-token sequences only. All related proposals,
    # including the possibly distinct token 129, must be checked individually.
    E={}; tasks=defaultdict(list)
    for e in proposals('edges.jsonl'):
        s,y=e['state'],e['out']; L=len(s)
        assert s not in E and L in (1,2,65) and len(s+y)==129 and set(s+y)<=set(alphabet) and '＊' not in y
        E[s]=e
        tasks[(s+y)[:-1]].append((L,0.,None,y[-1]))
    assert set(s for s in E if len(s)<65)==set(alphabet)|{'~'+c for c in alphabet}
    log('Greedy edges including prompts',len(E),'by context size',sorted(Counter(map(len,E)).items()))
    data={}
    for r in proposals('samples.jsonl'):
        k=r['form'],r['temp'],r['rep'],r['id']
        assert k not in data
        data[k]=r['seed'],r['text']
    direct=[]; total=Counter(); max_requested=0
    for arm,(form,T,reps) in enumerate(arms):
        d=1+int(form=='marked')
        for rep in range(reps):
            seed=20261225+1000*arm+rep
            tape=torch.rand((N,257-d), dtype=torch.float64,generator=torch.Generator(device='cpu').manual_seed(seed))
            for i,c in enumerate(alphabet):
                actual_seed,text=data.pop((form,T,rep,i))
                assert seed==actual_seed and len(text)==257 and text[:d]==('~'*(d-1)+c) and '＊' not in text[d:] and set(text)<=set(alphabet)
                if rep==0 and c in '貓': direct.append((text[:d],T,tape[i],text))
                covered=[]
                for start,stop in bounds:
                    L=d if not start else stride+1
                    which=slice(start+L-d,stop-d)
                    row=tape[i,which]
                    assert len(row)==129-L
                    covered.extend(range(which.start,which.stop))
                    tasks[text[start:stop-1]].append((L,T,row,text[stop-1]))
                    total[form,T]+=len(row)
                assert covered==list(range(257-d))
            max_requested+=N
    assert not data
    log('All sampled paths',max_requested,'draws by arm',dict(total),'total',sum(total.values()),'distinct forced input blocks across all temperatures',len(tasks))
    # Stock predictions only. Causal masking makes this a check of every individual
    # prefix, not a check of the final prediction only. Manually normalized exponentials,
    # cumulative sums and search by inequalities instead of producer searchsorted.
    check_score={}; maxgaperr=0.; maxscoreerr=0.; mingap=math.inf; mindraw=math.inf
    count=Counter(); chunks=list(tasks); strideB=16
    for off in range(0,len(chunks),strideB):
        batch=chunks[off:off+strideB]
        X=torch.tensor([m.encode(s) for s in batch],dtype=torch.long)
        lp=m.forward(X)
        assert torch.isfinite(lp).all()
        lp[:,:,1]=-torch.inf
        for s,x,z in zip(batch,X,lp):
            # Independent normalizer for D and the uniform replay. Z rows
            # correspond to predictions of tokens at absolute offsets 1..128.
            greedy=z.argmax(dim=1); peak=z[torch.arange(period),greedy]
            offset_z=z-peak[:,None]
            needed={T for L,T,_,_ in tasks[s]}
            probs={}
            for T in (needed-{0.})|({.05,.10} if 0. in needed else set()):
                p=torch.exp(offset_z/T)
                p/=p.sum(dim=1,keepdim=True)
                probs[T]=p
            F={T:p.cumsum(dim=1) for T,p in probs.items() if T in needed}
            for a in F.values(): a[:,-1]=1.
            for L,T,u,last in tasks[s]:
                tgt=torch.cat((x[L:],torch.tensor([m.id[last]])))
                j=torch.arange(L-1,period)
                count[T]+=len(j)
                assert 1 not in tgt
                if T:
                    ceil=F[T][j,tgt]
                    floor=torch.where(tgt>0,F[T][j,tgt-1],0.)
                    assert torch.all((u>=floor)&(u<ceil)),(s,L,T,last)
                    mindraw=min(mindraw,float((ceil-u).min()),float((u-floor).min()))
                else:
                    assert torch.equal(tgt,greedy[j]), (s,L,last)
                    source=s[:L]; rec=E[source]
                    y=m.decode(greedy[j].tolist())
                    assert y==rec['out'] and source not in check_score
                    # Exclude best; gap to strongest remaining token.
                    zz=offset_z[j].clone(); zz[torch.arange(len(j)),tgt]=-torch.inf
                    gap=-float(zz.max()); mingap=min(mingap,gap)
                    maxgaperr=max(maxgaperr,abs(gap-rec['min_gap']))
                    score={'state':source,'out':y}
                    for temp,tag in [(.05,'lp05'),(.10,'lp10')]:
                        # Product from independently normalized selected probabilities (not hazard sums)
                        ll=math.fsum(probs[temp][j,tgt].log().tolist())
                        maxscoreerr=max(maxscoreerr,abs(ll-rec[tag])); score[tag]=ll
                    check_score[source]=score
        if off%1024==0: print('blocks',off+len(batch),'of',len(chunks),flush=True)
    assert set(check_score)==set(E)
    assert count[0]==sum(len(e['out']) for e in E.values()) and sum(count.values())-count[0]==sum(total.values())
    log('Stock teacher-forcing PASS: T=0 masked argmax decisions',count[0],'minimum top-two gap',format(mingap,'.10g'),'max abs gap error',maxgaperr)
    log('T=0.05/0.10 all edge log scores: max absolute error',maxscoreerr)
    log('All nonzero T uniform draws inside independently calculated CDF bins, minimum boundary distance',mindraw,'checks by T',dict(count))
    assert mingap>0 and maxgaperr<1e-10 and maxscoreerr<1e-10 and mindraw>0
    with open('scored.jsonl','w') as f:
        for s in check_score.values(): print(json.dumps(s,ensure_ascii=False),file=f)
    # A second, literal greedy/sampling loop, no teacher force. Include prolonged false loop.
    for prompt,limit in [('愛',449),('~喚',833),('＊',257),('~春',257),('思',449)]:
        text=prompt+check_score[prompt]['out']
        while len(text)<limit: text+=check_score[text[-65:]]['out']
        direct.append((prompt,0.,None,text[:limit]))
    for prompt,T,tape,target in direct:
        seq=m.encode(prompt)
        window=[]
        for tok in seq: window=m._push(window,tok)
        while len(seq)<len(target):
            z=m.forward(torch.tensor([window]))[0,-1]
            z[1]=-torch.inf
            if T:
                v=tape[len(seq)-len(prompt)]
                nxt=int(((z/T).softmax(-1).cumsum(-1)<=v).sum())
            else: nxt=int(z.argmax())
            seq.append(nxt); window=m._push(window,nxt)
        assert m.decode(seq)==target
        log('Direct free-running stock _push/forward PASS',prompt,format(T,'.2f'),'total length',len(target),'prefix',repr(target[:20]))
    ritual=m.generate('~',80,temperature=.85,seed=20261225)
    assert ritual+'\n'==(src/'poem.txt').read_text()
    log('Poem matches stock generate seed 20261225')
    weightcheck('after')
    log('REPLAY PASS')

if __name__=='__main__': run()
