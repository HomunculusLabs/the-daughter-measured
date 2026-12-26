"""Read the archived paths with the unmodified stock forward. No worker code used."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import gzip, hashlib, math, os, datetime
import torch
sys.path.insert(0,str(Path('../../tools').resolve()))
import common
OUT=Path('stock.log')
SRC=Path('../20261225-burn-D27-repl')
OLD=Path('../20261224-wave4-D27')
W=Path(common.WDIR)/'model.safetensors'
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
now=lambda:datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def note(*s):
    print(*s,flush=True)
    with OUT.open('a') as f: print(*s,file=f)
def verify_pin():
    note(now(),'stock sha256',sha(W),'verifier prereg',sha(Path('PREREG.md')))
    assert sha(W)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    assert sha(Path('PREREG.md'))=='b65f294ea096625eb46a07451439f721b5f9c90a4b8e59efacddf06c8a3a1d6f'
verify_pin()
torch.set_default_dtype(torch.float64)
m=common.load(threads=1)
note('stock reader',sha(Path(common.ROOT)/'daughter.py'),'torch',torch.__version__,'threads',torch.get_num_threads(),'nice',os.nice(0))
mark,dot,you,love,nl,space=m.encode('~。你愛\n ')
targets=[mark,dot,you,love,nl,space]
assert mark==0 and not 1 in targets
T=80
N=5000
# Capture the input to the pointer and the unsummed stock score matrix.
observe={}
base_scores=m._scores
def tap(x,name,ix):
    z=base_scores(x,name,ix)
    if name=='pointer':
        observe['h']=x; observe['z']=z
    return z
m._scores=tap

def read(x):
    cache={}
    on=m.forward(x,cache)
    h,z=observe['h'],observe['z']
    vocab=h@m.unembed.T+m.W['bias'][:x.shape[1]]
    copies=cache['copy']
    def temper(z):
        a=z/0.85; a[...,1]=-torch.inf
        return a.softmax(-1)
    return temper(on),temper(vocab),copies,vocab,z,h

def check_sample(ids,a,b,which,indices,first):
    if not len(indices): return 0
    if which in ('free','held'):
        # A two-part distribution expressed via rescaling of non-stanza ids.
        marks,words=(b,a) if which=='free' else (a,b)
        v=words*((1-marks[:,:,:1])/(1-words[:,:,:1])); v[:,:,0]=marks[:,:,0]
    else: v=a if which=='on' else b
    for local,index in enumerate(indices):
        rng=torch.Generator().manual_seed(first+index)
        draws=torch.stack([torch.multinomial(p,1,generator=rng) for p in v[local]]).flatten()
        assert torch.equal(draws,ids[local,1:]),(first,index,which)
    return len(indices)*T

def get_ids(prefix,mode):
    f=SRC/f'{prefix}-{mode}.pt'
    assert sha(f) in (SRC/'output.txt').read_text()
    stored=torch.load(f,map_location='cpu',weights_only=True)
    ids=stored['ids']
    if prefix=='old':
        # Build from original candidate paths, not from the replication's tensor.
        with gzip.open(OLD/f'corpus-{mode}.txt.gz','rt',encoding='utf8') as inp:
            seq=[m.encode(s.rstrip('\n').replace('⏎','\n')) for s in inp]
        ids=torch.tensor(seq); assert torch.equal(ids,stored['ids'])
    assert tuple(ids.shape)==(N,T+1) and not (ids==1).any() and not ids[:,0].any()
    return ids,stored

def clocks(ids):
    d=torch.zeros_like(ids)
    for t in range(1,ids.shape[1]): d[:,t]=(d[:,t-1]+1)*(ids[:,t]!=mark)
    return d

def edit(ids,d,seed):
    # Use token lists, not decoded text substitutions.
    rng=torch.Generator().manual_seed(seed)
    row=[]; mutated=[]
    for i,y in enumerate(ids.tolist()):
        possible=torch.where((ids[i,:T]==dot)&(d[i,:T]>=41))[0]
        if possible.numel()==0: continue
        t=int(possible[torch.randint(len(possible),(1,),generator=rng)])
        start=t-int(d[i,t]); hist=y[:start+1]; j=start+1; count=0; ok=True
        while j<t:
            hist.append(y[j]); j+=1
            if hist[-1]==dot:
                while j<t and y[j] in (space,nl): j+=1
                if y[j]==dot:
                    ok=False; break
                count+=1; hist.append(-1)
        if ok and count:
            row.append(i)
            for token in (mark,nl):
                mutated.append(torch.tensor([k if k>=0 else token for k in hist]+[dot]))
    assert max(map(len,mutated))<=128
    mu=[]
    for l in range(0,len(mutated),32):
        seqs=mutated[l:l+32]; sub=torch.nn.utils.rnn.pad_sequence(seqs,batch_first=True,padding_value=love)
        a,b,*rest=read(sub)
        j=torch.arange(len(seqs)); t=torch.tensor([len(x)-1 for x in seqs])
        mu.append((a[j,t]-b[j,t])[:,[mark,nl]])
    paired=torch.cat(mu).view(-1,2,2)
    note('edits selection seed',seed,'pairs',len(row),'ON minus OFF pp (rows tilde/newline, columns tilde/newline)',(100*paired.mean(0)).tolist())
    return torch.tensor(row),paired

@torch.inference_mode()
def run(prefix,first,edit_seed):
    allids={}; total=0
    for mode in ('on','off','free','held'):
        ids,stored=get_ids(prefix,mode); allids[mode]=ids
        d=clocks(ids); n=0; dif=0.; packs={}
        def push(s,t): packs.setdefault(s,[]).append(t.clone())
        # Check an independent systematic sample: indices 17,54,... . No selection on results.
        sample=torch.arange(17,N,37)
        check=ids[sample]
        for l in range(0,len(sample),32):
            r=check[l:l+32]; a,b,*_=read(r[:,:T]); n+=check_sample(r,a,b,mode,sample[l:l+32].tolist(),first)
        note(now(),prefix,mode,'draws rechecked',n,'mismatches 0','source paths',len(ids),'seed range',first,first+N-1)
        total+=n
        if mode in ('free','held'): continue
        for l in range(0,N,32):
            x=ids[l:l+32,:T]; a,b,cp,logits,z,h=read(x)
            p=torch.stack([a[...,targets],b[...,targets]],dim=2)
            dif=max(dif,float((p-stored['pred'][l:l+len(x)]).abs().max()))
            push('p',p)
            if mode=='on':
                period=x==dot; late=period&(d[l:l+len(x),:T]>=41)
                push('cp',cp[period]); push('pooled',cp.sum((1,2)));push('markmass',torch.bmm(cp,(x==mark).double().unsqueeze(2)).sum((1,2)))
                push('z',z[late]);push('v',logits[late])
                if prefix=='new':
                    # Projection of the FINAL normalized representation to key/query halves.
                    q=h[late]@m.W['pointer.q'].T
                    k=h@m.W['pointer.k'].T
                    push('q',q); push('k',k[late.nonzero()[:,0]])
            if (l//32+1)%50==0: note(now(),prefix,mode,'stock paths processed',l+len(x))
        w={k:torch.cat(v) for k,v in packs.items()}
        if mode=='on':
            dif=max(dif,float((w['cp']-stored['pointers']).abs().max()))
            ii,tt=torch.where((ids[:,:T]==dot)&(d[:,:T]>=41))
            combined=torch.cat([w['v'],w['z']],1).softmax(1)
            dif=max(dif,float((combined[:,:384]-stored['base']).abs().max()))
            if prefix=='new':
                raw=torch.bmm(w['k'][:,:,:64],w['q'][:,:64,None]).squeeze(2)/math.sqrt(128.)
                delayed=torch.nn.functional.pad(raw[:,:-1],(1,0)).masked_fill(torch.arange(T)>tt[:,None],0.)
                dif=max(dif,float((delayed-stored['cues']).abs().max()))
            note('late queries',len(ii),'stock mean A B %', (100*w['p'][ii,tt,:,0].mean(0)).tolist())
            w['row'],w['edits']=edit(ids,d,edit_seed)
        else:
            ii,tt=torch.where((ids[:,:T]==dot)&(d[:,:T]>=41))
            note('late queries',len(ii),'stock mean C D %',(100*w['p'][ii,tt,:,0].mean(0)).tolist())
        note(now(),prefix,mode,'all stored readout comparisons max error',dif)
        assert dif<1e-9
        w['ids']=ids; w['d']=d
        torch.save(w,f'{prefix}-{mode}-stock.pt')
        del stored,w,packs
    torch.save(allids,prefix+'-paths.pt')
    note(now(),prefix,'total sampled draws verified',total,'of',len(allids)*N*T)
    verify_pin()

run('new',322792001,322792011)
run('old',2700001,20261226)
assert (SRC/'poem.txt').read_text()==m.generate('~',80,temperature=.85,seed=20261225)+'\n'
note(now(),'stock checks complete; ritual matches 20261225')
verify_pin()
