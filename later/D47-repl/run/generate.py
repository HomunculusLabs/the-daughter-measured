"""Incremental double-precision sampler for fresh pairs; audited against stock.

Each query sees only keys written through its own step. Every cached key keeps
half of the previous projection; the value and copy target are NOT delayed.
"""
import sys
sys.dont_write_bytecode=True
import json, gzip, time, math
from pathlib import Path
import torch
import replay as rp
import anchor

FIRST=374700001
N=12000
BATCH=100
D=rp.DD


def norm(a):return a/torch.sqrt(a.square().mean(1,keepdim=True)+1e-6)


class Memory:
    def __init__(self,m,key,index,n,copy=False):
        self.copy=copy
        self.pos=m.W['position.'+str(index)]
        d=self.d=m.c['width']
        self.proj=torch.cat([m.W[key+'.'+h] for h in ('qk' if copy else 'qkv')]).T.contiguous()
        self.keys=torch.empty((n,rp.LENGTH,d),dtype=D)
        self.delayed=torch.zeros((n,d//2),dtype=D)
        if not copy:
            self.values=torch.empty_like(self.keys)
            self.write=m.W[key+'.o'].T
    def step(self,y,t):
        q,k,*value=(y@self.proj).split(self.d,dim=1)
        a,b=k.chunk(2,dim=1)
        self.keys[:,t,:a.size(1)]=self.delayed
        self.keys[:,t,a.size(1):]=b
        self.delayed.copy_(a)
        s=torch.bmm(self.keys[:,:t+1],q[:,:,None]).squeeze(2)/math.sqrt(self.d)+self.pos[t,:t+1]
        if self.copy:return s
        self.values[:,t]=value[0]
        context=torch.bmm(s.softmax(1)[:,None],self.values[:,:t+1]).squeeze(1)
        return context@self.write


def batched(m,seeds,noise,on,trace=False):
    n=len(seeds); W=m.W
    layers=[]
    for layer in range(m.c['layers']):
        name=f'layers.{layer}'
        layers.append(([Memory(m,f'{name}.heads.{h}',h,n) for h in range(m.c['heads'])],W[name+'.first'].T,W[name+'.second'].T))
    if on: pointer=Memory(m,'pointer',m.c['heads'],n,True)
    ids=torch.full((n,rp.LENGTH+1),m.id['~'],dtype=torch.long)
    history=[]
    for t,z in enumerate(noise.transpose(0,1)):
        y=m.embed[ids[:,t]]
        for heads,read,write in layers:
            x=norm(y)
            y=y+sum(h.step(x,t) for h in heads)
            y=y+(norm(y)@read).relu()@write
        y=norm(y)
        scores=y@m.unembed.T+W['bias'][t]
        if on:
            mixed=torch.cat([scores,pointer.step(y,t)],1).softmax(1)
            dictionary,copies=mixed.split((len(m.vocab),t+1),dim=1)
            p=dictionary.scatter_add(1,ids[:,:t+1],copies)
        else: p=scores.softmax(1)
        if trace: history.append(p)
        ids[:,t+1]=(rp.writer(p.log())/z).argmax(1)
    poems=[m.decode(seq) for seq in ids.tolist()]
    return poems,torch.stack(history,dim=1) if trace else None


def gates(m,bulk,log):
    seeds=[FIRST+i for i in (0,477,3070,7124,N-1)]
    race=rp.races(seeds,bulk)
    log('Audited fresh seeds '+str(seeds))
    for arm in rp.ARMS:
        ref=m if arm=='on' else rp.pointer_off(m)
        texts,hat=batched(m,seeds,race,arm=='on',True)
        stock=[ref.generate('~',80,temperature=.85,seed=s) for s in seeds]
        ids=torch.tensor([ref.encode(s)[:-1] for s in texts])
        target=ref.forward(ids).exp()
        tv=.5*(target-hat).abs().sum(-1).max().item()
        log(f'{arm} incremental vs generate: {sum(a==b for a,b in zip(texts,stock))}/5 identical poems; max TV over 400 raw probability vectors {tv:.5g}')
        assert stock==texts and tv<1e-10


def ensure_anchor():
    if not Path('anchored.json').exists():anchor.main()
    proof=json.loads(Path('anchored.json').read_text());old=json.loads(Path('replayed.json').read_text())
    assert proof['code']==anchor.hashinfo() and old['reg']==rp.manifest()
    assert 'ANCHOR PASS' in proof['lines'][-1]
    return proof['lines'],old['bulk']


def chk():
    return {p:rp.digest(p) for p in ('generate.py','anchored.json','replay.py','PREREG.md')}

@torch.inference_mode()
def main():
    _,bulk=ensure_anchor()
    t0=time.monotonic()
    frozen=chk();lines=[]
    def log(s):
        lines.append(s);print(s,flush=True)
        with open('generation.log','a',encoding='utf8') as f:f.write(s+'\n')
    Path('generation.log').write_text('')
    log(f'Phase 2 fresh seeds {FIRST}..{FIRST+N-1} | {N} paired prompts (on + off), ~ + 80, T=0.85, id 1 masked')
    log('before generation weights '+rp.gate()['weights'])
    m=rp.load(threads=1);gates(m,bulk,log)
    assert N%BATCH==0
    with gzip.open('fresh-on.jsonl.gz','wt',encoding='utf-8',compresslevel=5) as a, gzip.open('fresh-off.jsonl.gz','wt',encoding='utf-8',compresslevel=5) as b:
        for offset in range(0,N,BATCH):
            seeds=range(FIRST+offset,FIRST+offset+BATCH)
            noise=rp.races(seeds,bulk)
            for on,out in ((True,a),(False,b)):
                texts,_=batched(m,seeds,noise,on)
                out.writelines(json.dumps(t,ensure_ascii=False)+'\n' for t in texts)
            if (offset+BATCH)%1000==0 or offset==0:
                log(f'generated {offset+BATCH} pairs, elapsed {time.monotonic()-t0:.2f} s')
    hashes={arm:rp.digest(f'fresh-{arm}.jsonl.gz') for arm in rp.ARMS}
    log('fresh gz sha256 '+str(hashes))
    log('after generation weights '+rp.gate()['weights'])
    assert chk()==frozen
    Path('generated.json').write_text(json.dumps(dict(hashes=hashes,code=frozen,lines=lines),ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':main()
