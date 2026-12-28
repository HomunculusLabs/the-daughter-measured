"""D147 stock bank. Run via dpy sampling.py, then dpy analyze.py (or analyze.py alone)."""
import sys
sys.dont_write_bytecode=True
import warnings
warnings.filterwarnings('ignore',message='Failed to initialize NumPy')
from pathlib import Path
import time, os, hashlib, math, contextlib, traceback
ROOT=Path(__file__).resolve().parent
assert ROOT==Path.cwd()
sys.path.insert(0,str(ROOT.parents[1]))
from tools.common import load, WDIR, Daughter
import torch as t

t.set_num_threads(1)
t.set_default_dtype(t.float64)
t.set_grad_enabled(False)
WEIGHT=Path(WDIR)/'model.safetensors'
SHA='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
T=.85
FIRST,RESERVE,N,L=147270001,1024,10240,80
TARGET='次片句遍個'
FILE=ROOT/'fresh.txt'
REG=ROOT/'PREREG.md'
HEAD=[f'layers.{i}.heads.{h}' for i in range(2) for h in range(2)]+['pointer']

def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def rng(seed):return t.Generator().manual_seed(seed)
def check(name,result,*extra):
    print('CHECK',name,'PASS' if result else 'FAIL',*extra,flush=True)
    if not result: raise AssertionError(name)

def start():
    check('weight SHA256 before',sha(WEIGHT)==SHA,sha(WEIGHT))
    print('PREREG.md sha256',sha(REG))
    model=load(threads=1)
    check('configuration',model.embed.dtype==t.float64 and model.embed.device.type=='cpu' and t.get_num_threads()==1 and os.nice(0)>=15 and model.id['~']==0 and model.id['＊']==1,'CPU float64 threads',t.get_num_threads(),'nice',os.nice(0),'torch',t.__version__)
    return model

def end(m,prior):
    another=load(threads=1)
    check('reload',all(t.equal(m.W[key],val) for key,val in another.W.items()) and t.equal(m.embed,another.embed) and t.equal(m.unembed,another.unembed),'all tensors and cached projections unchanged')
    check('weight SHA256 after',sha(WEIGHT)==SHA,sha(WEIGHT))
    check('PREREG unchanged',sha(REG)==prior,sha(REG))

def rms(x):return x/(x.square().mean(-1,keepdim=True)+1e-6).sqrt()

def generate(m,seed0,b=256):
    # Incremental KV cache as in D97/D97-v: key[0:64] goes one place to the right.
    seq=t.zeros((b,L+1),dtype=t.long)
    stream=[rng(n) for n in range(seed0,seed0+b)]
    w=m.W
    keys=t.zeros(5,b,L+1,128); vals=t.empty(4,b,L,128)
    proj=[t.cat([w[n+'.'+p] for p in ('qkv' if n!='pointer' else 'qk')],0).T.contiguous() for n in HEAD]
    def attend(h,n,pos):
        q,k,*v=(h@proj[n]).split(128,-1)
        keys[n,:,i+1,:64]=k[:,:64];keys[n,:,i,64:]=k[:,64:]
        logits=(keys[n,:,:i+1]@q.unsqueeze(2)).squeeze(2)/math.sqrt(128)+w['position.'+str(pos)][i,:i+1]
        if n==4:return logits
        vals[n,:,i]=v[0]
        return (logits.softmax(-1).unsqueeze(1)@vals[n,:,:i+1]).squeeze(1)@w[HEAD[n]+'.o'].T
    for i in range(L):
        x=m.embed[seq[:,i]]
        for l in range(2):
            h=rms(x)
            x=x+(attend(h,2*l,0)+attend(h,2*l+1,1))
            x=x+(rms(x)@w[f'layers.{l}.first'].T).relu()@w[f'layers.{l}.second'].T
        h=rms(x)
        z=h@m.unembed.T+w['bias'][i]
        joint=t.cat([z,attend(h,4,2)],1).softmax(1)
        p=joint[:,:384].scatter_add(1,seq[:,:i+1],joint[:,384:]);p[:,1]=0.
        a=(p.log()/T).softmax(1)
        seq[:,i+1]=t.cat([t.multinomial(row,1,generator=g) for row,g in zip(a,stream)])
    return seq

def readbank(m):
    words=FILE.read_text().split('\n')
    assert not words[-1]
    bank=t.tensor([m.encode(row.replace('⏎','\n')) for row in words[:-1]])
    assert bank.shape[1]==L+1 and (bank[:,0]==0).all() and not (bank==1).any()
    return bank

def create():
    with open('sampling.log','w',encoding='utf8',buffering=1) as log,contextlib.redirect_stdout(log):
        print('D147 Daughter EIM-1 2026-12-27 generation, sampling.py sha256',sha(__file__))
        prior=sha(REG);m=start();start_time=time.monotonic();chunks=[]
        for base in range(0,N+RESERVE,256):
            chunks.append(generate(m,FIRST+base))
            took=time.monotonic()-start_time
            if base%1024==0:print('generation through',base+256,'wall seconds',round(took,2))
            if took>=900:break
        bank=t.cat(chunks)
        print('stock ~ plus',L,'draws, mask ＊ T',T,'pointer on; planned',N+RESERVE,'generated',len(bank),'shortfall',N+RESERVE-len(bank),'elapsed',round(took,2),'s')
        print('seeds',FIRST,'to',FIRST+len(bank)-1,'reserve',RESERVE,'actual poems',len(bank)-RESERVE)
        tests=[0,37,133,len(bank)//2,len(bank)-73,len(bank)-1]
        ok=sum(m.generate('~',L,T,FIRST+j)==m.decode(bank[j].tolist()) for j in tests)
        check('stock.generate',ok==len(tests),f'{ok}/{len(tests)}',[FIRST+j for j in tests])
        FILE.write_text(''.join(m.decode(row).replace('\n','⏎')+'\n' for row in bank.tolist()))
        check('fresh.txt',t.equal(bank,readbank(m)),sha(FILE))
        end(m,prior)
        print('BANK COMPLETE')
if __name__=='__main__':create()
