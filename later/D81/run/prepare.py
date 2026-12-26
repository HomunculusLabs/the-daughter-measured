"""D81 phase I. Recount and gate D51, then write untouched-stock samples, without looking at fresh outcomes.
Launch with dpy prepare.py; analyze.py also invokes this if no corpus is present.
"""
import sys
sys.dont_write_bytecode = True
import os, hashlib, json, time, gzip, math, warnings
from pathlib import Path
from collections import Counter
warnings.filterwarnings('ignore', message='Failed to initialize NumPy.*')
HERE=Path(__file__).resolve().parent
assert Path.cwd()==HERE
RUNS=HERE.parent
sys.path.insert(0,str(RUNS.parent))
from tools.common import load, WDIR
from daughter import rms_norm
import torch

torch.set_num_threads(1)
torch.set_grad_enabled(False)
D15=RUNS/'20261224-wave2-D15'
D42=RUNS/'20261224-wave5-D42'
D51=RUNS/'20261225-wave7-D51'
SHA='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
LOCK='462f5c50472ef12bf68d611745a81499f88eafc4361df7e550f159047a7ca9a6'
FIRST=81000001
WT=Path(WDIR)/'model.safetensors'
FRESH=HERE/'stock.jsonl.gz'
TRIO='音君心'
FAMILY='音君心新今金盡雲琴親信尋'
F64,F32=torch.float64,torch.float32
SPECIAL='~＊。，？！\n '
TERMINATE=set('。？！~\n')

def sha(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def gate(ok,msg):
    print(('PASS ' if ok else 'BLOCKED ')+msg,flush=True)
    if not ok: raise RuntimeError(msg)

def gates(phase):
    for path,d in [(WT,SHA),(HERE/'PREREG.md',LOCK)]:
        value=sha(path)
        gate(value==d, f'{phase} SHA256 {path.name} {value}')

class Tee:
    def __init__(self,name): self.f=open(name,'w',encoding='utf8',buffering=1); self.stdout=sys.stdout
    def write(self,s): self.stdout.write(s); self.f.write(s); return len(s)
    def flush(self): self.stdout.flush(); self.f.flush()
    def close(self): self.f.close()

def getmodel():
    try: m=load(threads=1)
    except Exception as exc:
        Path('blocked.txt').write_text('blocked: '+str(exc)+'\n'); raise
    gate(torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.vocab[:2]==['~','＊'] if isinstance(m.vocab,list) else torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.vocab[:2]=='~＊',f'CPU, threads={torch.get_num_threads()}, nice={os.nice(0)}, torch={torch.__version__}, stock vocab={len(m.vocab)}')
    return m

def rowmap(m):
    # Independent of D51's code: read primary row directly, using the four er exceptions.
    rows={c:(115 if c in '兒而耳二' else r+96) for c,r in zip(m.vocab,m.W['descriptors'][96:115].argmax(0).tolist()) if c not in SPECIAL}
    sheet={}
    for line in (D15/'sheet.tsv').read_text().splitlines():
        if line.startswith('#'): continue
        c,_,_,s=line.split('\t')
        if c in rows:
            full=[int(q.split(':')[0]) for q in s.split() if q.endswith(':1') and 96<=int(q.split(':')[0])<=114]
            assert len(full)<=1
            sheet[c]=full[0] if full else 115
    gate(len(rows)==376 and rows==sheet and {c for c,r in rows.items() if r==108}==set(FAMILY),'D15 full-mark sheet agrees on 376/376 with stock primary rows 96..114 + er; row 108 = '+FAMILY)
    return rows

def lines(t,rows):
    # List of (end, stanza, character offset), with an unfinished line left uncommitted.
    current=None; stanza=-1; out=[]
    for k,c in enumerate(t):
        if c in rows: current=(c,stanza,k)
        elif c in TERMINATE:
            if current is not None:
                out.append(current); current=None
            if c=='~': stanza+=1
    return out

def adjacent(ls):
    for i in range(len(ls)-1):
        if ls[i][1]==ls[i+1][1]: yield i,ls[i][0],ls[i+1][0]

def unique(a,b,seen):
    if a==b: return False
    pair=(a,b) if a<b else (b,a)
    if pair in seen: return False
    seen.add(pair); return True

def alternative(ls,i,a,rows,same_stanza=False):
    h=n=0
    for j,(b,st,_) in enumerate(ls):
        if b==a: continue
        if same_stanza:
            if st!=ls[i][1] or abs(j-i)<2: continue
        elif abs(j-i)<3: continue
        n+=1; h+=rows[a]==rows[b]
    return h/n if n else None

def texts(path):
    with gzip.open(path,'rt',encoding='utf8') as f:
        for x in f: yield json.loads(x)

def anchor(m,rows):
    toy=lines('~我， 音。君？音！~心。心。\n音~君 心。君',rows)
    seen=set(); p=[a+b for _,a,b in adjacent(toy) if unique(a,b,seen)]
    gate(''.join(z[0] for z in toy)=='音君音心心音心' and p==['音君','心音'],f'hand case ends={"".join(z[0] for z in toy)}, kept={p}')
    X,Y=Counter(),Counter(); hits=Counter()
    nl=nn=nr=tri=both=0; near=far=0.
    for path,seed in [(D51/'poems-fresh.jsonl.gz',5100001),(D42/'poems-on.jsonl.gz',4200001),(D42/'poems-fresh-on.jsonl.gz',4210001)]:
        old=list(texts(path)); pick=[j*1357 for j in range(8)]
        gate(len(old)==10000 and all(m.generate('~',80,temperature=.85,seed=seed+i)==old[i] for i in pick),f'{path.name} sha256={sha(path)} anchor stock generate() 8/8; seeds {seed}..{seed+len(old)-1}')
        for text in old:
            ls=lines(text,rows); nl+=len(ls); seen=set()
            for i,a,b in adjacent(ls):
                nn+=1; nr+=a==b
                if not unique(a,b,seen): continue
                X[a]+=1; Y[b]+=1
                if rows[a]==rows[b]: hits[rows[a]]+=1
                tri+=(a in TRIO and b in TRIO)
                if rows[a]==108:
                    both+=1; f=alternative(ls,i,a,rows)
                    if f is not None: near+=int(rows[b]==108); far+=f
    N=X.total(); S=sum(X[a]*Y[a] for a in rows)
    print(f'D51 runs/20261225-wave7-D51 anchor: 30000 poems (30,000); lines {nl}; neighbours {nn}; identical {nr}; N {N}')
    gate((nl,nn,nr,N)==(450711,316418,52375,238701),'D51 parser totals')
    for r,want in [(108,(232,147,'1.57')),(110,(407,282,'1.44'))]:
        # Direct pair summation; the new sample uses a vectorized sufficient statistic.
        chars=[c for c in rows if rows[c]==r]
        E=N*sum(X[a]*Y[b] for a in chars for b in chars if a!=b)/(N*N-S)
        h=hits[r]
        gate((h,round(E),f'{h/E:.2f}')==want, f'D51 row {r} hits={h} E={E:.6f} ({E:.0f} rounded) tilt={h/E:.2f} raw={h/E:.6f}')
    gate((both,tri,hits[108]-tri,f'{near/far:.2f}')==(7905,127,105,'1.15'),f'D51 first in 108={both}; among 音君心={tri}, other={hits[108]-tri}; next/far={near/far:.2f}')

class Writer:
    """Stock KV cache; one fused projection per layer. Exponential race and near-tie replay follow D53/D68.
    Dtype is local to the sampler. First layer Q/K/V can be looked up because its input is just one token.
    """
    def __init__(self,m,dt):
        self.dt=dt
        self.emb=m.embed.to(dt); self.un=m.unembed.T.to(dt)
        self.W={k:w.to(dt) for k,w in m.W.items()}
        w=self.W; self.qkv=[]; self.out=[]
        for l in (0,1):
            def mat(z): return torch.cat([w[f'layers.{l}.heads.{j}.{z}'].T for j in (0,1)],dim=1).contiguous()
            self.qkv.append(torch.cat([mat(z) for z in 'qkv'],dim=1))
            self.out.append(torch.cat([w[f'layers.{l}.heads.{j}.o'].T for j in (0,1)]).contiguous())
        self.q0=rms_norm(self.emb)@self.qkv[0]
        self.pointer=torch.cat([w['pointer.q'].T,w['pointer.k'].T],dim=1)
        self.pos=torch.stack([w['position.0'],w['position.1']])

    def batch(self,seeds):
        n=len(seeds); w=self.W
        draws=torch.empty((n,80,384),dtype=F64)
        for seed,e in zip(seeds,draws.unbind()): e.exponential_(generator=torch.Generator().manual_seed(seed))
        page=torch.zeros((n,81),dtype=torch.long)
        # The first half of a key is delayed by one step.
        def buf(b): return torch.empty((b,81,128),dtype=self.dt)
        ks=[buf(2*n),buf(2*n),buf(n)]; vs=[buf(2*n),buf(2*n)]
        for k in ks: k[:,0,:64]=0
        close=torch.zeros(n,dtype=torch.bool)
        for t in range(80):
            def attend(z,K):
                q,k=z.chunk(2,dim=-1)
                K[:,t+1,:64]=k[:,:64]; K[:,t,64:]=k[:,64:]
                return torch.bmm(K[:,:t+1],q.unsqueeze(2)).squeeze(-1)/math.sqrt(128.)
            x=self.emb[page[:,t]]
            for l in (0,1):
                z=self.q0[page[:,t]] if not l else rms_norm(x)@self.qkv[l]
                q,k,v=(u.reshape(n*2,128) for u in z.chunk(3,dim=1))
                score=attend(torch.cat((q,k),1),ks[l]).view(n,2,t+1)+self.pos[:,t,:t+1]
                vs[l][:,t]=v
                mix=torch.bmm(score.softmax(-1).view(2*n,1,t+1),vs[l][:,:t+1]).view(n,256)
                x=x+mix@self.out[l]
                x=x+(rms_norm(x)@w[f'layers.{l}.first'].T).relu()@w[f'layers.{l}.second'].T
            x=rms_norm(x)
            ptr=attend(x@self.pointer,ks[2])+w['position.2'][t,:t+1]
            p=torch.cat([x@self.un+w['bias'][t],ptr],dim=-1).softmax(-1)
            lp=p[:,:384].scatter_add(1,page[:,:t+1],p[:,384:]).log()
            lp[:,1]=-torch.inf
            race=(lp/0.85).softmax(-1).double()/draws[:,t]
            best,pick=race.max(-1); page[:,t+1]=pick
            if self.dt==F32:
                race.scatter_(1,pick[:,None],0.)
                close|=race.amax(-1)>=best*.999
        return page,close.nonzero().flatten().tolist()

def generate(m):
    fp32,fp64=Writer(m,F32),Writer(m,F64)
    def fast(seeds):
        ids,idx=fp32.batch(seeds)
        if idx: ids[idx]=fp64.batch([seeds[i] for i in idx])[0]
        return ids,len(idx)
    pick=[FIRST+i*7499 for i in range(16)]
    check=fast(pick)[0]
    reference=[m.generate('~',80,temperature=.85,seed=s) for s in pick]
    gate(torch.equal(check,fp64.batch(pick)[0]) and [m.decode(row) for row in check.tolist()]==reference,'fresh stock generate() = fast = double 16/16; spread seeds '+str(pick))
    oldok=0
    for name,s in [(D51/'poems-fresh.jsonl.gz',5100001),(D42/'poems-on.jsonl.gz',4200001),(D42/'poems-fresh-on.jsonl.gz',4210001)]:
        old=list(texts(name)); inds=[j*1357 for j in range(8)]
        oldok+=sum(m.decode(r)==old[i] for i,r in zip(inds,fast([s+i for i in inds])[0].tolist()))
    gate(oldok==24,f'batched old anchors={oldok}/24')
    start=time.monotonic(); total=redo=0; checked=0; ref=dict(zip(pick,reference))
    print('D81 sample: stock ~ + 80, temperature 0.85, pointer ON, mask id 1. Time governs N, not outcomes. F32 near-tie threshold 0.001, F64 replay.')
    with open('stock.part','wb') as out,gzip.GzipFile(filename='',mode='wb',mtime=0,fileobj=out,compresslevel=3) as gz:
        while total<180000:
            until=total+10000
            while total<until:
                seq=range(FIRST+total,FIRST+min(total+192,until))
                ids,again=fast(seq); redo+=again
                poems=[m.decode(row) for row in ids.tolist()]
                for s in ref.keys() & seq:
                    assert poems[s-seq.start]==ref[s]
                    checked+=1
                gz.write(''.join(json.dumps(t,ensure_ascii=False)+'\n' for t in poems).encode())
                total+=len(seq)
            elapsed=time.monotonic()-start
            print(f'progress {total} stock elapsed={elapsed:.1f}s replay={redo} ms/poem={1000*elapsed/total:.3f}',flush=True)
            if total>=120000 and elapsed>=1200: break
    os.replace('stock.part',FRESH)
    gate(checked==len(pick),'all 16 stock checks match inside full generation batches')
    print(f'stock.jsonl.gz SHA256 {sha(FRESH)}; fresh seeds {FIRST}..{FIRST+total-1}; N={total}; elapsed={elapsed:.2f}s; near-tie replays={redo}')
    return dict(first=FIRST,n=total,elapsed=elapsed,sha256=sha(FRESH),replayed=redo)

def main():
    sys.stdout=tee=Tee('prepare.log')
    try:
        print('D81 — Phase I: D51 anchor and fresh generation.',time.strftime('%F %T %Z'),flush=True)
        gates('start'); m=getmodel(); rows=rowmap(m); anchor(m,rows)
        text=m.generate('~',80,temperature=.85,seed=20261225)
        Path('poem.txt').write_text(text+'\n'); print('ritual seed 20261225 (outside sample), poem.txt SHA256 '+sha('poem.txt'))
        meta=generate(m)
        gates('generation complete')
        print('Phase I complete',time.strftime('%F %T %Z'))
    finally:
        sys.stdout=tee.stdout; tee.close()
    meta['log_sha']=sha('prepare.log')
    meta['prep_sha']=sha('prepare.py')
    Path('sample.json').write_text(json.dumps(meta,indent=2)+'\n')

if __name__=='__main__': main()
