"""D143 generator. dpy sample.py; then dpy analyze.py, from this directory.
Paths per block: B, F, N (full released), f, n (auxiliary non-hit paths).
Common races: no-hit until release and real hit iff the unrestricted winner is target.
Scores saved are always the season-only-masked law at the context, BEFORE any
additional word mask. Early h for the survival likelihood uses just this law.
"""
import sys
sys.dont_write_bytecode=True
import time, os, hashlib, math, json, copy
from pathlib import Path
import torch as t
HERE=Path(__file__).resolve().parent
assert Path.cwd()==HERE
sys.path.insert(0,str(HERE.parents[1]))
from tools.common import load, WDIR
from daughter import rms_norm

t.set_num_threads(1); t.set_num_interop_threads(1); t.set_default_dtype(t.float64)
t.set_grad_enabled(False)
WEIGHT=Path(WDIR)/'model.safetensors'
SHA='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
REG='dcc8b2c39f14c8f029d2ab2664f1ee348dca1f5a9cda8e800af5472701edfa6c'
FRAMES='~S ~初S ~S天 ~S的 ~S。 ~S天。 ~S又來了。 ~又是S天。'.split()
CUES='春夏秋冬'; WORDS='花聲'; ARMS='BFNfn'; TEMP=.85; RITUAL=20261227
N=128; HALF=40; T=80; STEP=32; INIT=143270001

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as fh:
        for b in iter(lambda:fh.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def prereg():
    s=Path('PREREG.md').read_bytes(); mark=b'None at registration.\n'
    return hashlib.sha256(s[:s.index(mark)+len(mark)]).hexdigest()

def seed(f,j): return INIT+f*1000+j

def start():
    assert sha(WEIGHT)==SHA and prereg()==REG
    m=load(threads=1)
    assert m.embed.dtype==t.float64 and m.embed.device.type=='cpu' and t.get_num_threads()==1
    assert m.id['＊']==1 and len(m.vocab)==384 and 1 not in m.encode(CUES+WORDS)
    for f in FRAMES:
        assert set(f).isdisjoint(CUES+WORDS) and f.count('S')==1 and T+len(f)<m.c['period']
        for c in CUES:
            p=f.replace('S',c); assert m.decode(m.encode(p))==p and 1 not in m.encode(p)
    return m

def off_ref(m):
    other=copy.copy(m)
    def masked(h,name,i):
        s=m._scores(h,name,i)
        return t.full_like(s,-t.inf) if name=='pointer' else s
    other._scores=masked
    return other

class Stream:
    # Cache follows the D93 idea; first-layer Q,K,V depend only on the token.
    def __init__(self,m):
        W=m.W; self.m=m; self.emb=m.embed.contiguous(); self.u=m.unembed.T.contiguous()
        self.qkv=[]; self.o=[]; self.ff=[]
        for i in [0,1]:
            names=[f'layers.{i}.heads.{j}.' for j in [0,1]]
            self.qkv.append(t.cat([W[n+op] for op in 'qkv' for n in names]).T.contiguous())
            self.o.append(t.cat([W[n+'o'].T for n in names]).contiguous())
            self.ff.append([W[f'layers.{i}.{op}'].T.contiguous() for op in ['first','second']])
        self.lookup=rms_norm(self.emb)@self.qkv[0]
        self.pqk=t.cat([W['pointer.q'],W['pointer.k']]).T.contiguous()
        self.bias=W['bias']; self.pp=W['position.2']; self.pos=t.stack([W['position.0'],W['position.1']])
        self.targets=m.encode(WORDS); self.ban=[1]+m.encode(CUES)

    def run(self,prompt,noise,off,word=None,aux=False,given=None):
        b,l=prompt.shape; length=l+T-1; scale=math.sqrt(128)
        ids=t.empty(b,length+1,dtype=t.long); ids[:,:l]=prompt
        if given is not None: ids[:,l:l+HALF]=given
        key=[t.empty(b*2,length,128) for _ in (0,1)]; val=[t.empty_like(a) for a in key]
        prev=[t.zeros(b*2,64) for _ in (0,1)]
        if not off: pk=t.empty(b,length,128); old=t.zeros(b,64)
        hazards=t.zeros(b,T,2); would=t.zeros(b,T,dtype=t.bool)
        for i in range(length):
            tok=ids[:,i]; x=self.emb[tok]
            for layer in (0,1):
                z=self.lookup[tok] if layer==0 else rms_norm(x)@self.qkv[1]
                q,k,v=(a.reshape(2*b,128) for a in z.split(256,dim=1))
                key[layer][:,i,:64]=prev[layer]; key[layer][:,i,64:]=k[:,64:]; prev[layer]=k[:,:64]
                val[layer][:,i]=v
                w=t.bmm(q[:,None,:],key[layer][:,:i+1].transpose(1,2)).view(b,2,i+1)
                a=(w/scale+self.pos[:,i,:i+1]).softmax(-1)
                x=x+t.bmm(a.view(b*2,1,i+1),val[layer][:,:i+1]).view(b,256)@self.o[layer]
                r,s=self.ff[layer]; x=x+(rms_norm(x)@r).relu()@s
            x=rms_norm(x)
            if not off:
                ptr=x@self.pqk; pk[:,i,:64]=old; pk[:,i,64:]=ptr[:,192:]; old=ptr[:,128:192]
            j=i-l+1
            if j<0 or (given is not None and j<HALF): continue
            logits=x@self.u+self.bias[i]
            if not off:
                cp=t.bmm(ptr[:,None,:128],pk[:,:i+1].transpose(1,2)).squeeze(1)/scale+self.pp[i,:i+1]
                raw=t.cat((logits,cp),dim=1).softmax(-1)
                lp=raw[:,:384].scatter_add(1,ids[:,:i+1],raw[:,384:]).log()
            else: lp=logits # additive normalizer cancels
            lp[:,self.ban]=-t.inf
            p=(lp/TEMP).softmax(-1)
            hazards[:,j]=p[:,self.targets]
            race=p/noise[:,j,:]
            if word is not None and (aux or j<HALF):
                if aux: would[:,j]=(race.argmax(1)==word)
                race[:,word]=0. # sampling after renormalizing all the other probabilities
            ids[:,i+1]=race.argmax(1)
        return ids[:,l:].contiguous(),hazards,would

    def set5(self,prompt,noise,off,donors=None):
        # For exact coupled draws, B can be reused if the early text is already
        # identical, and the no-hit path if no unrestricted late race is won.
        b=len(prompt)
        xx=t.empty(b,5,T,dtype=t.long); hh=t.empty(b,5,T,2); wins=t.empty(b,2,T,dtype=t.bool)
        def prefix(a): return donors[:,a] if donors is not None else None
        xx[:,0],hh[:,0],_=self.run(prompt,noise,off,given=prefix(0))
        for k,w in enumerate(self.targets):
            a=k+1; aux=a+2; force=prefix(a)
            y,ph,win=self.run(prompt,noise,off,w,True,force)
            xx[:,aux]=y; hh[:,aux]=ph; wins[:,k]=win
            xx[:,a]=y; hh[:,a]=ph
            same=(y[:,:HALF]==xx[:,0,:HALF]).all(1)
            if donors is None: assert t.equal(same,~win[:,:HALF].any(1))
            xx[same,a]=xx[same,0]; hh[same,a]=hh[same,0]
            rerun=~same & win[:,HALF:].any(1)
            if rerun.any():
                u,v,_=self.run(prompt[rerun],noise[rerun],off,w,False,force[rerun] if force is not None else None)
                xx[rerun,a]=u; hh[rerun,a]=v
            # Test true release before any hit; auxiliary beyond hit is never used as real text.
            hit=xx[:,a]==w
            assert not hit[:,:HALF].any() and not (y==w).any()
            winlate=win.clone(); winlate[:,:HALF]=False
            prior=winlate.long().cumsum(1)-winlate.long()
            assert t.equal(hit & (prior==0),winlate & (prior==0))
            assert ((xx[:,a]==y) | winlate | (prior>0)).all()
            assert (hh[:,a]-ph).abs()[prior==0].max()<1e-9
        assert t.isfinite(hh).all() and hh.min()>=0 and hh.max()<1
        assert not t.isin(xx,t.tensor(self.ban)).any()
        if donors is not None:
            assert t.equal(xx[:,:3,:HALF],donors)
        return xx,hh,wins

def audit(m,ref,prompt,xx,hh,wins,seeds,given):
    # Independently causal forward through all real/aux paths in this slice.
    b=len(prompt); l=prompt.shape[1]; ids=t.cat([prompt.repeat_interleave(5,0),xx.view(-1,T)[:,:-1]],1)
    logits=ref.forward(ids)[:,l-1:]; logits[:,:,[1]+m.encode(CUES)]=-t.inf
    p=(logits/TEMP).softmax(-1).reshape(b,5,T,384); st=HALF if given else 0
    err=(p[:,:,st:,m.encode(WORDS)]-hh[:,:,st:]).abs().max().item(); assert err<1e-9,err
    for i,s in enumerate(seeds):
        for a in range(5):
            prob=p[i,a].clone()
            if a:
                k=(a-1)%2; target=m.id[WORDS[k]]
                if a>=3:
                    raw=t.multinomial(prob,1,generator=t.Generator().manual_seed(s)).flatten()
                    assert t.equal(raw[st:]==target,wins[i,k,st:])
                prob[:(T if a>=3 else HALF),target]=0
                prob/=prob.sum(-1,keepdim=True)
            res=t.multinomial(prob,1,generator=t.Generator().manual_seed(s)).flatten()
            assert t.equal(res[st:],xx[i,a,st:]),(i,a,s,st)
    return err

def frame_batch(m,w,refs,f,j):
    fstr=FRAMES[f]; prompts=t.tensor([m.encode(fstr.replace('S',s)) for s in CUES]*STEP)
    seeds=[seed(f,j+r) for r in range(STEP)]
    z=t.empty(STEP,T,384)
    for r,s in enumerate(seeds): z[r].exponential_(1,generator=t.Generator().manual_seed(s))
    noise=z.repeat_interleave(4,0)
    records=[]; checks=[]; donors=None
    for shared in range(1+int(j<64)):
        group=[]
        for off in (0,1):
            xx,hh,win=w.set5(prompts,noise,off,donors)
            # All four seasons for one seed in each frame x increment, both pointers.
            r=(f*7+3+j//STEP)%STEP; sl=slice(r*4,r*4+4)
            err=audit(m,refs[off],prompts[sl],xx[sl],hh[sl],win[sl],[seeds[r]]*4,shared)
            checks.append((f,j,off,shared,r,20,err))
            group.append((xx.view(STEP,4,5,T).transpose(1,2).short(),
                          hh.view(STEP,4,5,T,2).transpose(1,2),
                          win.view(STEP,4,2,T).transpose(1,2)))
        rec=tuple(t.stack(xs,dim=1) for xs in zip(*group)) # seed,pointer,arm,cue,time[,target]
        if not shared:
            idx=t.arange(STEP)*4+(t.arange(STEP)+j)%4
            donor_x=group[0][0].transpose(1,2).reshape(-1,5,T).long()
            donors=donor_x[idx,:3,:HALF].repeat_interleave(4,0)
        else:
            rows=t.arange(STEP); pick=(rows+j)%4
            def donor(a): return a[rows,0,:,pick]
            assert t.equal(donor(rec[0]),donor(records[0][0]))
            assert (donor(rec[1])[:,:,HALF:]-donor(records[0][1])[:,:,HALF:]).abs().max()<1e-9
        records.append(rec)
    return records,checks

def run():
    starttime=time.time(); deadline=time.mktime((*time.localtime()[:3],12,56,0,0,0,-1))
    def log(*args):
        msg=' '.join(map(str,(time.strftime('%Y-%m-%d %H:%M:%S %z'),f'{time.time()-starttime:.1f}s',*args)))
        print(msg,flush=True)
        with open('progress.log','a') as file: print(msg,file=file)
    log('D143 preflight, no outcome summaries. dpy CPU nice',os.nice(0))
    m=start(); w=Stream(m); refs=[m,off_ref(m)]
    info=dict(reg=prereg(),before=sha(WEIGHT),source=sha(__file__),model=sha(Path(WDIR).parents[1]/'daughter.py'),config=sha(Path(WDIR)/'config.json'),threads=t.get_num_threads(),nice=os.nice(0),version=str(t.__version__),parts={},audits=[],n=0)
    text=m.generate('~',T,TEMP,RITUAL); Path('poem.txt').write_text(text+'\n'); info['poem']=sha('poem.txt')
    log('setup and weight checks passed; ritual written')
    for j in range(0,N,STEP):
        startpart=time.time(); frames=[]
        for f in range(8):
            vals,checks=frame_batch(m,w,refs,f,j); frames.append(vals); info['audits'].extend(checks)
            if j==0 or f==7: log('completed increment',j//STEP+1,'frame',f+1,'/ 8, full-forward replay PASS')
        parts={key:tuple(t.stack(x) for x in zip(*(r[g] for r in frames))) for g,key in enumerate(['free','shared'][:len(frames[0])])}
        path=f'paths-{j:03d}.pt'; t.save(parts,path); info['parts'][path]=sha(path)
        assert prereg()==REG and sha(WEIGHT)==SHA and sha(__file__)==info['source']
        info.update(after=sha(WEIGHT),n=j+STEP)
        seconds=time.time()-startpart
        info['time_stop']=bool(j+STEP<N and time.time()+seconds>deadline)
        Path('sampling.json').write_text(json.dumps(info,indent=1)+'\n')
        log('complete balanced n/frame',info['n'],'of',N,'time stop',info['time_stop'],'weights PASS')
        if info['time_stop']: break
    log('DONE sampling; n/frame',info['n'])

if __name__=='__main__': run()
