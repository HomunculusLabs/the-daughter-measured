"""D93 sampling and preflight. Run from here with the campaign dpy wrapper.
Uses the D23/D68 KV-cache idea; independent per-seed exponential race as in D68.
The checks compare both generated strings and probabilities to daughter.py.
"""
import sys
sys.dont_write_bytecode = True
import copy, gzip, hashlib, json, math, os, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
assert ROOT == Path.cwd()
sys.path.insert(0, str(ROOT.parents[1]))
from tools.common import WDIR, load
from daughter import rms_norm
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
torch.set_default_dtype(torch.float64)
sys.stdout.reconfigure(line_buffering=True)
SHA = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
REG = '68039fe463877fa955de436133562d4b2e0aebb599c3acd5bccd8ed837f1e014'
WEIGHTS = Path(WDIR) / 'model.safetensors'
S = '春夏秋冬'
IMAGES = ('花桃蝶草暖','荷螢','葉黃落霜','雪寒冷')
MARK = ''.join(IMAGES) + S
FRAMES = ('~S','~初S','~S天','~S的','~S。','~S天。','~S又來了。','~又是S天。')
MODES = ('STOCK','BAN','OFF')
ARMS = [(mode, c) for mode in MODES for c in S] + [('BARE','')]
FIRST, N, LEN, TEMP, STRIDE = 93000001, 512, 80, 0.85, 64
BINS = [(0,1),(1,8),(8,20),(20,40),(40,60),(60,80)]
RITUAL = 20261225

def sha(file):
    h = hashlib.sha256()
    with open(file,'rb') as fp:
        for chunk in iter(lambda: fp.read(1<<20), b''): h.update(chunk)
    return h.hexdigest()

def registration():
    txt = Path('PREREG.md').read_bytes()
    end = b'None at registration. Append dated changes here; do not change the design above.\n'
    assert end in txt
    return hashlib.sha256(txt[:txt.index(end) + len(end)]).hexdigest()

def prompt(frame, c):
    return frame.replace('S',c) if c else '~'

def load_checked():
    assert sha(WEIGHTS) == SHA and registration() == REG
    m = load(threads=1)
    assert m.embed.device.type == 'cpu' and m.embed.dtype == torch.float64
    assert torch.get_num_threads() == 1 and torch.get_num_interop_threads() == 1
    assert m.c['period'] >= LEN + max(map(len,FRAMES)) and m.id['~']==0 and m.id['＊']==1
    assert len(set(MARK)) == len(MARK) and len(FRAMES) == 8 and len(m.vocab)==384
    for f in FRAMES:
        assert f.count('S')==1 and set(f).isdisjoint(MARK)
        for c in S:
            p = prompt(f,c)
            assert 1 not in m.encode(p+MARK) and m.decode(m.encode(p))==p
    return m

def reference_off(m):
    # Different implementation than Writer: keep full model.forward and mask copy logits.
    r=copy.copy(m)
    def scores(x,name,index):
        z = m._scores(x,name,index)
        return torch.full_like(z,-torch.inf) if name=='pointer' else z
    r._scores=scores
    return r

def reference_q(m, inp, plen, ban=False):
    lp = m.forward(inp)[:,plen-1:]
    lp[:,:,1] = -torch.inf
    if ban: lp[:,:,m.encode(S)] = -torch.inf
    return (lp / TEMP).softmax(-1)

class Writer:
    def __init__(self,m):
        self.m=m
        W=m.W
        self.qkv=[]; self.out=[]; self.f1=[]; self.f2=[]
        for l in (0,1):
            h=[f'layers.{l}.heads.{i}.' for i in range(2)]
            self.qkv.append(torch.cat([W[s+a] for a in 'qkv' for s in h]).T.contiguous())
            self.out.append(torch.cat([W[s+'o'].T for s in h]).contiguous())
            self.f1.append(W[f'layers.{l}.first'].T.contiguous())
            self.f2.append(W[f'layers.{l}.second'].T.contiguous())
        self.pqk=torch.cat([W['pointer.q'],W['pointer.k']]).T.contiguous()
        self.pos=torch.stack([W[f'position.{h}'] for h in (0,1)])
        self.name_ids=m.encode(S); self.ix=m.encode(MARK)
        self.emb=m.embed.contiguous(); self.unemb=m.unembed.T.contiguous()

    def sample(self, prompts, seeds, mode, full=False):
        # No RNG use in the prompt. Exactly the same noise per block in all arms.
        B=len(prompts); assert len(seeds)==B and mode in MODES
        P=len(prompts[0]); T=P+LEN-1
        page=torch.empty(B,T+1,dtype=torch.long)
        page[:,:P]=torch.tensor([self.m.encode(p) for p in prompts])
        races=torch.empty(B,LEN,384)
        for e,seed in zip(races.unbind(0),seeds):
            e.exponential_(1, generator=torch.Generator().manual_seed(int(seed)))
        key=[torch.empty(2*B,T,128) for _ in range(2)]
        val=[torch.empty_like(k) for k in key]
        prev=[torch.zeros(2*B,64) for _ in range(2)]
        pk=torch.empty(B,T,128); prevp=torch.zeros(B,64)
        probs=torch.empty(B,LEN,384 if full else len(MARK))
        scale=math.sqrt(128); W=self.m.W
        for t in range(T):
            x=self.emb[page[:,t]]
            for l in (0,1):
                z=rms_norm(x) @ self.qkv[l]
                q,k,v=[piece.reshape(B*2,128) for piece in z.split(256,-1)]
                key[l][:,t,:64]=prev[l]; key[l][:,t,64:]=k[:,64:]; prev[l]=k[:,:64]
                val[l][:,t]=v
                sc=torch.bmm(q[:,None,:],key[l][:,:t+1].transpose(1,2)).view(B,2,t+1)/scale
                att=(sc+self.pos[:,t,:t+1]).softmax(-1).view(B*2,1,t+1)
                x=x + torch.bmm(att,val[l][:,:t+1]).view(B,256) @ self.out[l]
                x=x + (rms_norm(x) @ self.f1[l]).relu() @ self.f2[l]
            x=rms_norm(x)
            if mode!='OFF':
                v=x @ self.pqk
                pk[:,t,:64]=prevp; pk[:,t,64:]=v[:,192:]; prevp=v[:,128:192]
            j=t-P+1
            if j<0: continue
            logits=x @ self.unemb + W['bias'][t]
            if mode!='OFF':
                sc=torch.bmm(v[:,None,:128],pk[:,:t+1].transpose(1,2))[:,0]/scale+W['position.2'][t,:t+1]
                both=torch.cat([logits,sc],dim=1).softmax(-1)
                p=both[:,:384].scatter_add(1,page[:,:t+1],both[:,384:])
            else: p=logits.softmax(-1)
            lp=p.log(); lp[:,1]=-torch.inf
            if mode=='BAN': lp[:,self.name_ids]=-torch.inf
            q=(lp/TEMP).softmax(-1)
            probs[:,j]=q if full else q[:,self.ix]
            page[:,t+1]=(q/races[:,j]).argmax(-1)
        assert (page[:,P:]!=1).all() and torch.isfinite(probs).all()
        if mode=='BAN': assert not torch.isin(page[:,P:],torch.tensor(self.name_ids)).any()
        return page,probs

def preflight(m,writer):
    off=reference_off(m)
    rows=[]
    for f,frame in enumerate(FRAMES+('~',)):
        ps=[prompt(frame,c) for c in (S if frame!='~' else [''])]
        seeds=[FIRST+N*f+19+i for i in range(len(ps))]
        for mode in MODES:
            if frame=='~' and mode!='STOCK': continue
            ids,q=writer.sample(ps,seeds,mode,True)
            ref=reference_q(off if mode=='OFF' else m,ids[:,:-1],len(ps[0]),mode=='BAN')
            err=(ref-q).abs().max().item()
            assert err<1e-9, (frame,mode,err)
            same=0
            for i,p in enumerate(ps):
                if mode=='STOCK':
                    want=m.generate(p,LEN,temperature=TEMP,seed=seeds[i])
                    assert m.decode(ids[i].tolist())==want, (p,seeds[i])
                    same+=1
                # Verify 80 token-by-token categorical draws with the unoptimized RNG API too.
                rng=torch.Generator().manual_seed(seeds[i])
                got=[int(torch.multinomial(t,1,generator=rng)) for t in ref[i]]
                assert ids[i,len(p):].tolist()==got, (f,mode,seeds[i])
            rows.append(dict(frame=frame,mode=mode,n=len(ps),same=same,maxerr=err))
    assert sum(r['same'] for r in rows)==33
    return rows

def summarize(m,page,q):
    # Per poem: six bin totals by character; four late subsets by character.
    # The first-hit test looks back through the WHOLE generated prefix.
    paths=page[:,-LEN:]; prev=page[:,-LEN-1:-1]
    prior_tilde=(paths==0).long().cumsum(1)-(paths==0).long()
    all_names=torch.isin(prev,torch.tensor(m.encode(S)))
    marks=torch.tensor(m.encode(MARK))
    seen=(paths[:,:,None]==marks).long()
    first=seen.cumsum(1)==seen
    # Own-target predecessor for each marker (incl. season names).
    own_ids=torch.tensor(m.encode(''.join(c*len(s) for c,s in zip(S,IMAGES))+S))
    masks=[first, (prior_tilde>0)[:,:,None], all_names[:,:,None], prev[:,:,None]==own_ids]
    z=[q[:,i:j].sum(1) for i,j in BINS]+[(mask[:,40:]*q[:,40:]).sum(1) for mask in masks]
    return paths.short().clone(),torch.stack(z,1)

def cache_file(start): return Path(f'part-{start:03d}.pt')

def make():
    st=time.monotonic()
    def note(line):
        msg=f'{time.strftime("%Y-%m-%d %H:%M:%S %z")} {time.monotonic()-st:.1f}s {line}'
        print(msg)
        with open('progress.log','a') as fp: print(msg,file=fp)
    note('D93 starting (gates, then generation; no effect sizes)')
    m=load_checked(); w=Writer(m)
    gate=dict(weights=sha(WEIGHTS),reg=registration(),source=sha(__file__),torch=str(torch.__version__),
              model=sha(Path(WDIR).parents[1]/'daughter.py'),config=sha(Path(WDIR)/'config.json'))
    note('load, sha256, vocab OK')
    gate['preflight']=preflight(m,w)
    note('33 stock strings; STOCK/BAN/OFF step probabilities and draws OK')
    poem=m.generate('~',LEN,temperature=TEMP,seed=RITUAL)
    Path('poem.txt').write_text(poem+'\n',encoding='utf8')
    gate['poem']=sha('poem.txt')
    parts={}
    for j in range(0,N,STRIDE):
        path=cache_file(j)
        rows=torch.empty(len(FRAMES),STRIDE,len(ARMS),LEN,dtype=torch.int16)
        stats=torch.empty(len(FRAMES),STRIDE,len(ARMS),len(BINS)+4,len(MARK))
        # Adjacent rows for a given seed cycle over the 4 prompt seasons.
        for f,frame in enumerate(FRAMES):
            seeds=[FIRST+f*N+j+k for k in range(STRIDE)]
            for a,mode in enumerate(MODES):
                prompts=[prompt(frame,c) for c in S]*STRIDE
                page,q=w.sample(prompts,[s for s in seeds for _ in S],mode)
                xx,zz=summarize(m,page,q)
                rows[f,:,a*4:(a+1)*4]=xx.view(STRIDE,4,LEN)
                stats[f,:,a*4:(a+1)*4]=zz.view(STRIDE,4,len(BINS)+4,len(MARK))
            page,q=w.sample(['~']*STRIDE,seeds,'STOCK')
            rows[f,:,-1],stats[f,:,-1]=summarize(m,page,q)
            if j==0: note(f'initial slice frame {f+1}/{len(FRAMES)} complete')
        assert (stats>=0).all() and (stats[:,:,:,:6].sum(-1)<=LEN).all()
        torch.save({'paths':rows,'stats':stats,'j':j,'source':gate['source']},path)
        parts[path.name]=sha(path)
        gate.update(parts=parts,after=sha(WEIGHTS),n=j+STRIDE)
        assert gate['after']==SHA and registration()==REG and sha(__file__)==gate['source']
        Path('sampling.json').write_text(json.dumps(gate,ensure_ascii=False,indent=2)+'\n')
        note(f'complete balanced prefix {j+STRIDE}/{N} per frame = {(j+STRIDE)*len(FRAMES)*len(ARMS)} poems; weight check PASS')
    note('DONE sampling')

if __name__=='__main__': make()
