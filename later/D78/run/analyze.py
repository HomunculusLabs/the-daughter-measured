"""D78. From this directory: dpy analyze.py (or --compute followed by --report).
The immutable local D31/kernel.py does the one-position interventions. Census,
independent forward, controls and cue splits here; tables and tests in report.py.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import csv, hashlib, time, os, json
import torch

R = Path(__file__).resolve().parent
assert Path.cwd() == R
D02 = R.parent/'20261224-wave1-D02'
D21 = R.parent/'20261224-wave3-D21'
D31 = R.parent/'20261224-wave4-D31'
WF = Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
design = lambda: hashlib.sha256((R/'PREREG.md').read_bytes().split(b'\n## Deviations')[0]).hexdigest()
WH = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
assert sha(WF)==WH
assert sha(D31/'kernel.py')=='ca60f73e75deccd736f4049dbd7759ec56d245f488137b55b22eb10f2fb6e59a'
assert sha(D21/'sweep.pt')=='663ca06d46bfe981cb0693d7815c8fa49ea72619c44942e935c086be45a89055'
assert sha(D02/'census.tsv')=='ea36c49f6e06910de0a3a8fb04051530c290aaf82ca648cbd01416fdf802d1ad'
assert sha(D31/'own_census.tsv')=='1a7ad6fd7d52c51af860df1a7811f8c0f0fd7d1ee0a927f4e51d443e82e16624'
assert sha(D31/'poems.tsv')=='6dd719d99d5b9d254494f3ab80e9bf17942654b8b3c1f69a885d1f2325d97014'
sys.path.insert(0,str(D31))
import kernel as K  # calls common.load(threads=1) on CPU
sys.path.remove(str(D31))
m, W, sec = K.m, K.W, K.SECOND[0]
F = torch.float64
assert sec.dtype==F and sec.device.type=='cpu' and torch.get_num_threads()==1
H,V,T = K.WIDTH,K.VOC,K.GEN_N
assert (H,V,T,K.TEMP,K.STAR)==(128,384,80,0.85,1)
mx = torch.load(D21/'sweep.pt',map_location='cpu',weights_only=True)['main']['reads'][0]['mx'].clone()
def rows(path):
    with open(path,encoding='utf8') as f:
        return [r for r in csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE) if r['layer']=='0']
oldread = [r for r in rows(D02/'census.tsv') if r['corpus']=='replication']
oldwrite = rows(D31/'own_census.tsv')
assert all([int(r['neuron']) for r in rr]==list(range(H)) for rr in (oldread,oldwrite))
assert all(f'{a:.4f}'==r['max'] for a,r in zip(mx,oldread))
assert all(r['class']==s['read_class_D02'] for r,s in zip(oldread,oldwrite))
assert mx.shape==(H,) and (mx>0).all()
G=lambda seed: torch.Generator().manual_seed(seed)
g=G(78031)
rand=torch.randn(H,20,H,generator=g,dtype=F)
shifts=torch.randperm(H-1,generator=g)[:8]+1
donors=(torch.arange(H)[:,None]+shifts)%H
unit=lambda v:v/v.norm(dim=-1,keepdim=True)
length=sec.T.norm(dim=1)[:,None,None]
dirs=torch.cat((sec.T[:,None],unit(rand)*length,unit(sec.T[donors])*length),dim=1)
assert torch.allclose(dirs.norm(dim=-1),length[...,0],atol=1.e-13,rtol=0)
D=dirs.size(1)
fmt=lambda i: {'\n':'⏎',' ':'␣'}.get(K.V[int(i)],K.V[int(i)])
START=time.monotonic()
def log(s): print(f'[{time.monotonic()-START:.1f}s] {s}',file=sys.stderr,flush=True)

# Counterfactual cross-check that does not use the cached-key implementation.
def plain(ids,j,direction):
    x=m.embed[ids][None]
    for l in (0,1):
        h=K.rms_norm(x); att=0
        for i in (0,1):
            b=f'layers.{l}.heads.{i}'
            att=att+(m._scores(h,b,i).softmax(-1) @ (h@W[b+'.v'].T)) @ W[b+'.o'].T
        x=x+att
        act=(K.rms_norm(x)@W[f'layers.{l}.first'].T).relu()
        if l==0:
            a=act[0,-1,j].clone(); act[0,-1,j]=0
        x=x+act@W[f'layers.{l}.second'].T
        if l==0: x[0,-1]+=a*direction
    h=K.rms_norm(x)
    both=torch.cat([h@m.unembed.T+W['bias'][:len(ids)],m._scores(h,'pointer',2)],-1)[0,-1].softmax(0)
    p=both[:V]+torch.zeros(V,dtype=F).scatter_add(0,ids,both[V:])
    lp=p.log(); lp[1]=-torch.inf
    return (lp/K.TEMP).softmax(0)

def anchor(note):
    lines=(D31/'poems.tsv').read_text(encoding='utf8').splitlines()
    texts=[s.split('\t')[2].replace('⏎','\n').replace('␣',' ') for s in lines]
    ids=torch.tensor([m.encode(t) for t in texts])
    assert ids.shape==(480,T+1) and not (ids==1).any()
    sel=(23,62,25,40); out=torch.zeros(len(sel),V,dtype=F); nn=[0]*len(sel)
    for a in range(0,len(ids),60):
        st=K.states(ids[a:a+60])
        for k,j in enumerate(sel):
            act=st['act0'][:,:,j]
            for p,t in K.by_poem(act>0.1*mx[j]):
                x=K.pushes(0,j,st,p,t,act[p,t],dirs[j,:1]); out[k]+=(x[1]-x[0]).sum(0); nn[k]+=len(t)
    for j,total,n in zip(sel,out,nn):
        old=oldwrite[j]; v=(total/n).clamp(min=0).sort(descending=True,stable=True)
        M=v.values.sum(); S=v.values/M; w=int((S.cumsum(0)<.90-1e-12).sum())+1
        got=[str(n),fmt(v.indices[0]),f'{S[0]:.4f}',str(w),f'{M:.5f}']
        ref=[old[k] for k in ('own_moments','top_char','S1','W90','M')]
        assert got==ref,(j,got,ref)
        note(f'D31 n{j} moments,top,S1,W90,M reproduced: '+','.join(got))
    return set(texts)

def check(st,note):
    ee=torch.zeros(3,dtype=F); pre=[]
    for l in range(0,len(st['ids']),32):
        b=slice(l,l+32); ids=st['ids'][b]; cache={}
        z=m.forward(ids,cache); z[...,1]=-torch.inf
        err1=((z/K.TEMP).softmax(-1)-st['P'][b]).abs().max()
        err2=(cache['layers.0.mlp']-st['act0'][b]).abs().max()
        x=m.embed[ids]; h=K.rms_norm(x); add=0
        for i in (0,1):
            name=f'layers.0.heads.{i}'
            add=add+cache[name]@(h@W[name+'.v'].T)@W[name+'.o'].T
        r=K.rms_norm(x+add); pre.append(r)
        err3=((r@W['layers.0.first'].T).relu()-st['act0'][b]).abs().max()
        ee=torch.maximum(ee,torch.stack((err1,err2,err3)))
    note('stock vs D31 kernel: max abs sampler, activation, reconstructed read errors '+', '.join(f'{v:.3g}' for v in ee))
    assert ee.max()<1.e-9
    g=G(78041); worst=torch.zeros(4,dtype=F)
    for j in torch.randperm(H,generator=g)[:24].tolist():
        inds=torch.nonzero(st['act0'][:,:,j]>.1*mx[j]); p,t=inds[int(torch.randint(len(inds),(1,),generator=g))].tolist()
        d=dirs[j,[0,1,21]]; where=torch.tensor([t]); a=st['act0'][p,where,j]
        got=K.pushes(0,j,st,p,where,a,d)[:,0]
        ref=torch.stack([plain(st['ids'][p,:t+1],j,v) for v in (torch.zeros_like(d[0]),*d)])
        worst=torch.maximum(worst,(got-ref).abs().amax(1))
    note('24 full prefix checks each: off,own,Gaussian,borrowed worst errors '+', '.join(f'{v:.3g}' for v in worst))
    assert worst.max()<1.e-9
    return torch.cat(pre)

def sweep(st,L,note):
    # For just ONE neuron at a time, accumulate signed effects for each current
    # character, retaining only the B (A) exclusion picked on A (B) for controls.
    z=lambda *s:torch.zeros(*s,dtype=F)
    nb=2*L//10
    data=dict(n=z(H,2),tot=z(H,2,D,V),qtot=z(H,D,V),nq=z(H),
              blocks=z(H,nb,V),bn=z(H,nb),fire=z(H,2,V),off=z(H,2,V),
              cue=torch.zeros(H,2,D,dtype=torch.long),omit=z(H,2,D,V),
              cue_y=z(H,2,V),baseline_y=z(H,2,V),test_y=z(H,2,V),
              null=z(H,100,V),meanTV=z(H,2),tvpos=z(H,2,V),
              tv_y=z(H,2,V),qbar=z(H))
    g=G(78071); worst=0.; dr=torch.arange(D); total=0
    for j in range(H):
        a=st['act0'][:,:,j]; keep=a>.1*mx[j]; q=torch.quantile(a[keep],.75); data['qbar'][j]=q
        groups=z(2,V,D,V); events=[]; offres=z(2,V,V); abspos=z(2,V,V)
        for p,t in K.by_poem(keep):
            s=p//L; ch=st['ids'][p,t]; v=a[p,t]
            dist=K.pushes(0,j,st,p,t,v,dirs[j]); worst=max(worst,float((dist[1]-st['P'][p,t]).abs().max()))
            delta=dist[1:]-dist[0:1]; d=delta[0]; total+=len(t)
            groups[s].index_add_(0,ch,delta.transpose(0,1))
            offres[s].index_add_(0,ch,dist[0]); abspos[s].index_add_(0,ch,d.clamp_min(0))
            data['fire'][j,s].index_add_(0,ch,torch.ones_like(v))
            data['blocks'][j,p//10]+=d.sum(0); data['bn'][j,p//10]+=len(t)
            if s==1: events.append(d.clone())
            which=v>=q
            if which.any():
                data['qtot'][j]+=delta[:,which].sum(1); data['nq'][j]+=which.sum()
        nt=data['fire'][j].sum(1); assert (nt>0).all()
        data['n'][j]=nt; data['tot'][j]=groups.sum(1); data['off'][j]=offres.sum(1)
        data['tvpos'][j]=abspos.sum(1); data['meanTV'][j]=abspos.sum((1,2))/nt
        for s in (0,1): # s = discovery split. Recheck on the other split.
            y=data['tot'][j,s].argmax(1); by=groups[s,:,dr,y]
            assert by.shape==(V,D)
            x=by.argmax(0); data['cue'][j,s]=x
            data['omit'][j,s]=groups[1-s,x,dr]
            data['cue_y'][j,s]=by[:,0]; data['test_y'][j,s]=groups[1-s,:,0,y[0]]
            data['baseline_y'][j,s]=offres[1-s,:,y[0]]
            data['tv_y'][j,s]=abspos[1-s,:,y[0]]
        # Uniform random deletions in B; one trajectory per replicate, without replacement.
        b=torch.cat(events); cnt=int(data['fire'][j,1,data['cue'][j,0,0]])
        assert len(b)==int(nt[1]); deleted=z(100,len(b))
        if cnt:
            for w in deleted: w[torch.randperm(len(b),generator=g)[:cnt]]=1
        data['null'][j]=(1-deleted)@b
        assert torch.allclose(data['blocks'][j].sum(0),data['tot'][j,:,0].sum(0),atol=1.e-10,rtol=0)
        assert torch.isfinite(data['tot'][j]).all() and worst<1.e-9
        del groups,offres,abspos,events,by
        if j in (0,3) or (j+1)%8==0: log(f'{j+1}/128 swept, {total} natural firings checked')
    note(f'Natural reinsertion: {total} firings x {D} directions plus off; worst abs error {worst:.4g}; vs stock tolerance 1e-9 PASS')
    assert abs(float(data['tot'].sum(-1).abs().max()))<1.e-9
    return data

def compute():
    checks=[]
    def note(s): checks.append(s); log(s)
    h=sha(WF); des=design()
    note('D78 EIM-1 L0 read × own-moment write census | 20261225-burn-D78')
    note('weights sha256 before: '+h); note('PREREG.md sha256 at start: '+sha(R/'PREREG.md')); note('locked design sha256: '+des)
    note('kernel D31 sha256 '+sha(D31/'kernel.py')+'; D21 maxima source '+sha(D21/'sweep.pt'))
    note(f'CPU {sec.dtype} torch {torch.__version__} threads={torch.get_num_threads()} nice={os.nice(0)}; read-only weights')
    note('D21 maxima vs D02 replication (101..340) max to 4 decimals PASS 128/128; read labels D02 vs D31 PASS 128/128')
    note('78031 Gaussian directions then borrowed shifts: '+str(shifts.tolist())+f'; max norm discrepancy {float((dirs.norm(dim=-1)-length[...,0]).abs().max()):.3g}')
    old=anchor(note)
    L=120 if '--short' in sys.argv else 240
    saved={}
    if L==120:
        note('Preregistered runtime fallback: 480 generated, 240 analyzed (120 per set). First sweep stopped after 16/128 progress marker at 433.2 s; no partial effects used.')
        if (R/'poems.tsv').exists():
            assert sha(R/'poems.tsv')=='a992b6a76ac2570444b6e6d1dd974491e50b5c44d9dac44a2b4e3e71602cfa56'
            note('Original 480 draws checksum PASS; reused stock text: '+sha(R/'poems.tsv'))
            for line in (R/'poems.tsv').read_text(encoding='utf8').splitlines():
                _,seed,text=line.split('\t'); saved[int(seed)]=text.replace('⏎','\n').replace('␣',' ')
            assert len(saved)==480
    starts=(78000001,78000241); poems=[]; lines=[]
    for name,start in zip('AB',starts):
        for seed in range(start,start+L):
            text=saved[seed] if saved else K.poem(m,seed,n=T,temperature=K.TEMP,prompt=K.PROMPT)
            assert text[0]=='~' and len(text)==81 and 1 not in m.encode(text)
            poems.append(text); lines.append(f'{name}\t{seed}\t'+''.join(fmt(i) for i in m.encode(text)))
            if len(poems)%60==0: log(f'{len(poems)} loaded or generated')
        note(f'{name} seeds {start}..{start+L-1}, {L} poems')
    assert len(set(poems))==len(poems) and not old.intersection(poems)
    note(f'{len(poems)} unique stock poems; 0 overlaps D31; prompt ~, temperature 0.85, 80 draws, positions 0..79, {len(poems)*T} positions')
    (R/'scored.tsv').write_text('\n'.join(lines)+'\n',encoding='utf8')
    (R/'poem.txt').write_text(K.poem(m,20261225,n=T,temperature=K.TEMP,prompt='~')+'\n',encoding='utf8')
    note('poem.txt seed 20261225 outside both halves; scored.tsv sha256 '+sha(R/'scored.tsv'))
    st=K.states(torch.tensor([m.encode(t) for t in poems]))
    inputs=check(st,note); data=sweep(st,L,note)
    data.update(pre=inputs,ids=st['ids'],act=st['act0'],maxima=mx,labels=[r['class'] for r in oldread],oldwrite=oldwrite,
                vocab=[fmt(i) for i in range(V)],donors=donors,design=des,weights=h,poemhash=sha(R/'scored.tsv'))
    assert sha(WF)==h==WH and design()==des
    note('compute end weights sha256 '+sha(WF)+'; design unchanged PASS')
    data['checks']=checks
    torch.save(data,R/'measures.pt'); log('measures.pt saved')
    return data

if __name__=='__main__':
    if '--report' in sys.argv:
        data=torch.load(R/'measures.pt',map_location='cpu',weights_only=True)
    else:
        data=compute()
    assert data['design']==design() and data['weights']==sha(WF)==WH and data['poemhash']==sha(R/'scored.tsv')
    if '--compute' not in sys.argv:
        data['first']=W['layers.0.first']
        from report import report
        report(data)
        assert data['design']==design() and data['weights']==sha(WF)==WH
        print('weights sha256 after:',sha(WF)); print('locked design sha256 after:',design()); print('Weights and design unchanged: PASS')
