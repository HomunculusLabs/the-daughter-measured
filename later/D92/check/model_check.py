"""D92-v: stock, uncached, teacher-forced verification. No code imported from D92."""
import sys
sys.dont_write_bytecode=True
import collections, hashlib, random, json, gzip, math, time, csv, os, itertools
from pathlib import Path
here=Path(__file__).resolve().parent
assert Path.cwd()==here
D=here.parent/'20261225-burn-D92'
sys.path.insert(0,str(here.parents[1]))
from tools.common import load, WDIR
import torch
start=time.monotonic()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
weights=Path(WDIR)/'model.safetensors'
wanted='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
seed=92000001
fit='妳你她我他汝吾們'; pro=fit+'君'; marks='~＊。，？！ \n'
old='何亦未之與此若猶而兮於者'; new='那呢啊就沒吧個很啦哪怎嘛'
cues='你的名 我聽 我記 我喜 花 明 一 白 甚 眼 春 今 梨 冬 我想 你愛'.split()
targets='字見得歡兒月年髮麼淚風夜花天你我'

def setup():
    assert sha(weights)==wanted
    torch.set_grad_enabled(False)
    m=load(threads=1)
    assert torch.get_num_threads()==1 and m.embed.device.type=='cpu'
    assert set(old+new+pro+marks+targets+''.join(cues))<=set(m.vocab)
    E=m.embed
    X=E[m.encode(fit)]; Z=X-X.mean(0)
    e,U=torch.linalg.eigh(Z@Z.T)
    v=Z.T@U[:,-1]/e[-1].sqrt()
    if float(Z[fit.index('我')]@v)<0: v=-v
    C=(E-X.mean(0))@v
    var=100*float(e[-1]/e.sum())
    assert round(var,1)==28.9 and [round(float(C[m.id[u]]),2) for u in '吾我君']==[-.65,.26,-.51]
    tag=''.join(c for i,c in enumerate(m.vocab) if m.W['descriptors'][85][i]>.30)
    assert set(tag)==set('侯之何無汝兮昔吾未亦君猶今誰也')
    print('stock SHA256',sha(weights),'D03 gram eigensolve',f'{var:.1f}%','row 85',tag,'input-shift only; CPU',torch.get_num_threads(),'nice',os.nice(0))
    print('PC1 centered',*(c+f'{float(C[m.id[c]]):+.2f}' for c in pro))
    axes={'':v}; standins={}
    s=random.Random(92032); g=torch.Generator().manual_seed(92031)
    for j in range(39):
        r=torch.randn(128,dtype=E.dtype,generator=g)
        axes['I%02d'%j]=r/torch.linalg.vector_norm(r)
        picks=''
        for c in fit:
            choices=''.join(z for z in m.vocab if z not in picks+marks+pro and abs(m.id[c]-m.id[z])<=20)
            picks+=s.choice(choices)
        key='G%02d'%j
        standins[key]=picks
        A=E[m.encode(picks)]; A=A-A.mean(0)
        # Gram eigenvector independent of SVD, match SVD sign only to identify saved corpus labels.
        l,u=torch.linalg.eigh(A@A.T); d=(u[:,-1]@A)/l[-1].sqrt()
        orientation=float(d@torch.linalg.svd(A,full_matrices=False).Vh[0]); assert 1-abs(orientation)<1.e-11
        axes[key]=d if orientation>0 else -d
    assert all(abs(float(t.norm())-1.)<1.e-11 for t in axes.values())
    with (D/'controls.tsv').open() as f:
        table=list(csv.DictReader(f,delimiter='\t'))
        assert len(table)==79 and {u['direction']:u['standins'] for u in table if u['standins']}==standins
    embeddings={'B':E,'O':E-.2*v,'M':E+.2*v}
    for label,sign in [('O',-1),('M',1)]:
        for size in (1,4): embeddings[label+str(size)]=E+(sign*size/10)*v
        for k,which in [('pr',True),('non',False)]:
            mask=torch.tensor([(c in pro)==which for c in m.vocab])
            e2=E.clone(); e2[mask]=embeddings[label][mask]; embeddings[label+k]=e2
    for key,r in axes.items():
        if key:
            embeddings[key+'O']=E-.20*r; embeddings[key+'M']=E+.20*r
    texts=collections.defaultdict(list)
    with gzip.open(D/'corpus.jsonl.gz','rt') as f:
        for rec in f:
            k,i,t=json.loads(rec)
            assert i==seed+len(texts[k]) and t[0]=='~' and len(t)==65 and '＊' not in t
            texts[k].append(t)
    assert set(texts)==set(embeddings)-{'Opr','Mpr','Onon','Mnon'}
    assert sum(map(len,texts.values()))==36096
    return m,embeddings,texts,tag

def p(logp):
    logp[...,1]=-math.inf
    return torch.softmax(logp/.85,dim=-1)

def replay(m, texts, selected):
    # Every alleged next draw is checked against stock forward on exactly its prefix.
    # By induction from the fixed prompt, a matching sequence is a generated sequence.
    for i in range(0,len(selected),32):
        idx=selected[i:i+32]
        rows=torch.tensor([m.encode(texts[j]) for j in idx])
        pred=p(m.forward(rows[:,:-1]))
        for u,j in enumerate(idx):
            gen=torch.Generator().manual_seed(seed+j)
            # Single-draw torch.multinomial in stock consumes the stream in time order.
            got=torch.multinomial(pred[u],1,generator=gen).view(-1)
            if not torch.equal(got,rows[u,1:]):
                gen.manual_seed(seed+j)
                got=torch.cat([torch.multinomial(row,1,generator=gen) for row in pred[u]])
                assert torch.equal(got,rows[u,1:]),('replay mismatch',j,torch.where(got!=rows[u,1:]))
    return len(selected)

def run():
    out=Path('model.txt').open('w',buffering=1); sys.stdout=out
    m,arms,T,tag=setup()
    pages=torch.tensor([m.encode(t[:-1]) for t in T['B'][:128]])
    assert pages.shape==(128,64)
    elig=torch.tensor([[set(t[:i+1]).isdisjoint(pro) for i in range(64)] for t in T['B'][:128]])
    print('Fixed 128 x 64 =',pages.numel(),'prefix occasions; no pronoun yet',int(elig.sum()))
    baseline=torch.cat([p(m.forward(x)) for x in pages.split(32)])
    assert m.generate('~',80,.85,20261225)+'\n'==(D/'poem.txt').read_text()
    print('Stock ritual 20261225 OK')
    direct={'B':[0,1,2,127,191,1535],'O':[0,127,191,1535],'M':[0,127,191,1535], 'G09O':[191],'I25M':[191]}
    for k,ix in direct.items():
        m.embed=arms[k]
        for i in ix: assert m.generate('~',64,.85,seed+i)==T[k][i], (k,i)
    print('Direct stock generate matched on:', {k:len(v) for k,v in direct.items()})
    # Use original tensors only to check agreement AFTER independently computing each arm.
    original=torch.load(D/'measurements.pt',weights_only=True,map_location='cpu')
    assert original['meta']['prereg']==sha(D/'PREREG.md')
    assert set(original['fixed'])==set(arms) and set(original['cues'])==set(T)
    id1=m.encode(old); id2=m.encode(new); out_ids=m.encode(''.join(c for c in old if c not in tag))
    def compact(f):
        return torch.stack([f[:,q].sum(1) for q in [id1,id2,out_ids]],dim=1).tolist()
    def ratio(x,y):return (x[:,id1].sum()/x[:,id2].sum() / (y[:,id1].sum()/y[:,id2].sum())).item()
    def checkcue():
        # Unpadded group by length to eliminate any possible prompt alignment issue.
        prob=torch.empty((16,16),dtype=torch.double)
        for size in set(map(len,cues)):
            idx=[z for z,u in enumerate(cues) if len(u)==size]
            q=torch.tensor([m.encode('~'+cues[z]) for z in idx])
            prob[idx]=p(m.forward(q)[:,-1])[:,m.encode(targets)]
        odds=prob.diag()[:,None]*prob.diag()[None,:]/(prob*prob.T)
        odds=odds[torch.triu(torch.ones_like(odds,dtype=torch.bool),diagonal=1)]
        return int((odds>1).sum())+.5*int((odds==1).sum()),float(torch.log(odds).mean()),prob.log()
    full={}; nop={}; tv={}; cue={}; err=0.; checks={}
    for count,(a,E) in enumerate(arms.items(),1):
        m.embed=E
        # modest memory batches; last input is the penultimate symbol, no prefix off-by-one
        probs=torch.cat([p(m.forward(x)) for x in pages.split(32)])
        F=probs.sum(dim=1); no=(probs*elig[...,None]).sum(1)
        variation=(probs-baseline).abs().sum((1,2))/(2*64)
        full[a]=F; nop[a]=no; tv[a]=float(variation.mean())
        if a in T:
            w,b,c=checkcue()
            cue[a]=[w,b]
            err=max(err,float((c-original['cues'][a]).abs().max()))
        for ref,calc in [('tot',F),('no',no),('tv',variation)]:
            err=max(err,float((original['fixed'][a][ref]-calc).abs().max()))
        assert err<1.e-9,(a,err)
        if a in T:
            # Start by covering the common 192 seeds for the main three. Sample every other condition.
            idx=list(range(192)) if len(a)==1 else [0,13,63,127,173,191]
            checks[a]=replay(m,T[a],idx)
        if len(a)==1:
            print('Arm',a,'OLD NEW',f'{F[:,id1].sum():.3f}',f'{F[:,id2].sum():.3f}', 'TV',f'{tv[a]:.4f}','cue wins',cue[a][0],'/120 margin',f'{cue[a][1]:.4f}','replayed',checks[a])
        if count==11:
            print('Independent ratio on all fixed:',f"{ratio(full['O'],full['M']):.3f}",'only pronoun',f"{ratio(full['Opr'],full['Mpr']):.3f}",'all except pronoun',f"{ratio(full['Onon'],full['Mnon']):.3f}",'no pronoun yet',f"{ratio(nop['O'],nop['M']):.3f}")
        if count==11 or count%20==0 or count==len(arms):
            print('Checkpoint',count,'/',len(arms),'max absolute diff',f'{err:.3g}','seconds',round(time.monotonic()-start,2))
            results={'fixed':{a:compact(z) for a,z in full.items()},'tv':tv,'cue':cue,'checks':checks,'err':err}
            Path('partial.json').write_text(json.dumps(results))
    assert sha(weights)==wanted
    Path('partial.json').replace('model.json')
    print('Replayed full sequences',sum(checks.values()),'in',len(checks),'arms, including all matching 192-seed primary direction draws. All stock forward fixed controls and cue checks passed.')
    print('SHA256 end',sha(weights),'MODEL CHECK PASS')
    sys.stdout=sys.__stdout__; out.close(); print('See model.txt')
if __name__=='__main__': run()
