"""D194-v: replay stock texts and rederive every template from the registration."""
import sys
sys.dont_write_bytecode=True
import json,hashlib,random,os,itertools,math,csv
from collections import Counter,defaultdict
from pathlib import Path
import torch
import torch.nn.functional as fn
sys.path.insert(0,str(Path.cwd().parents[1]))
from tools.common import load,ROOT,WDIR
from daughter import rms_norm
src=Path('../20261227-burn-D194')
weights=Path(WDIR)/'model.safetensors'
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
digest=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
logtext=(src/'output.txt').read_text()
start=194270001
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.set_grad_enabled(False)
def log(*a):
    print(*a,flush=True)
    with open('output.txt','a') as fp:print(*a,file=fp)

def model():
    assert digest(weights)==expected
    m=load(threads=1)
    assert torch.get_num_threads()==1 and m.embed.dtype==torch.float64 and not m.embed.is_cuda
    log('Using dpy',torch.__version__,'threads',torch.get_num_threads(),'nice',os.nice(0),m.embed.dtype,m.embed.device)
    return m

def provenance():
    log('D194-v | Independent implementation; same underlying model family as original worker. Verification only.')
    log('Verifier PREREG.md',digest('PREREG.md'),'sample.py',digest('sample.py'))
    original=Path('PREREG.md').read_text().split('\n### 2026-12-27 verifier roundoff')[0]
    assert hashlib.sha256(original.encode()).hexdigest()=='672d2cd70edd2e8dd738434f73a4b79d995daf2e594917ac4966498ca07d41ec'
    log('Weights start',digest(weights))
    assert digest(weights)==expected and logtext.count(expected)==2 and digest(Path(ROOT)/'daughter.py') in logtext
    snap={f.name:digest(f) for f in sorted(src.iterdir())}
    for f,h in snap.items():log('Worker source',f,h)
    Path('snapshot.json').write_text(json.dumps(snap))
    locked=[snap[k] for k in ['forecast.tsv','PREREG.md','analyze.py']]
    assert [x.split()[1:] for x in logtext.splitlines() if x.startswith(('FORECAST_LOCK ','FORECAST_END '))]==[locked,locked]
    assert all(snap[k] in logtext for k in ['poem.txt','outcomes.tsv'])
    assert logtext.index('Runtime --forecast-only')<logtext.index('FORECAST_LOCK')<logtext.index('Runtime --reveal')<logtext.index('outcomes.tsv rows')<logtext.index('FORECAST_END')
    for f in ('PREREG.md','analyze.py','forecast.tsv','outcomes.tsv','output.txt','brief.md'):
        log('mtime ns',f,(src/f).stat().st_mtime_ns)
    pr=(src/'PREREG.md').read_text()
    stem=pr.split('### 2026-12-27')[0].rstrip()
    cand=[hashlib.sha256((stem+'\n'*k).encode()).hexdigest() for k in range(3)]
    log('Original prereg matches entire pre-amendment prefix with trailing newline count(s)',[i for i,h in enumerate(cand) if h in pr], [h for h in cand if h in pr])
    assert any(h in pr for h in cand)
    assert 'Actual balanced SD 0.0036907' in (src.parent/'20261227-burn-D124/output.txt').read_text()
    log('D124 SD 0.0036907 -> 0.36907 pp. 5%/80% MDE at n=768 (balanced / error SD 0.20 / paired SD 0.25):',*[f'{2.8*v/math.sqrt(768):.6f}' for v in (.36907,.2,.25)])

def generate(m,seeds):
    # Fused projections per block. All random draws below independently rechecked
    # against stock forward at every position on the returned candidate text.
    n=len(seeds); W=m.W
    def generators():return [torch.Generator().manual_seed(s) for s in seeds]
    rng=generators(); ids=torch.zeros((n,80),dtype=torch.long)
    tags=[f'layers.{l}.heads.{j}' for l in range(2) for j in range(2)]+['pointer']
    mats={t:torch.cat([W[t+'.'+a] for a in ('qk' if t=='pointer' else 'qkv')]) for t in tags}
    K={t:torch.zeros((n,80,128)) for t in tags}; V={t:torch.empty_like(K[t]) for t in tags[:-1]}
    def scores(h,t,k,u):
        blocks=fn.linear(h,mats[t]).split(128,dim=-1)
        K[t][:,u+1,:64]=blocks[1][:,:64]; K[t][:,u,64:]=blocks[1][:,64:]
        if t in V: V[t][:,u]=blocks[2]
        return torch.bmm(blocks[0].unsqueeze(1),K[t][:,:u+1].mT).squeeze(1)/math.sqrt(128)+W[f'position.{k}'][u,:u+1]
    proposal=[]
    for u in range(79):
        state=m.embed[ids[:,u]]
        for l in range(2):
            h=rms_norm(state); delta=[]
            for j in range(2):
                t=tags[2*l+j]; probs=scores(h,t,j,u).softmax(-1)
                context=torch.bmm(probs[:,None],V[t][:,:u+1]).squeeze(1)
                delta.append(fn.linear(context,W[t+'.o']))
            state=state+sum(delta)
            state+=fn.linear(fn.relu(fn.linear(rms_norm(state),W[f'layers.{l}.first'])),W[f'layers.{l}.second'])
        h=rms_norm(state)
        # Merge exp scores directly; total drops out at temperature scaling.
        raw=fn.linear(h,m.unembed,W['bias'][u]).exp()
        raw.scatter_add_(1,ids[:,:u+1],scores(h,'pointer',2,u).exp())
        raw[:,1]=0
        nextp=(raw.log()/.85).softmax(-1); proposal.append(nextp)
        ids[:,u+1]=torch.cat([torch.multinomial(p,1,generator=g) for g,p in zip(rng,nextp)])
    stock=m.forward(ids[:,:79]); stock[:,:,1]=-torch.inf; probs=(stock/.85).softmax(-1)
    mx=(probs-torch.stack(proposal,dim=1)).abs().max().item()
    assert mx<1e-10
    for i,g in enumerate(generators()):
        draws=torch.cat([torch.multinomial(p,1,generator=g) for p in probs[i]])
        assert torch.equal(draws,ids[i,1:])
    return [m.decode(seq) for seq in ids.tolist()],mx

han=lambda c:0x4e00<=ord(c)<=0x9fff
roles=('AABB','BBAA','BAAB','ABBA')
def make(seed,label,s,p,q,i,j,ab):
    x=s[-1]; slots=[p+1,q+1,i,j]; texts=[]
    for layout in roles:
        repl=dict(zip(slots,layout.translate(str.maketrans('AB',ab))))
        y=''.join(repl.get(z,c) for z,c in enumerate(s)); texts.append(y)
        assert y[-10:]==s[-10:] and ab[0] in y[-10:-1] and ab[1] in y[-10:-1]
        assert [a for a,c in enumerate(y) if c==x]==[p,q,len(s)-1]
        assert x!=y[i-1]!=y[j-1]!=x
        for k in [1,2,3]:
            def suffix(v):return sum(v[a:a+k]==v[-k:] for a in range(len(v)-k))
            assert suffix(s)==suffix(y)
        assert Counter(y)==Counter(texts[0]) and all(y.rindex(c)==texts[0].rindex(c) for c in set(y))
    for a,b,c,d in zip(*texts):assert sorted((a,b))==sorted((c,d))
    for a,b in zip(texts[:2],texts[2:]):
        assert {k for k,zz in enumerate(zip(a,b)) if zz[0]!=zz[1]}=={p+1,i}
        if label!='main':assert [k for k in range(q+2) if a[k]!=b[k]]==[p+1]
    return [seed,label,s,p,q,i,j,ab,texts]

def select(pages):
    cases=[]; seen=Counter()
    def allowed(s,it):
        return [(i,j) for i,j in itertools.permutations([k for k in it if han(s[k])],2) if abs(i-j)>=4 and s[i-1]!=s[j-1]]
    for seed,s in enumerate(pages,start):
        if seen['main']==768:break
        seen['screened']+=1
        opts=[]; pos=defaultdict(list)
        for u,x in enumerate(s):
            occ=pos[x]; occ.append(u)
            if not han(x) or len(occ)!=3 or u<36:continue
            p,q,_=occ
            if q-p<6 or u-q<11 or not (han(s[p+1]) and han(s[q+1])):continue
            ab=sorted(set(filter(han,s[u-9:u])))
            spares=allowed(s,[i for i in range(1,q-3) if abs(i-p)>3 and s[i-1]!=x])
            if len(ab)>=2 and spares:opts.append((u,p,q,ab,spares))
        if not opts:continue
        r=random.Random(seed+1940000000); u,p,q,choices,spares=r.choice(opts)
        ab=''.join(r.sample(choices,k=2)); i,j=r.choice(spares)
        main=make(seed,'main',s[:u+1],p,q,i,j,ab)
        if s[:u+1] in main[-1][:2]:seen['exact_main']+=1;continue
        cases.append(main); seen['main']+=1
        x=s[u]; pool=[s[k] for k in range(1,80) if k not in range(u-9,u) and s[k] not in {x,'~'}]
        if len(pool)<55:seen['gap_no_text']+=1;continue
        a,b,c,d,e,f=(''.join(pool[j:k]) for j,k in [(0,5),(5,9),(9,11),(11,35),(35,39),(39,55)])
        E=b+x+ab[0]+c; endings=e+x+ab[1]+f+s[u-9:u+1]
        vs=['~'+a+part+endings for part in [d+E,E+d]]
        pairs=allowed(vs[0],range(47,60))
        if not pairs:seen['gap_no_spares']+=1;continue
        i,j=random.Random(seed+1941000000).choice(pairs)
        gap=[make(seed,name,z,p,42,i,j,ab) for name,z,p in zip(['short','long'],vs,[34,10])]
        if any(s[:70] in z[-1][:2] for z in gap):seen['exact_gap']+=1; continue
        for a,b in zip(gap[0][-1],gap[1][-1]):
            assert a[38:]==b[38:] and a[:6]==b[:6] and a[6:30]==b[14:38] and a[30:38]==b[6:14]
            assert a.rindex('~')==b.rindex('~') and '~' not in a[1:-10] and Counter(a)==Counter(b)
        if vs[0].rindex('~')!=0:seen['protected_tilde']+=1
        cases.extend(gap); seen['paired']+=1
    log('First eligible prefix sample',dict(seen))
    assert seen['main']==768 and seen['screened']==1372 and seen['paired']==761
    assert seen['gap_no_text']==5 and seen['gap_no_spares']==2 and seen['protected_tilde']>0
    for panel in ('main','short','long'):
        block=[r for r in cases if r[1]==panel]; assert len(set(r[0] for r in block))==len(set(r[2] for r in block))==len(block)
        span=lambda seq:(min(seq),max(seq))
        log(panel,'n',len(block),'unique X',len({r[2][-1] for r in block}),'old gaps',span([r[4]-r[3] for r in block]),'t',span([len(r[2])-1 for r in block]),'q',span([r[4] for r in block]))
    mixed={v for r in cases for v in r[-1][2:]}; U={v for r in cases for v in r[-1][:2]}
    # Check prefixes of *all* mixed pages too, not just complete mixed prompts.
    assert len(mixed)==len(U)==2*len(cases)
    overlaps=lambda a:sum(s[:k] in U for s in a for k in range(37,len(s)+1))
    assert overlaps(pages)==overlaps(mixed)==0
    log('PASS templates',len(cases),'distinct mixed',len(mixed),'distinct held out',len(U),'U overlap with any prefix in stock draws or mixed inputs 0')
    return cases

def main():
    provenance(); m=model(); pages=[]; maxerr=0.
    for s in range(start,start+1376,32):
        batch,err=generate(m,range(s,s+32)); pages.extend(batch); maxerr=max(err,maxerr)
    for i in [0,1,1371,1375]:assert m.generate('~',79,.85,start+i)==pages[i]
    log('Stock ~ + 79 at 0.85 seeds',start,'to',start+len(pages)-1,'stock draw matches',len(pages)*79,'worst probability difference',maxerr,'direct generate matches 4/4')
    cases=select(pages)
    Path('templates.json').write_text(json.dumps(cases,ensure_ascii=False))
    log('Local replay templates sha256',digest('templates.json'),'first seed',cases[0][0],cases[0][2][-1],cases[0][7])
    assert m.generate('~',80,.85,20261227)==(src/'poem.txt').read_text()
    log('Separate poem seed 20261227 matches stock exactly; weights after sampling',digest(weights));assert digest(weights)==expected
if __name__=='__main__':main()
