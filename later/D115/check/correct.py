"""Create derivative of panel.pt. Change only the two auxiliary ess5 matches. Validate the filing texts and unaltered sidecars. Run via dpy after audit.py."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import itertools, re, os, hashlib, torch, shutil, io
here=Path.cwd(); assert here==Path(__file__).resolve().parent and here.name=='20261227-burn-D115-v'
assert os.nice(0)>=15
torch.set_num_threads(1)
root=here.parent/'20261227-burn-D115'; assert root.resolve()!=here
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:torch.load(p,weights_only=True,map_location='cpu')
base=Path('output.txt').read_text().split('BEGIN CORRECTION')[0]
assert 'Numeric audit PASS.' in base and sha('rederived.pt') in base and sha('ess.pt') in base
study=(root/'output.txt').read_text(); source=load(root/'panel.pt'); hashes=load('rederived.pt')['hashes']
for f,h in hashes.items():assert sha(f)==h
out=io.StringIO()
def note(*a):print(*a,file=out);print(*a)
note('BEGIN CORRECTION D115-v',sha(__file__))
keys=source['order']; anchors=load('ess.pt'); K=384; T=source['T']; N=source['N']
assert len(keys)==38 and keys[0]=='mass' and N==1024 and T==80
keys2=list(itertools.product(range(2),repeat=2))
stats=['\t'.join(['writer','history','status','common_fraction','strata',*keys])]
for g in (0,1):
    bins=f'pooled{g}.pt'; assert sha(bins) in base
    pooled=load(bins); sumw=pooled[:,:,0]; sumsq=pooled[:,:,-1]
    z=(sumw.square()/sumsq).nan_to_num(); supported=(z>=5).all(0).all(0)
    edge=((z-5).abs()<1e-10).any(0).any(0) & (z>=5-1e-10).all(0).all(0)
    # A near-threshold float is NOT a sufficient reason to keep a cell.
    # Certify equality by counting eligible rows and checking all causal
    # prefixes are identical; positive q then has exactly the same value.
    for t,j in edge.nonzero().tolist():
        for h,u in ((z[:,:,t,j]-5).abs()<1e-10).nonzero().tolist():
            pre=source['ids'][g,h][:,:t+1]
            eligible=pre[(pre==j).any(-1)==bool(u)]
            assert j!=1 and len(eligible)==5 and (eligible==eligible[0]).all()
            assert f"prefixes 5 unique 1" in base
            assert (z[:,:,t,j]>=5-1e-10).all()
    accept=supported|edge
    common=sumw.amin((0,1))*accept
    rows={}
    for idx in keys2:
        # Reweight over (step,id), including the certified equality strata.
        factor=torch.zeros_like(common)
        factor[accept]=common[accept]/sumw[idx][accept]
        means=(pooled[idx][:-1]*factor).sum((-1,-2))/common.sum()
        assert torch.isfinite(means).all() and abs(float(means[0])-1)<1e-12
        rvals=means.tolist(); rows[idx]=means
        for r in '01':
            assert abs(sum(rvals[keys.index(k+r)] for k in ['wD','wC','wS','none','tie'])-1)<1e-10
        stats.append('\t'.join(map(str,[g,idx[0],['first','repeat'][idx[1]],float(common.sum()/(N*T)),int(accept.sum()),*rvals])))
    frac=float(common.sum()/(N*T)); n=int(accept.sum())
    cold_difference=rows[1,1]-rows[1,0]
    dw=100*float(cold_difference[keys.index('wD1')]-cold_difference[keys.index('wD0')])
    dc=float(cold_difference[keys.index('hC1')]-cold_difference[keys.index('hC0')])
    assert dw>0 and dc<0
    orig=source['matched'][g]['pool','ess5']; assert orig[0]==anchors[g][0] or abs(orig[0]-anchors[g][0])<1e-12
    assert n>orig[1]
    s=f'Kish inclusive including exact equality support {n} overlap % {100*frac:.9f} cold repeat-first R-on minus R-off: D pp {dw:+.7f} C nat {dc:+.7f}'
    assert s in base
    note('writer',g,'old support',orig[1],f'old overlap {orig[0]*100:.4f}%',s)
    source['matched'][g]['pool','ess5']=(frac,n,rows)
source['verification']={'input_panel_sha256':sha(root/'panel.pt'),'correction_script':sha(__file__),'change':'Only pooled ess5 matches: include exact five-prefix equal-weight cells at cutoff. plan and code are original source identifiers.'}
torch.save(source,'panel.pt'); Path('ess5.tsv').write_text('\n'.join(stats)+'\n')
new=load('panel.pt'); old=load(root/'panel.pt')
def identical(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(identical(v,b[k]) for k,v in a.items())
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(identical(v,w) for v,w in zip(a,b))
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    return a==b
assert identical(new,source)
del new['verification']
for g in range(2):
    for obj in [old,new]:obj['matched'][g].pop(('pool','ess5'))
assert identical(old,new)
note('All non-Kish fields identical. Derivative panel.pt',sha('panel.pt'),'ess5.tsv',sha('ess5.tsv'))
for src in sorted([*root.glob('pages-*.jsonl.gz'),root/'poem.txt',root/'followups.json']):
    dst=here/src.name
    if not dst.exists():shutil.copyfile(src,dst)
    assert sha(dst)==sha(src); note('unchanged sidecar',dst.name,sha(dst))
pattern=r'[+-]?\d+(?:\.\d+)?(?:/\d+)?'
for path in ('brief.md','corrected_index_line.txt'):
    text=Path(path).read_text(); tokens=re.findall(pattern,text)
    assert all(t in base and t in study for t in tokens)
    assert 'PARTIALLY SUPPORTED' in text and '3/4' in text
    if path=='brief.md':
        assert re.findall('^## (.+)$',text,re.M)==['Verified','What it means','Open questions','Verification']
        assert text.startswith((root/'brief.md').read_text().split('## Verified')[0])
        assert '+0.2186 [+0.2075, +0.2297]' in text and 'hD=+0.2186 [+0.2075, +0.2297]' in study.splitlines()[150]
        assert 'replayed all 327680 draws' in text and 'paths 4096 draws 327680' in base
    else:assert len(text.splitlines())==1
    note('Corrected filing',path,sha(path),'greppable mentions',len(tokens))
for f,h in hashes.items():assert sha(f)==h
note('Study/source immutability and derivative validation PASS. Filing verdict FIX; science PARTIALLY SUPPORTED 3/4.')
Path('output.txt').write_text(base+out.getvalue())
