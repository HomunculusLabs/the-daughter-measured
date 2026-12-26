"""D60-brief-v independent offline tensor and corpus replay. No imports from D60.
Run in the verifier directory via the campaign dpy wrapper. File outputs are receipts only.
"""
import sys
sys.dont_write_bytecode=True
import os, re, json, math, hashlib, gzip, zipfile, base64, warnings, contextlib
from pathlib import Path
from collections import Counter
warnings.filterwarnings('ignore',message='Failed to initialize NumPy.*')
import torch
from safetensors.torch import load_file
from safetensors import safe_open
HERE=Path.cwd()
assert HERE.name=='20261225-burn-D60-brief-v'
LANE=HERE.parents[1]
sys.path.insert(0,str(LANE))
from tools.common import load, WDIR, Daughter
PIN='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
W=Path(WDIR)/'model.safetensors'
R=HERE.parent/'20261225-xmas-D60'; M=R/'mirror'
S=Path('Sources')
V=S/'weights/model.safetensors'; P=S/'sampler/sampler-page.html'
B=M/'baylikestempura--daughter-step-400'; A=B/'daughter.npz'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()

def npy(z):
    # Narrow, independent NPY v1 reader. Require a plain C-contiguous, two-dimensional <f4 matrix.
    out={}
    with zipfile.ZipFile(z) as bundle:
        for info in bundle.infolist():
            key=info.filename.removesuffix('.npy')
            assert key not in out and key!=info.filename
            with bundle.open(info) as f:
                assert f.read(8)==b'\x93NUMPY\x01\x00'
                title=f.read(int.from_bytes(f.read(2),'little')).decode('ascii')
                assert re.search(r"'descr':\s*'<f4'",title) and re.search(r"'fortran_order':\s*False",title)
                rows,cols=map(int,re.search(r"'shape':\s*\((\d+),\s*(\d+)\)",title).groups())
                raw=bytearray(f.read()) # full member read also verifies CRC
                assert len(raw)==rows*cols*4
                out[key]=torch.frombuffer(raw,dtype=torch.float32).view(rows,cols)
        assert bundle.testzip() is None
    return out

def bitdiff(a,b):
    if set(a)!=set(b) or any(a[k].shape!=b[k].shape or a[k].dtype!=b[k].dtype for k in a): return None
    return {k:int(torch.count_nonzero(a[k].contiguous().view(torch.int32)!=b[k].contiguous().view(torch.int32))) for k in sorted(a)}

def check_files():
    assert sys.byteorder=='little'
    torch.set_num_threads(1)
    stock=load(threads=1)
    print('CPU, torch threads',torch.get_num_threads(),'nice',os.nice(0))
    h=load_file(W,device='cpu'); n=npy(A)
    assert all(t.dtype==torch.float32 and t.isfinite().all() for t in h.values())
    with safe_open(W,framework='pt') as f: print('Uploader metadata (not sampler data):',f.metadata())
    assert sha(V)==PIN and V.read_bytes()==W.read_bytes()
    print('vault identical; distinct containers: H sha256',sha(W),'M sha256',sha(A)); assert sha(W)!=sha(A)
    pj=P.read_text(); print('sampler sha256',sha(P)); assert sha(P) in (S/'SHA256SUMS.txt').read_text() and sha(P) in (M/'cards/models--Sauers--daughter-eim1.md.txt').read_text()
    assert pj.count('const packed =')==pj.count('const meta =')==pj.count('atob(packed)')==1
    blob,=re.findall(r"const packed\s*=\s*'([^']+)'",pj)
    assert re.findall(r'[a-zA-Z0-9+/=]{400,}',pj)==[blob]
    payload=base64.b64decode(blob,validate=True)
    meta,_=json.JSONDecoder().raw_decode(pj.partition('const meta = ')[2]); mmeta=json.loads((B/'daughter.json').read_bytes())
    print('sampler tables:',len(meta['weights']),'payload bytes:',f'{len(payload):,}','packed sha256',hashlib.sha256(payload).hexdigest())
    assert meta==mmeta and set(meta)=={'page','c','weights'} and 'step' not in meta['c']
    assert list(meta['page'])==stock.vocab and stock.c==meta['c'] and len(set(stock.vocab))==len(stock.vocab)==384
    print('Vocabulary/order and settings equal:',len(stock.vocab),meta['c'])
    keys,shapes=zip(*meta['weights']); assert len(set(keys))==len(keys)
    elements=[math.prod(shape) for shape in shapes]
    # Split whole packed int32 stream with torch; compare bits, not Python rounded floats.
    chunks=torch.frombuffer(bytearray(payload),dtype=torch.int32).split(elements)
    page={key:b.view(torch.float32).reshape(s) for key,s,b in zip(keys,shapes,chunks,strict=True)}
    dp=bitdiff(h,page); dn=bitdiff(h,n); assert dp==dn==bitdiff(page,n) and dp is not None
    for k in keys:
        print('tensor',k,tuple(h[k].shape),str(h[k].dtype),'H vs sampler / H vs mirror differing words',dp[k],dn[k])
    total=sum(x.numel() for x in h.values()); nmatch=sum(c==0 for c in dn.values())
    print(f'H vs sampler & H vs NPZ: {nmatch} of {len(h)} tensors, {sum(dn.values())} of {total:,} numbers differ; leftover bytes {len(payload)-4*total}')
    assert nmatch==len(h)==31 and total==638976 and len(payload)==4*total
    pert={**n,'layers.1.first':n['layers.1.first'].clone()}; pert['layers.1.first'].view(torch.int32)[0,0]^=1
    d=bitdiff(h,pert); assert sum(d.values())==d['layers.1.first']==1
    print('negative control: one least-significant bit flipped ->',sum(d.values()),'mismatch in layers.1.first')
    missing=dict(n); del missing['bias']; reshaped={**n,'bias':n['bias'].T.contiguous()}
    assert bitdiff(h,missing) is None and bitdiff(h,reshaped) is None
    print('negative controls rejected: omitted bias, transposed bias')
    # Causal specificity: same shapes, keys and global bag of bytes, wrong head mapping.
    k0,k1='layers.0.heads.0.q','layers.0.heads.1.q'; wrong={**n,k0:n[k1],k1:n[k0]}
    d=bitdiff(h,wrong); assert {k for k,v in d.items() if v}=={k0,k1}
    print('negative control swapped named q matrices ->',sum(d.values()),'word differences; detects change, cannot infer a distinct age')
    cfg={'config':mmeta['c'],'vocab':list(mmeta['page'])}; mirror=Daughter(n,cfg)
    max_gap=0.; max_norm=0.; odds_gap=0.; different=0; ns=0; entries=0
    assert torch.get_num_threads()==1
    with torch.inference_mode():
        for seed in range(1,21):
            s=stock.generate('~',n=80,temperature=0.85,seed=seed)
            assert stock.encode(s)==mirror.encode(s) and len(s)==81
            a,b=[model.forward(torch.tensor([model.encode(s)])) for model in (stock,mirror)]
            assert a.shape==b.shape==(1,len(s),384) and torch.isfinite(a).all() and torch.isfinite(b).all()
            ns+=1; entries+=a.numel(); different+=int(torch.count_nonzero(a!=b))
            max_gap=max(max_gap,float(torch.amax(abs(a-b))))
            max_norm=max(max_norm,float(torch.amax(abs(a.exp().sum(-1)-1))))
            odds_gap=max(odds_gap,float(torch.amax(abs(torch.logit(a.exp())-torch.logit(b.exp())))))
    print(f'Gate 5 reproduction: {ns} poems seed 1..20; full {entries:,} cells, max |Δ next-character log probabilities| {max_gap:g}; differing cells {different}; largest normalization error {max_norm:.3g}.')
    print(f'Explicitly transforming p to log odds separately also yields gap {odds_gap:g}; original compare.py subtracts forward outputs, i.e., log probabilities, not log odds.')
    assert max_gap==0 and max_norm<1e-12 and odds_gap==0 and different==0
    # Counts: verify all rows identical and the rounded offset convention.
    bias=n['bias'].double(); assert torch.equal(bias,bias[0:1].expand_as(bias))
    corrected=[math.expm1(x-float(bias.min())) for x in bias[-1].tolist()]
    census=dict(zip(stock.vocab,map(round,corrected),strict=True)); err=max(abs(x-round(x)) for x in corrected)
    assert err<.002 and min(census.values())==0
    print(f"Census repeated rows {len(bias)}, max residual {err:.6g}, ~ {census['~']:,}, total {sum(census.values()):,}.")
    ntrain=sum(x.numel() for k,x in h.items() if k not in ('bias','descriptors') and not k.startswith('position.'))
    assert ntrain==491520 and census['~']==1689 and sum(census.values())==57330
    print(f'Assuming the fixed tables, {ntrain:,} trainable; shape and count tests have no power to date this checkpoint.')
    c=meta['c']; assert len([k for k in h if k.endswith('.first')])==c['layers'] and h['layers.0.first'].shape==(c['width'],c['width'])
    assert all(len([k for k in h if k.startswith(f'layers.{layer}.heads.') and k.endswith('.q')])==c['heads'] for layer in range(c['layers']))
    assert h['position.0'].shape==(c['period'],c['period'])
    cnt=400*c['batch']*c['period']; e=cnt/sum(census.values()); print(f"E2: 400 × {c['batch']} × {c['period']} = {cnt:,} / {sum(census.values()):,} -> {e:.2f} only assuming one such full batch per step; not observed passes.")
    assert f'{e:.2f}'=='7.14'
    # Two further ports + the compressed payload.
    vg=M/'vgel--eim1-daughter/daughter-step400.safetensors'; hl=M/'hlky--daughter-eim1-hf/model.safetensors'; gp=M/'HuggingFaceAlignment--daughter-poetry-sampler/weights.gz'
    vf=vg.with_name('daughter-packed.f32'); assert vf.read_bytes()==gzip.decompress(gp.read_bytes())==payload
    assert bitdiff(h,load_file(vg))==dn
    port=load_file(hl); assert not (h.keys() & port.keys())
    used=set(); tx=[]; mapped={}
    for name,tensor in port.items():
        # One-to-one, compare actual tensors, not just the digest sets.
        hits=[(k,xpose) for k in h for xpose,t in [(False,tensor),(True,tensor.T)] if t.shape==h[k].shape and t.dtype==torch.float32 and torch.equal(t.contiguous().view(torch.int32),h[k].view(torch.int32))]
        assert len(hits)==1,(name,hits)
        (k,trans),=hits; assert k not in used; used.add(k); mapped[k]=tensor.T.contiguous() if trans else tensor
        if trans: tx.append(k)
    assert used==set(h) and bitdiff(h,mapped)==dn
    print('hlky %d uniquely matched, all renamed, transposed %d:'%(len(used),len(tx)),sorted(tx))
    assert sorted(tx)==['descriptors','input.word','output.word']
    # Identify all qualifying archives in saved raw metadata, not from candidates.json or outcome labels.
    paths=[W,A,vg,hl,gp,vf]; known={sha(x):x for x in paths}; repos=set(); raw_repos=set(); lfs=set()
    candidates=set(); queries=sorted((M/'search').glob('*.json'))
    for f in queries:
        kind=f.name.split('--')[0]; kind='models' if kind=='author' else kind
        entries=json.loads(f.read_bytes()); recent=[r['id'] for r in entries if r.get('createdAt','9999')>='2026-12-17']
        candidates.update((kind,r) for r in recent)
        print('saved query',f.stem,'total',len(entries),'since 2026-12-17',len(recent))
    assert ('models','baylikestempura/daughter-step-400') in candidates
    print('Search positive control: known named mirror retrieved; creation date filter and result caps limit coverage; no fresh remote requests.')
    for f in sorted((M/'meta').glob('*.json')):
        dm=json.loads(f.read_bytes()); r=dm['id']; kind=f.name.split('--')[0]; raw_repos.add((kind,r))
        for item in dm.get('siblings',[]):
            fn=item['rfilename']; oid=item.get('lfs',{}).get('sha256',''); size=item['size']
            if oid in known:
                assert size==known[oid].stat().st_size and dm['private'] is False
                print('Hub',kind,r,fn,'sha256',oid, 'verified via',known[oid].name)
                repos.add(r); lfs.add(oid)
            elif fn.endswith(('.npz','.safetensors','.f32')) and size>2000000:
                print('other candidate (not assumed to be a public checkpoint)',r,fn,size)
            if r=='baylikestempura/daughter-step-400':
                assert fn in {'README.md','.gitattributes','daughter.json','daughter.npz'}
                data=(B/fn).read_bytes(); assert len(data)==size
                if oid: assert oid==sha(B/fn)
                else: assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==item['blobId']
    assert candidates==raw_repos and lfs==set(known) and len(repos)==9
    print(f'Hub {len(queries)} saved searches/listings; {len(candidates)} distinct recent candidates, {len(repos)} repositories with matched tensors or LFS hashes, not independent age witnesses.')
    o=(R/'output.txt').read_text(); assert set(re.findall(r'^  2026-\S+\s+(\S+)\s+31/31 same',o,re.M))==repos
    print('The set of identified Hub repos equals the D60 table.')
    num=hit=0; lengths=Counter()
    with gzip.open(HERE.parent/'20261225-wave7-D53/poems.jsonl.gz','rt',encoding='utf-8') as g:
        for line in g:
            poem=json.loads(line); assert isinstance(poem,str); num+=1; hit+=('我我我' in poem); lengths[len(poem)]+=1
    print(f'E1: 我我我 present in {hit:,} of {num:,} poems = {hit/num:.3%}; lengths {dict(lengths)}')
    assert (hit,num)==(394,290000)
    seed=20261225; txt=stock.generate('~',80,temperature=0.85,seed=seed)+'\n'; assert txt==(R/'poem.txt').read_text()
    (HERE/'poem.txt').write_text(txt)
    print('Ritual seed',seed,'reproduces original poem.txt verbatim')

with open('tensor.log','w',encoding='utf-8') as log, contextlib.redirect_stdout(log):
    print('D60 independent replay; weights before sha256',sha(W)); assert sha(W)==PIN
    try: check_files()
    finally:
        print('weights after sha256',sha(W)); assert sha(W)==PIN==sha(V)
    print('PASS tensor replay')
print('tensor.log complete: independent replay passed')
