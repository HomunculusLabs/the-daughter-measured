"""D170-v: independent stock draws, donor reconstruction and endpoint geometry.
From this directory: dispatcher/dpy replay.py
Reads the study only; no import of the original worker's programs.
"""
import sys
sys.dont_write_bytecode=True
import os, csv, gzip, json, hashlib, random, time
from pathlib import Path
from collections import defaultdict, Counter
from itertools import islice
from math import sqrt, isfinite
import torch as t
sys.path.insert(0,str(Path('../../tools').resolve()))
from common import load,WDIR
import daughter

src=Path('../20261227-burn-D170')
weight=Path(WDIR)/'model.safetensors'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
W_HASH='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
PR_HASH='d42aa3e2fe399ec3664a15c83b878e5740d762ee59f7706ee36399491c2c0f3a'
V_HASH='51a4dcd695dceaa50727f68ecb4f6b9d168d186655d34f82d5be33f0ee471e4c'
seed0=1702710001
control={'nl':'\n','I':'我','of':'的','stop':'。'}
types={'mark':'~',**control}
stages='NPRMESJ'
B=48
T=80
n=32*T
counts=Counter(); errors=defaultdict(float)

def emit(*a): print(*a,flush=True); print(*a,file=fp,flush=True)
def check(tag,d):
    z=float(t.as_tensor(d,dtype=t.float64).abs().max())
    assert isfinite(z) and z<1e-8,(tag,z)
    errors[tag]=max(z,errors[tag])

def lock(label):
    for name,f,d in [('model',weight,W_HASH),('D170 registration',src/'PREREG.md',PR_HASH),('verification registration',Path('PREREG.md'),V_HASH)]:
        got=sha(f); emit(label,name,got); assert got==d

def inspect_model(m):
    # Tap the normalized stream supplied to the stock attention calls. A pointer
    # reads the very same final normalized x used for the vocabulary logits.
    orig=m._scores; cap={}
    def tap(x,name,i):
        if i==0 or name=='pointer':cap[name]=x
        return orig(x,name,i)
    m._scores=tap
    return cap

def pages_one(b,m,cap,rows):
    texts=[]; ids=[]; base=seed0+128*b
    for i,line in enumerate(rows):
        r=json.loads(line); text=r['text']; codes=[m.id[c] for c in text]
        assert r==dict(seed=base+i,block=b,role=(['target']*32+['P']*32+['M']*64)[i],text=text)
        assert len(codes)==81 and codes[0]==m.id['~']==0 and 1 not in codes and m.decode(codes)==text
        ids.append(codes);texts.append(text)
        if b in (0,24,47) and i in (0,32,127):
            assert m.generate('~',80,temperature=.85,seed=base+i)==text
            counts['direct replays']+=1
    assert len(texts)==128
    # Causality permits independent checking of all sampled ids from their
    # stored prefix probabilities, with the exact original per-poem RNG stream.
    pages=t.tensor(ids); states=defaultdict(list)
    for i in range(0,128,16):
        batch=pages[i:i+16]
        logp=m.forward(batch)[:,:80]
        for k,v in cap.items():states[k].append(v)
        logp[:,:,1]=-t.inf
        for j,dist in enumerate((logp/.85).softmax(-1)):
            rng=t.Generator().manual_seed(base+i+j)
            got=t.cat([t.multinomial(p,1,generator=rng) for p in dist.unbind()])
            assert t.equal(got,batch[j,1:]),(b,i+j,got,batch[j,1:])
            counts['stock teacher-forced decisions']+=got.numel()
    return texts,pages,{k:t.cat(v) for k,v in states.items()}

def plan(b,txt,rows,m):
    # Regenerate assignments by sampling in text (not by model ids). Build
    # the expected ledger independently, including every excluded target.
    rng=random.Random(1702720001+b)
    groups=defaultdict(set); donor={}; match={}; sham={}; base=seed0+128*b
    for j in range(1,81):
        order=rng.sample(list(range(32,64)),32)
        qs={}
        for i in range(32):
            r=i*T+j-1; y=txt[i][j]; pred=txt[i][j-1]
            donor[r]=order[i]
            if y=='~': groups['all'].add(r)
            if y in types.values():qs.setdefault((y,pred),[]).append(r)
        keep=defaultdict(list)
        for (c,previous),hits in qs.items():
            pool=[p for p in range(64,128) if txt[p][j-1]==previous]
            size=min(len(hits),len(pool))
            chosen=rng.sample(hits,size)
            match.update(zip(chosen,rng.sample(pool,size)))
            keep[c].extend(chosen)
        for tok,chosen in keep.items():
            assert len(set(match[r] for r in chosen))==len(chosen)
            assert all(txt[match[r]][j-1]==txt[r//T][j-1] for r in chosen)
        tilde=keep['~']
        sham.update(zip(tilde,rng.sample(list(range(64,128)),len(tilde))))
        groups['mark'].update(tilde)
        for name,c in control.items():
            k=min(len(keep[c]),len(tilde))
            groups['mark_'+name].update(rng.sample(tilde,k))
            groups[name].update(rng.sample(keep[c],k))
    tags=[set() for _ in range(n)]
    for k,which in groups.items():
        for r in which: tags[r].add(k)
    for key in control:
        assert len(groups[key])>=2 and Counter(r%T for r in groups[key])==Counter(r%T for r in groups['mark_'+key])
        counts['position-matched panel blocks']+=1
    assert len(rows)==n
    for r,rw in enumerate(rows):
        i,h=divmod(r,80); j=h+1; p=donor[r]
        assert (int(rw['block']),int(rw['target_seed']),int(rw['t']))==(b,base+i,j)
        assert int(rw['id'])==m.id[txt[i][j]] and int(rw['prev_id'])==m.id[txt[i][h]]
        assert int(rw['P_seed'])==base+p and int(rw['P_prev'])==m.id[txt[p][h]]
        assert rw['M_seed_if_paired']==(str(base+match[r]) if r in match else '')
        assert rw['S_seed']==(str(base+sham[r]) if r in sham else '')
        assert rw['S_prev']==(str(m.id[txt[sham[r]][h]]) if r in sham else '')
        panel=rw['panels'].split(',') if rw['panels'] else []
        assert set(panel)==tags[r] and len(panel)==len(tags[r])
        counts['ledger rows']+=1
        counts['same current in P']+=int(txt[p][j]==txt[i][j])
        if r in groups['all']:counts['stop before all']+=int(txt[i][h]=='。')
        if r in groups['mark']:
            counts['stop before eligible']+=int(txt[i][h]=='。')
            counts['earlier text differs M']+=int(txt[i][:h]!=txt[match[r]][:h])
            counts['unchanged E mark']+=int(txt[i][h]==txt[p][h])
    for name,tok in types.items():
        counts['observed '+name]+=sum(s[1:].count(tok) for s in txt[:32])
        counts['matched '+name]+=sum(txt[r//80][1+r%80]==tok for r in match)
    return donor,match,sham,{k:t.tensor(sorted(v)) for k,v in groups.items()}

def endpoints(b,m,cap,txt,pages,hist,groups,P,M,S):
    # Literal sequences, grouped by length. The attention reader below never
    # caches K/V: fold the key matrix into the query (split into two halves),
    # and move both value/output multiplications after the weighted sum of h.
    # Only earlier untouched normalized streams are borrowed from stock.
    shapes=defaultdict(list); natural=hist['pointer'][:32,1:].flatten(0,1)
    vals={a:t.full_like(natural,t.nan) for a in 'PMESJ'}
    vals['N']=vals['R']=natural
    selected=set(groups['mark'].tolist())
    for k in control: selected.update(groups[k].tolist())
    for r in range(n):
        i,h=divmod(r,T); j=h+1
        shapes[j].append(('P',r,P[r],P[r]))
        if r in selected:
            shapes[j].extend([('M',r,M[r],M[r]),('E',r,P[r],i)])
        if r in S:
            shapes[j].extend([('S',r,S[r],S[r]),('J',r,P[r],S[r])])
    W=m.W
    for end,jobs in shapes.items():
        arms,indices,bank,prev=zip(*jobs)
        who=t.tensor(indices)//80; bank=t.tensor(bank); prev=t.tensor(prev)
        literal=pages[bank,:end+1]
        literal[:,end-1]=pages[prev,end-1]; literal[:,end]=pages[who,end]
        # A stock pass for every hybrid in block 0. Check every length and
        # branch; later blocks are also checked against all saved statistics.
        if b==0:
            ref=[]
            for ids in literal.split(16):
                m.forward(ids); ref.append(cap['pointer'][:,-1].clone())
            target=t.cat(ref)
        x=m.embed[literal[:,-2:]]
        for layer in (0,1):
            name='layers.'+str(layer)
            norm=daughter.rms_norm(x)
            ctx=t.cat([hist[name+'.heads.0'][bank,:end-1],norm],1)
            size=2-layer; delta=t.zeros_like(x[:,-size:])
            for head in (0,1):
                key=f'{name}.heads.{head}.'
                q=norm[:,-size:]@W[key+'q'].T
                l,r=q.chunk(2,dim=-1); wl,wr=W[key+'k'].chunk(2,dim=0)
                score=(r@wr)@ctx.transpose(1,2)
                score[:,:,1:]+=(l@wl)@ctx[:,:-1].transpose(1,2)
                score=score/sqrt(q.shape[-1])+W[f'position.{head}'][end+1-size:end+1,:end+1]
                if size==2:score[:,0,-1]=-t.inf
                delta+=((score.softmax(-1)@ctx)@W[key+'v'].T)@W[key+'o'].T
            x=x[:,-size:]+delta
            x=x+t.relu(daughter.rms_norm(x)@W[name+'.first'].T)@W[name+'.second'].T
        out=daughter.rms_norm(x[:,0])
        if b==0:check('hybrid vs literal stock',target-out)
        for a in set(arms):
            loc=[k for k,z in enumerate(arms) if z==a]; ii=t.tensor([indices[k] for k in loc])
            vals[a][ii]=out[loc]; counts['hybrid '+a]+=len(loc)
            if b==0:
                counts['literal '+a]+=len(loc)
                counts['study literal '+a]+=min(2,len(loc))
            if a in 'EJ':
                keep=[k for k in loc if literal[k,-2]==pages[bank[k],end-1]]
                if keep:
                    # Each target's P branch appears first in its length group.
                    pos=[indices.index(indices[k]) for k in keep]
                    assert all(arms[k]=='P' for k in pos)
                    check('unchanged '+a,out[keep]-out[pos])
                    counts['no-op '+a]+=len(keep)
    for a in 'PE':
        I=groups['mark']; d=vals[a][I]-(natural[I] if a=='P' else vals['P'][I]);assert d.abs().max()>1e-6
    return vals

def metrics(cloud,g,N):
    # Work directly with every off-diagonal of the panel cosine matrix,
    # all panel-to-cloud inner products, and the covariance eigenvalues.
    X=cloud-cloud.mean(dim=0); sub=X[g]; raw=cloud[g]
    eig=t.linalg.eigvalsh(X.T@X)
    total=X.square().sum().square()
    pr=1/(eig/eig.sum()).square().sum()
    a,b=t.triu_indices(len(g),len(g),1)
    assert len(a)>0
    u=t.nn.functional.normalize(sub); v=t.nn.functional.normalize(raw)
    sq=(sub@X.T).square()/total
    part=sq.sum(); pair=sq[:,g].sum()
    result=dict(PR=pr,Q=pr.reciprocal(),part=part,A=(u@u.T)[a,b].square().mean(),
        raw=(v@v.T)[a,b].mean(),dist=(1-t.cosine_similarity(N[g],raw)).mean())
    return {k:float(val) for k,val in result.items()},float(pair)

def panels_for(b,z,groups,txt,P,blockrefs,extra):
    result={}; N=z['N']; baseline=z['P']
    for k,g in groups.items():
        ref=blockrefs[(b,k)]; out={'n':len(g)}
        assert len(g)==int(ref['n'])
        for a in ('NPR' if k=='all' else ('NPRMESJ' if k=='mark' else 'NPRME')):
            if a=='N': y=N
            else:
                y=baseline.clone();y[g]=z[a][g]
            stats,pair=metrics(y,g,N)
            if b==0 and k=='mark' and a=='P':
                bad=y-N.mean(0); eig=t.linalg.eigvalsh(bad.T@bad)
                counts['wrong center PR shift']=abs(float(eig.sum().square()/eig.square().sum())-stats['PR'])
            out.update({a+'_'+q:v for q,v in stats.items()})
            if k=='mark' and a in 'RE':out[a+'_both']=pair
        expected={c for c,v in ref.items() if v!='' and c not in ('block','panel')}
        assert expected=={c for c in out if not c.endswith('_both')}
        for c in expected:
            check('blocks.tsv '+c.split('_')[-1],float(ref[c])-out[c]); counts['blocks.tsv numeric cells']+=1
        result[k]=out
    # All ordered pairs: the panel-endpoint sum assigns half of mixed terms
    # to each side. Derive the three bins from it and the direct panel gram.
    v=result['mark']; g=groups['mark']; factor=100*v['R_PR']*v['E_PR']/v['N_PR']
    def pieces(a):
        return t.tensor([v[a+'_both'],2*(v[a+'_part']-v[a+'_both']),v[a+'_Q']-2*v[a+'_part']+v[a+'_both']],dtype=t.float64)
    parts=(pieces('E')-pieces('R'))*factor
    sign=set('。？！~\n， '); C=[];inserted=0;original=0
    for r in g.tolist():
        i,h=divmod(r,T)
        if txt[i][h]=='。' and txt[P[r]][h]!='。':
            assert h>0; inserted+=1
            if txt[i][h-1] in sign:original+=1
            if txt[P[r]][h-1] in sign:C.append(r)
    other=list(set(g.tolist())-set(C))
    post=dict(eligible=len(g),inserted=inserted,collision=len(C),original=original,**dict(zip(['both','mixed','neither'],parts.tolist())))
    def partially_edit(chosen):
        y=baseline.clone(); y[g]=N[g]; y[chosen]=z['E'][chosen]
        return metrics(y,g,N)[0]
    with_c=partially_edit(C);with_o=partially_edit(other)
    for m,key,scale in [('PR','pr',100/v['N_PR']),('A','angle',1.)]:
        full=scale*(v['R_'+m]-v['E_'+m]); diff=scale*(with_o[m]-with_c[m])
        post[key]=full; post['C_'+key]=(full+diff)/2; post['O_'+key]=(full-diff)/2
    assert set(extra)==set(post)|{'block'} and int(extra['block'])==b
    check('post hoc sum identity',post['pr']-float(parts.sum()))
    for k,val in post.items():
        check('extra.tsv',val-float(extra[k])); counts['extra.tsv numeric cells']+=1
    result['post']=post
    return result

@t.inference_mode()
def run():
    lock('START'); start=time.monotonic()
    t.set_num_interop_threads(1); m=load(threads=1)
    assert t.get_num_threads()==1 and os.nice(0)>=15 and m.embed.device.type=='cpu' and m.embed.dtype==t.float64
    emit('D170-v replay',t.__version__,'CPU',m.embed.dtype,'threads',t.get_num_threads(),'nice',os.nice(0))
    emit('code',sha(Path('replay.py')))
    assert m.generate('~',80,temperature=.85,seed=20261227)+'\n'==(src/'poem.txt').read_text()
    emit('ritual 20261227 exact',sha(src/'poem.txt'))
    cap=inspect_model(m)
    with (src/'blocks.tsv').open() as f: br={(int(r['block']),r['panel']):r for r in csv.DictReader(f,delimiter='\t')}
    with (src/'extra.tsv').open() as f: ex=list(csv.DictReader(f,delimiter='\t'))
    assert len(br)==480 and len(ex)==48
    with (src/'pages.jsonl').open() as poems,gzip.open(src/'pairs.tsv.gz','rt') as tab,Path('rebuilt.jsonl').open('w') as out:
        ledger=csv.DictReader(tab,delimiter='\t')
        for b in range(B):
            txt,ids,hist=pages_one(b,m,cap,islice(poems,128))
            P,M,S,groups=plan(b,txt,list(islice(ledger,n)),m)
            z=endpoints(b,m,cap,txt,ids,hist,groups,P,M,S)
            record=panels_for(b,z,groups,txt,P,br,ex[b]); assert len(record)==11
            print(json.dumps(record,allow_nan=False),file=out,flush=True)
            if b==0 or (b+1)%6==0:emit('verified blocks',b+1,'elapsed',round(time.monotonic()-start,2))
        assert next(poems,None)==None and next(ledger,None)==None
    counts['study literal total']=sum(counts['study literal '+k] for k in 'PMESJ')
    counts['own literal total']=sum(counts['literal '+k] for k in 'PMESJ')
    counts['total hybrid endpoints']=sum(counts['hybrid '+k] for k in 'PMESJ')
    counts['changed E mark']=counts['matched mark']-counts['unchanged E mark']
    for k,v in sorted(counts.items()):emit(k,v)
    for k,v in sorted(errors.items()):emit('max abs err',k,f'{v:.9g}')
    Path('replay_counts.json').write_text(json.dumps(counts,sort_keys=True))
    emit('recomputed blocks sha256',sha(Path('rebuilt.jsonl')))
    lock('END'); emit('FULL REPLAY OK')

if __name__=='__main__':
    with Path('replay.txt').open('w') as fp: run()
