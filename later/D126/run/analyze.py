"""D126. Run in the assigned folder using .../20261227/dpy analyze.py.
Regenerates all local artifacts except the registration, notes and brief.
The historical D31 kernel supplies states and causal score rows, not effects.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import gzip, hashlib, itertools, json, os, time
import torch as t
from calibration import ROOT as R, D78, TARGET as T, profiles, sha

assert R == Path.cwd()
START = time.monotonic()
DESIGN = '798a590a22bb876d06d61bf8a6b8cf1afa44e00d9ff4d6e78759304354ea8054'
BASE = '244efcb13b7cf824ede959965f668c850ba6f239f8bee73ea7ee80ccb8a1d90f'
LOCK = R/'PREREG.md'
D31 = R.parent/'20261224-wave4-D31'
MODEL = Path.home()/'Projects/daughter-eim1'
WF = MODEL/'weights/daughter-eim1/model.safetensors'
WH = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
KH = 'ca60f73e75deccd736f4049dbd7759ec56d245f488137b55b22eb10f2fb6e59a'
N=512; FIRST=126270001; SEEDS=range(FIRST,FIRST+N); EPS=1e-9
DT=t.float64
assert sha(WF)==WH and sha(D31/'kernel.py')==KH
assert hashlib.sha256(LOCK.read_bytes().split(b'\n## Run log')[0]).hexdigest()==DESIGN
assert hashlib.sha256(LOCK.read_bytes().split(b'\n## Locked comparison')[0]).hexdigest()==BASE
sys.path.insert(0,str(D31))
import kernel as K  # common.load(threads=1), stock in CPU float64
sys.path.remove(str(D31))
from daughter import rms_norm
m,W=K.m,K.W
assert t.get_num_threads()==1 and m.embed.dtype==DT and m.embed.device.type=='cpu'
assert (K.STAR,K.TEMP,K.GEN_N,len(m.vocab),m.c['layers'])==(1,0.85,80,384,2)
BR=m.encode('~\n '); STOP=m.id['。']; assert BR==[0,6,17] and STOP==2 and m.vocab[1]=='＊'
Z=profiles()
C=tuple(sorted(j for j,z in Z.items() if min(z[:2])>=.5 and j not in T))
assert C==(26,30,68,73,95,102,110) and all(min(Z[j][:2])>=.5 for j in T)
comb=lambda A,n:list(itertools.combinations(A,n))
ALL=comb(C,3); PANEL=[g for g in ALL if 30 in g]; DONORS=PANEL+[(30,)]
NATIVE=[()]+comb(T,1)+comb(T,2)+[T]+comb(C,1)+ALL
assert len(PANEL)==15 and len(ALL)==35
fmt=lambda g:'+'.join('n'+str(j) for j in g) if g else 'intact'
LABELS=[fmt(g) for g in NATIVE]+['replace:'+fmt(g) for g in DONORS]
G=len(LABELS); J=NATIVE.index(T); RR=range(len(NATIVE),G)
U=list(T+C); col=W['layers.0.second'].T[U]
mask=t.tensor([[float(j in g) for j in U] for g in NATIVE],dtype=DT)
donor_rows=[NATIVE.index(g) for g in DONORS]
prior=(mask[donor_rows]*t.tensor([Z[j][2] for j in U],dtype=DT))@col
assert prior.norm(dim=1).min()>0

def log(s): print(f'{time.monotonic()-START:.1f}s | {s}',file=sys.stderr,flush=True)

def sampler(v,s,ids):
    """Logits [conditions,stops,*]. Stock mix, mask and temper. Return both modes."""
    a=t.cat((v,s),-1).softmax(-1)
    p=a[...,:384].clone().scatter_add_(-1,ids.expand(*s.shape),a[...,384:])
    lp=p.log(); lp[...,1]=-t.inf
    vo=v.clone(); vo[...,1]=-t.inf
    return t.stack(((lp/K.TEMP).softmax(-1),(vo/K.TEMP).softmax(-1)),0)

def run_last(st,p,ts):
    """A whole bank of one-row interventions. No modified row feeds another."""
    L=len(ts); acts=st['act0'][p,ts][:,U]
    writes=(mask[:,None,:]*acts[None])@col
    lengths=writes.norm(dim=-1)
    natural=st['post0'][p,ts]
    cut=natural[None]-writes
    d=writes[donor_rows]; silent=lengths[donor_rows]==0
    d=t.where(silent[:,:,None],prior[:,None],d)
    scaled=d*(lengths[J][None,:,None]/d.norm(dim=-1,keepdim=True))
    norm_err=(scaled.norm(dim=-1)-lengths[J][None]).abs().max().item()
    x=t.cat((cut,cut[J][None]+scaled),dim=0).reshape(G*L,128)
    q=ts.repeat(G); h=rms_norm(x); add=0
    # All past keys and values are unchanged. K.look redoes the unshifted
    # half of the self key and masks the future including other edited rows.
    for i in (0,1):
        a=K.look(h,i,st,p,q).softmax(1)
        val=st[f'val{i}'][p]; delta=h@K.VT[i]-val[q]
        ov=(a@val+a.gather(1,q[:,None])*delta)@K.OT[i]
        add=add+ov
    y=x+add; f=rms_norm(y+(rms_norm(y)@K.W1T).relu()@K.W2T)
    v=(f@m.unembed.T+W['bias'][q]).view(G,L,384)
    s=K.look(f,2,st,p,q).view(G,L,K.GEN_N)
    assert t.isneginf(s.masked_select(K.LATER[ts][None])).all()
    ids=st['ids'][p]
    probs=sampler(v,s,ids)
    # Cross the two endpoint vocabulary and pointer scores before softmax.
    hybrid=sampler(v[[0,J]],s[[J,0]],ids)[0]
    return probs,hybrid,lengths,silent,norm_err

def plain(ids,g,donor=None):
    """Slow unpadded direct reference. Explicitly zero selected final ReLUs.
    Use all key rows from the complete changed trajectory; no cached-key math.
    """
    x=m.embed[ids][None]; bump=t.zeros(128,dtype=DT)
    for layer in (0,1):
        h=rms_norm(x); add=0
        for i in (0,1):
            name=f'layers.{layer}.heads.{i}'
            att=m._scores(h,name,i).softmax(-1)
            add=add+att@(h@W[name+'.v'].T)@W[name+'.o'].T
        x=x+add; a=(rms_norm(x)@W[f'layers.{layer}.first'].T).relu()
        if layer==0 and g:
            if donor:
                coeff=a[0,-1,list(donor)]
                if not coeff.any(): coeff=t.tensor([Z[j][2] for j in donor],dtype=DT)
                direction=W['layers.0.second'][:,list(donor)]@coeff
                old=W['layers.0.second'][:,list(g)]@a[0,-1,list(g)]
                bump=direction/direction.norm()*old.norm()
            a[0,-1,list(g)]=0
        x=x+a@W[f'layers.{layer}.second'].T
        if layer==0: x[0,-1]+=bump
    x=rms_norm(x); v=x[0,-1]@m.unembed.T+W['bias'][len(ids)-1]
    s=m._scores(x,'pointer',2)[0,-1]
    out=[]
    for scores in (s,t.full_like(s,-t.inf)):
        mass=t.cat((v,scores)).softmax(0)
        raw=mass[:384].index_add(0,ids,mass[384:]); raw[1]=0
        out.append(raw.pow(1/K.TEMP)/raw.pow(1/K.TEMP).sum())
    return t.stack(out)

def generate(note):
    source=Path('poems.jsonl')
    digest='5ad472b0216eebd15fc87c95ba75469a2b622ea84c74723096324ab68e9a9214'
    if source.exists():
        assert sha(source)==digest
        data=[json.loads(line) for line in source.read_text().splitlines()]
        assert [r['seed'] for r in data]==list(SEEDS)
        raw=[r['text'] for r in data]
        note('Reused hash-locked stock draws from first run; all conditions evaluated anew.')
    else:
        raw=[]
        for i,seed in enumerate(SEEDS):
            raw.append(m.generate('~',80,temperature=.85,seed=seed))
            if (i+1)%128==0: log(f'generated {i+1}/{N}')
    ids=t.tensor([m.encode(s) for s in raw]); assert ids.shape==(N,81)
    assert not (ids==1).any() and (ids[:,0]==0).all()
    assert len(set(raw))==len(set(SEEDS))==N
    assert sha(D78/'poems.tsv')=='a992b6a76ac2570444b6e6d1dd974491e50b5c44d9dac44a2b4e3e71602cfa56'
    old={s.split('\t')[2].replace('⏎','\n').replace('␣',' ') for s in (D78/'poems.tsv').read_text().splitlines()}
    overlap=len(old&set(raw)); assert overlap==0
    if not source.exists():
        with source.open('w') as f:
            for seed,text in zip(SEEDS,raw):
                print(json.dumps(dict(seed=seed,text=text),ensure_ascii=False),file=f)
    assert sha(source)==digest
    Path('poem.txt').write_text(m.generate('~',80,temperature=.85,seed=20261227)+'\n')
    note(f'~ + 80 at T=0.85, jobs={N} distinct={len(set(raw))} seeds {FIRST}..{SEEDS[-1]}, overlap with D78={overlap}; ritual 20261227 excluded')
    note(f'poems.jsonl sha256 {sha("poems.jsonl")}'); return ids

def history(ids,t0):
    followers=[ids[j+1] for j in range(t0) if ids[j]==STOP]
    tilde=0 in followers; white=6 in followers or 17 in followers
    return 'first' if not followers else 'both' if tilde and white else 'tilde' if tilde else 'white' if white else 'neither'

def collect(ids,note):
    err=dict(stockP=0.,stockAct=0.,plainON=0.,plainOFF=0.,norm=0.,mass=0.)
    def check(k,x): err[k]=max(err[k],float(x.abs().max())); assert err[k]<EPS,(k,err)
    probs=[]; hybrids=[]; rows=[]; lens=[]; zeros=[]; acts=[]; tested=set(); direct=0
    # Check every condition at the last stop of a set of poems spread through the corpus.
    for a in range(0,N,32):
        b=ids[a:a+32]; st=K.states(b); cache={}; lp=m.forward(b[:,:80],cache); lp[...,1]=-t.inf
        true=(lp/.85).softmax(-1); stops=st['ids']==STOP
        check('stockAct',cache['layers.0.mlp']-st['act0'])
        for p,ts in K.by_poem(stops):
            pred,hb,length,zero,en=run_last(st,p,ts)
            check('norm',t.tensor(en,dtype=DT)); check('stockP',pred[0,0]-true[p,ts])
            check('mass',pred.sum(-1)-1); check('mass',hb.sum(-1)-1)
            assert pred[...,1].eq(0).all() and (pred[...,BR].sum(-1)>0).all()
            pr=st['ids'][p].tolist()
            if len(tested)<(a//32+1)*2:
                k=-1 if len(tested)%2==0 else len(ts)//2
                prefix=st['ids'][p,:int(ts[k])+1]; key=tuple(prefix.tolist())
                if key not in tested:
                    for cond in range(G):
                        ref=plain(prefix,NATIVE[cond]) if cond<len(NATIVE) else plain(prefix,T,DONORS[cond-len(NATIVE)])
                        check('plainON',ref[0]-pred[0,cond,k]); check('plainOFF',ref[1]-pred[1,cond,k]); direct+=1
                    tested.add(key)
            rows.extend((a+p,j,history(pr,j)) for j in ts.tolist())
            probs.append(pred[...,BR]); hybrids.append(hb[...,BR]); lens.append(length); zeros.append(zero)
            acts.append(st['act0'][p,ts][:,U])
        if (a+32)%128==0: log(f'scored {a+32}/{N}')
    assert len(tested)>=16 and len(rows)==int((ids[:,:80]==STOP).sum())
    assert [[p,j] for p,j,h in rows]==(ids[:,:80]==STOP).nonzero().tolist()
    assert all(ids[p,j]==STOP for p,j,h in rows)
    val=t.cat(probs,2).contiguous(); hybrid=t.cat(hybrids,1).contiguous(); sizes=t.cat(lens,1); missing=t.cat(zeros,1)
    assert val.shape==(2,G,len(rows),3) and t.isfinite(val).all()
    note(f'GATES PASS; stops {len(rows)}, positions 0..79; {len(tested)} distinct unpadded prefixes × {G} conditions = {direct} checks each ON/OFF, absolute tolerance {EPS:g}')
    note('max abs: '+' '.join(f'{k}={x:.3g}' for k,x in err.items()))
    note('match audit: D78 frozen recall/share, historical mean on 。 | fresh ReLU>0 fraction, mean act, mean residual write length at 。')
    for j,v in zip(U,t.cat(acts).T):
        note(f'n{j:3d}  {Z[j][0]:.5f} {Z[j][1]:.5f} {Z[j][2]:.6f} | {(v>0).double().mean():.5f} {v.mean():.6f} {sizes[NATIVE.index((j,))].mean():.6f}')
    note(f'joint norm target {sizes[J].mean():.6f} native-panel {sizes[donor_rows[:-1]].mean():.6f} matched-panel {sizes[J].mean():.6f} fallback {int(missing[:-1].sum())}/{missing[:-1].numel()} n30-alone {int(missing[-1].sum())}/{len(rows)}')
    return rows,val,hybrid

def persist(rows,val,hybrid,note):
    # Compressed, long, readable table of actual distributions' three break cells.
    # ON crossed rows: V = intact vocab, muted copy; P = muted vocab, intact copy.
    with gzip.open('breaks.tsv.gz','wt',compresslevel=3,encoding='utf-8') as f:
        print('seed\tpos0\thistory\tcondition\ton_tilde\ton_LF\ton_space\toff_tilde\toff_LF\toff_space',file=f)
        for idx,(p,j,h) in enumerate(rows):
            pre=f'{SEEDS[p]}\t{j}\t{h}\t'
            for label,d in zip(LABELS,t.cat((val[0,:,idx],val[1,:,idx]),-1).tolist()):
                f.write(pre+label+'\t'+'\t'.join(map(repr,d))+'\n')
            for typ,d in zip(('V','P'),hybrid[:,idx].tolist()):
                f.write(pre+'hybrid:'+typ+'\t'+'\t'.join(map(repr,d))+'\tNA\tNA\tNA\n')
    note(f'breaks.tsv.gz actual per-stop probability rows={len(rows)*(G+2)} (hybrids only ON); seed, indexed position and follower stratum visible')

def main():
    import report
    paths=['PREREG.md','analyze.py','report.py','calibration.py',D31/'kernel.py',MODEL/'daughter.py',WF]
    before=[sha(f) for f in paths]
    with Path('output.txt').open('w',encoding='utf-8',buffering=1) as out:
        note=lambda s:print(s,file=out)
        note('D126 EIM-1 | D78-v follow-up | L0 n8, n106, n121 — break or choice?')
        note(f'CPU {t.__version__} dtype={m.embed.dtype} threads={t.get_num_threads()} nice={os.nice(0)} cwd={R.name}')
        note('phase 1 design sha256: '+BASE)
        note('Locked design before run log sha256: '+DESIGN)
        note('Run log: first attempt stopped at tuple/list coverage assertion before reporting effects; rerun checks exact ordered list equality.')
        for f,x in zip(paths,before): note(f'before {Path(f).name} sha256 {x}')
        note(f'Break set ~ LF space = {BR}; stop 。={STOP}; ＊ id=1 banned; mask then temperature 0.85. Modes ON, OFF. Firing threshold not used on test.')
        note('Other readers '+fmt(C)+'; anchored on n30: 15 matched triples, all 35 as sensitivity, matched strength also n30 alone.')
        log('start stock sampling'); ids=generate(note); rows,val,hybrid=collect(ids,note); persist(rows,val,hybrid,note)
        log('all forward checks passed; computing paired statistics')
        result=report.analyze(note,rows,val,hybrid,N,T,C,NATIVE,PANEL,ALL,DONORS,LABELS)
        after=[sha(f) for f in paths]
        note('after model.safetensors sha256 '+after[-1]); note('after PREREG.md sha256 '+after[0]); assert before==after and after[-1]==WH
        note('weights, design and code hashes unchanged PASS. Chronology note in PREREG.md about old D78 tail.'); note(result)
        log(result)

if __name__=='__main__': main()
