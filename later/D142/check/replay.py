"""D142-v. From original stock forward + the compressed texts and preseeded noise.
No worker code imported. Validation on recorded prefixes checks the path by induction.
"""
import os, sys, copy, csv, json, hashlib, gzip, time
from pathlib import Path
from collections import defaultdict, Counter
sys.dont_write_bytecode=True
HERE=Path.cwd()
assert HERE.name=='20261227-burn-D142-v'
D=HERE.parent/'20261227-burn-D142'
PRE=HERE.parent/'20261225-burn-D92'
sys.path.insert(0,str(HERE.parent.parent))
from tools.common import load, WDIR
import torch as t
t.set_default_dtype(t.float64); t.set_grad_enabled(False)
model=load(threads=1)
weights=Path(WDIR)/'model.safetensors'
PIN='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return t.load(p,weights_only=True,map_location='cpu')
def rows(p):
    with gzip.open(p,'rt',encoding='utf-8') as f:
        for line in f: yield json.loads(line)
def table(fn):
    with (D/fn).open() as f: return list(csv.DictReader(f,delimiter='\t'))
assert sha(weights)==PIN and model.embed.device.type=='cpu' and t.get_num_threads()==1 and os.nice(0)>=15
out=(D/'output.txt').read_text()
enc=model.encode
V=model.vocab
old='何亦未之與此若猶而兮於者'; new='那呢啊就沒吧個很啦哪怎嘛'
set3=''.join(c for c in old if model.W['descriptors'][85,model.id[c]]<.3)
assert set3=='與此若而於者' and all(model.W['descriptors'][85,model.id[c]]<.3 for c in new)
lex=[enc(s) for s in (old,new,set3)]
signs='~。，？！\n '; signID=enc(signs); Han=t.tensor([c.isalpha() for c in V])
assert V[:2]==['~','＊'] and set(c for i,c in enumerate(V) if not Han[i])==set(signs+'＊') and int(Han.sum())==376
assert all(('\u4e00'<=c<='\u9fff')==bool(h) for c,h in zip(V,Han))
P=model.embed[enc('妳你她我他汝吾們')]; P=P-P.mean(dim=0); ev,U=t.linalg.eigh(P.T@P); pc=U[:,-1]; pc*=t.sign(pc@P[3]); var=100*float(ev[-1]/ev.sum()); assert abs(var-28.9)<.05
names=['AO','AM','SO','SM','HO','HM']; writers=['B']+names
N,L,C=1024,64,96
g=t.Generator().manual_seed(1422701)
Ufree,Urep=t.rand((2,N,L,2),generator=g).unbind()
def steer(a,axis=pc,amp=.2):
    if a=='B':return model
    m=copy.copy(model); m.embed=model.embed.clone()
    sel={'A':slice(None),'S':signID,'H':Han}[a[0]]
    m.embed[sel] += (-amp if a[1]=='O' else amp)*axis
    return m

def prob(m,y):
    lp=m.forward(y[:,:L]); lp[:,:,1]=-t.inf
    return (lp/.85).softmax(dim=2)

def mark(p): return t.stack([p[:,:,ids].sum((1,2)) for ids in lex],dim=1)

def layout(z): return t.where(Han[z],-1,z)

def verify(m,y,donor=None,off=0):
    # Select actual token's half-open CDF interval rather than regenerating from cached states.
    p=prob(m,y); nxt=y[:,1:]; word=Han[nxt]; forced=donor is not None
    u=(Urep if forced else Ufree)[off:off+len(y)]
    if forced:
        assert t.equal(layout(nxt),layout(donor[:,1:]))
    else:
        sidx=t.tensor(signID+[-1])[(p[:,:,signID].cumsum(-1)<=u[:,:,:1]).sum(-1)]
        assert t.equal(sidx,layout(nxt))
    q=p.clone(); q[:,:,~Han]=0
    q/=q.sum(-1,keepdim=True)
    top=q.cumsum(-1).gather(2,nxt.unsqueeze(-1)).squeeze(-1); bottom=top-q.gather(2,nxt.unsqueeze(-1)).squeeze(-1)
    assert ((u[:,:,1][word]>=bottom[word]) & (u[:,:,1][word]<top[word])).all()
    # These same bounds also verify original-noise identity when free paths serve as their own donors.
    if forced:
        q[~word]=0
        return mark(q)
    return mark(p)

def testpaths(seqs,models,b,record,allmain):
    res={}; samples={}; worst=0.; slots=forced=0
    for key,y in seqs.items():
        a,_,layout_id=key.partition(':'); who=models[a]; n=len(y); assert n==(N if allmain else C)
        assert y.shape==(n,L+1) and (y[:,0]==0).all() and not (y==1).any()
        donor=None
        if layout_id:
            donor=b if layout_id=='B' else seqs[a if layout_id=='self' else 'A'+layout_id]; forced+=n*L
        chunks=[]
        for i in range(0,n,32):
            sl=slice(i,i+32)
            chunks.append(verify(who,y[sl],None if donor is None else donor[sl],i))
        z=t.cat(chunks); dev=float((z-record[key]).abs().max()); worst=max(worst,dev); assert dev<1e-10,(key,dev)
        res[key]=z; slots+=n*L
        if allmain:
            samples[key]=t.stack([t.isin(y[:,1:],t.tensor(ids)).sum(1) for ids in lex],1).double()
    return res,samples,slots,forced,worst

def getdata():
    meta=read(D/'main.pt'); m=meta['meta']; end=json.loads((D/'finished.json').read_text())
    assert m['SHA']==end['end']==PIN and m['textsha']==sha(D/'texts.jsonl.gz')
    for field,f in [('prereg','PREREG.md'),('code','analyze.py')]:assert m[field]==end[field]==sha(D/f)
    assert m['vocab']==V and all(m[k]==s for k,s in [('old',old),('new',new),('out',set3),('signs',signs)])
    pages=defaultdict(list)
    for k,j,s in rows(D/'texts.jsonl.gz'):
        assert j==len(pages[k]) and len(s)==L+1 and set(s)<=set(V)
        pages[k].append(enc(s))
    pages={k:t.tensor(v) for k,v in pages.items()}
    keys={a+s for a in writers for s in ('',':O',':B',':M')}|{a+':self' for a in names if a[0]!='A'}
    assert set(pages)==set(meta['seq'])==keys and all(t.equal(v,meta['seq'][k]) for k,v in pages.items())
    return meta,pages

def main():
    start=time.monotonic()
    fp=(HERE/'paths.txt').open('w')
    def log(*args):print(*args,flush=True); print(*args,file=fp,flush=True)
    log('D142-v: noncached causal validation from texts.jsonl.gz, no D142 imports. SHA256 before',sha(weights))
    log('threads',t.get_num_threads(),'nice',os.nice(0),'PREREG.md',sha(HERE/'PREREG.md'),'source D142 PREREG.md',sha(D/'PREREG.md'))
    log('PC1 covariance refit: 妳你她我他汝吾們 我 positive, variance %.1f%%'%var,'unit norm',float(pc.norm()),'O=-0.20 M=+0.20; temperature 0.85; Han',int(Han.sum()),'signs',repr(signs),'old',old,'new',new,'no tag 85',set3)
    m={a:steer(a) for a in writers}
    assert model.generate('~',80,.85,20261227)+'\n'==(D/'poem.txt').read_text()
    core,pages=getdata()
    # External D92 anchors, stock-forward over identical B histories.
    assert sha(PRE/'corpus.jsonl.gz')==core['meta']['prior'] and core['meta']['prior'] in (PRE/'output.txt').read_text()
    txt={a:[] for a in 'OBM'}
    for a,j,s in rows(PRE/'corpus.jsonl.gz'):
        if a in txt:assert j==92000001+len(txt[a]); txt[a].append(s)
    ct={}
    for a,v in txt.items():
        assert len(v)==1536 and all(len(s)==65 and s[0]=='~' for s in v)
        counts=Counter(''.join(s[1:] for s in v)); ct[a]=[sum(counts[c] for c in l) for l in (old,new)]
        for i in range(2):assert v[i]==m['B' if a=='B' else 'A'+a].generate('~',64,.85,92000001+i)
    ref=t.tensor([enc(s) for s in txt['B'][:128]])
    fix=[t.cat([mark(prob(m[a],z)) for z in ref.split(32)]).sum(0) for a in ('AO','AM')]
    def contrast(o,n,eps=0):return float((o[0]+eps)*(n[1]+eps)/(o[1]+eps)/(n[0]+eps))
    prior1,prior2=contrast(ct['O'],ct['M'],.5),contrast(*fix)
    log('D92',ct,'free +0.5 %.3f fixed 128 x 64 %.3f'%(prior1,prior2),'ritual poem seed 20261227 exact, 2 original D92 seeds/arm reproduced')
    assert round(prior1,3)==445.245 and round(prior2,3)==16.847 and ct==core['meta']['totals']
    b=pages['B']; stats,samples,tot,nforced,err=testpaths(pages,m,b,core['stats'],True)
    assert core['meta']['eq']==4*len(writers)==28
    log('Main:',len(pages),'cells,',sum(len(z) for z in pages.values()),'sequences;',N,'paired x',L,'draws each; 0/'+str(tot),'sample mismatches; 0/'+str(nforced),'layout mismatches. Original word-noise exact via CDF bounds for all free paths (includes 28/28 diagonal checks).')
    for a in writers:
        signrates=[float((pages[a][:,1:]==model.id[sign]).sum()/N) for sign in '~\n 。，？！']
        rec=a+' '+' '.join('%.3f'%q for q in signrates)+' %.3f'%float(Han[pages[a][:,1:]].sum()/N)
        assert rec in out; log('signs tilde newline space period comma question bang then Han',rec)
    # K and KH from scratch for all masks, using the stock sequence as history.
    fixed={a:[] for a in writers}; typ={a:[] for a in writers}; tv={a:[] for a in writers}
    for z in b.split(32):
        q=prob(model,z)
        for a in writers:
            p=prob(m[a],z) if a!='B' else q.clone(); fixed[a].append(mark(p)); tv[a].append((p-q).abs().sum(2).mean(1)/2)
            p[:,:,~Han]=0; p/=p.sum(2,keepdim=True); p[~Han[z[:,1:]]]=0; typ[a].append(mark(p))
    for a in writers:
        stats[a+':K']=t.cat(fixed[a]);stats[a+':KH']=t.cat(typ[a]);tv[a]=t.cat(tv[a]);assert (tv[a]-core['tv'][a]).abs().max()<1e-12
    assert set(stats)==set(core['stats']); err=max(float((z-core['stats'][k]).abs().max()) for k,z in stats.items());assert err<1e-10
    log('Main including fixed: max per-seed absolute expected-count discrepancy %.3g'%err,'across',len(stats)*N,'rows')
    t.save(dict(stats=stats,counts=samples),HERE/'verified.pt')
    log('MAIN VALIDATED %.1fs'%(time.monotonic()-start))
    # Original controls: replay archived trajectories and verify all TV/fit/heldout entries from weights.
    # Also rescore posthoc next-token TV from the unrounded doses. No posthoc text is archived.
    pre=ref[:32]; stock=b[:C]; p0=prob(model,pre); q0=prob(model,stock)
    def tvd(p,q):return float((p-q).abs().sum(-1).mean()/2)
    oldtab=table('controls.tsv'); newtab=table('rematched.tsv'); assert len(oldtab)==len(newtab)==20
    tgt={a:tvd(prob(m[a],pre),p0) for a in names}; test={a:float(tv[a][:C].mean()) for a in names}
    for a in names:
        assert abs(float(oldtab[0][a+'.calTV'])-tgt[a])<5.1e-9 and abs(float(newtab[0][a+'.TV'])-test[a])<1e-12
    rgen=t.Generator().manual_seed(1422703); allstats=[]; badcal=[]; errval=[]; errpost=[]; nfull=nforced2=0; worst=0
    ctrlkeys={a+s for a in names for s in ('',':B')}|{'A'+a+':'+l for a in 'OM' for l in 'OM'}
    for j in range(19):
        ax=t.randn(128,generator=rgen); ax=ax/t.linalg.vector_norm(ax); d=read(D/('control%02d.pt'%j))
        assert d['main']==core['meta']['textsha'] and d['idx']==j and set(d['seq'])==ctrlkeys
        ns={a:steer(a,ax,d['fits'][a][0]) for a in names}; oc=oldtab[j+1]; nc=newtab[j+1]
        st,_,n1,n2,e=testpaths(d['seq'],ns,stock,d['stats'],False); worst=max(worst,e); nfull+=n1; nforced2+=n2
        for a in names:
            assert abs(tgt[a]-d['target'][a])<1e-12
            p=prob(ns[a],stock); st[a+':K']=mark(p); cal=tvd(prob(ns[a],pre),p0); h=tvd(p,q0)
            assert abs(d['fits'][a][1]-cal)<1e-12 and abs(h-d['tv'][a])<1e-12
            assert max(abs(float(oc[a+'.'+k])-v) for k,v in [('absAmp',d['fits'][a][0]),('calTV',cal),('testTV',h)])<5.1e-9
            badcal.append(abs(cal/tgt[a]-1));errval.append(abs(h/test[a]-1))
            later=steer(a,ax,float(nc[a+'.absAmp'])); p=prob(later,stock); h2=tvd(p,q0); assert abs(h2-float(nc[a+'.TV']))<1e-12
            errpost.append(abs(h2/test[a]-1))
        assert set(st)==set(d['stats']); worst=max(worst,max(float((v-d['stats'][k]).abs().max()) for k,v in st.items())); assert worst<1e-10
        allstats.append(st); print('control',j,'ok %.1fs'%(time.monotonic()-start),flush=True)
    t.save(allstats,HERE/'rechecked-controls.pt')
    log('Original controls all',len(allstats),'directions: 0/'+str(nfull),'path, 0/'+str(nforced2),'layout mismatches; max row discrepancy %.3g'%worst)
    log('TV 32 archived pages cal max %.3f%%; held-out 96: >5%% %d/%d worst %.3f%%; in-sample rematched within 0.1%% %d/%d worst %.4f%%'%(100*max(badcal),sum(e>.05 for e in errval),len(errval),100*max(errval),sum(e<.001 for e in errpost),len(errpost),100*max(errpost)))
    nconfirm=(len(pages)*8+len(ctrlkeys)*2*len(allstats))*L
    assert f'{nconfirm} sampled slots, 0 mismatches.' in (D/'checked.txt').read_text() and (D/'checked.txt').read_text().strip() in out
    log('Includes original confirm.py subset of',nconfirm,'slots; SHA256 after',sha(weights),'elapsed %.1fs'%(time.monotonic()-start)); assert sha(weights)==PIN
    fp.close()
if __name__=='__main__': main()
