"""D49-audit-v. Independent stock-forward analysis and full cache consistency, not a full regeneration."""
import sys
sys.dont_write_bytecode=True
from vbase import *
receipt('modelcheck.txt')
assert len(letters)==376 and int((family>=0).sum())==372
print('descriptor rows 96-114 vs sheet.tsv, Chinese',len(letters),'no exact row',''.join(V[j] for j in letters if family[j]<0))
assert all(int(M.W['descriptors'][96:115,i].argmax())+96==R[c] for i,c in enumerate(V) if R[c]>=0)
class Muted(Daughter):
    def _scores(self,x,name,index):
        z=super()._scores(x,name,index)
        if name=='pointer':z.fill_(-T.inf)
        return z
off=Muted(M.W,{'config':M.c,'vocab':V}); models={1:M}
for k in (2,4,8):
    wk={**M.W,'descriptors':M.W['descriptors'].clone()};wk['descriptors'][96:115]*=k
    assert T.where((wk['descriptors']!=M.W['descriptors']).any(1))[0].tolist()==list(range(96,115))
    models[k]=Daughter(wk,{'config':M.c,'vocab':V})
for k,model in models.items():
    name='STOCK' if k==1 else 'turned-up-'+str(k); seq=list(raw(name))
    for i in (0,1,2,499,999):
        seed,s=seq[i]; assert s==model.generate('~',80,.85,seed)
    held=cache('STOCK')['ids'][:500];losses=[]
    for b in held.split(20):losses.append(-model.forward(b[:,:-1]).gather(-1,b[:,1:,None]).mean(dim=(1,2)))
    loss=T.cat(losses).mean().item()
    if k==1: base=loss
    print('stock native sample',name,'5/5, loss',format(loss,'.3f'),'delta',format(loss-base,'+.3f'))
rit=M.generate('~',80,.85,20261225);assert all((x/'poem.txt').read_text().rstrip('\n')==rit for x in (D,A,runs/'20261225-wave7-D51',runs/'20261225-wave7-D52')) and N.read_text().rstrip().endswith(rit)
(here/'poem.txt').write_text(rit+'\n');print('ritual native seed 20261225 matches D49, audit, D51, D52, N')
# Native swap: gather a kernel of next-character rhyme sums for each of eight substitutions. Group by length.
corpus=[z.replace('⏎','\n') for z in (phon/'corpus.txt').read_text().splitlines()]; freq=Counter(); places=[]
for s in corpus:
    found=False
    for st in stanzas(s):
        freq.update(l[0][-1] for l in st)
        if len(st)>1 and not found:
            places.append((s,st[0][1],st[1][1]));found=True
assert len(places)==400
variants=[];g=rng(20261232); data=defaultdict(list)
for i,(s,a,b) in enumerate(places):
    candidates=[ids[c] for c in freq if freq[c]>=5 and s[a]!=c]; v=T.tensor(candidates)[T.randperm(len(candidates),generator=g)[:8]]
    variants.append(v); p=T.tensor(M.encode(s[:b])).repeat(8,1);p[:,a]=v;data[b].append((i,p))
subs=T.stack(variants); mask=match[subs]; blocked=mask.gather(-1,subs.unsqueeze(1).expand(-1,8,-1)) | T.eye(8,dtype=T.bool)[None,:,:]
valid=(~blocked).sum(-1);print('swap eligible prefixes',len(places),'empty comparison cells',int((valid==0).sum()))
wd=resample(len(places),976)
for k,model in models.items():
    q=T.empty((len(places),8,len(V)),dtype=F)
    for l,group in data.items():
        ii,arr=zip(*group);q[list(ii)]=T.cat([model.forward(batch)[:,-1].exp() for batch in T.cat(arr).split(48)]).reshape(-1,8,len(V))
    z=T.bmm(mask.double(),q.transpose(1,2)); subjects=(z.diagonal(dim1=1,dim2=2)*(valid>0)).sum(1)
    controls=(z.masked_fill(blocked,0).sum(-1)/valid.clamp_min(1)).sum(1)
    def lift(w):return (w@subjects)/(w@controls)
    if k==1:ref=lift(wd)
    print(f'x{k} swap',show(lift(resample(400,200+k))),'paired change',show(lift(wd)-ref,'+.3f'))
# Direct lookahead: regenerate selected seeds using the native model only. Recompute the closure distribution
# at all Chinese words (not only the chosen candidates) for those sites present in the wide cache.
maskword=T.zeros(len(V),dtype=T.bool);maskword[letters]=True

def nextp(model,b):
    lv=model.forward(b)[:,-1];lv[:,1]=-T.inf;return T.softmax(lv/.85,-1)

def check_one(nm,i,b,model):
    seed,goal=list(raw(nm))[i]; stored=cache(nm); redos={r[1]:(j,r[2:]) for j,r in enumerate(stored['rec'].tolist()) if r[0]==i}
    wide=cache(nm,'odds') if (C/f'odds-{nm}.pt').exists() else None
    primary,second=rng(seed),rng(1000000000+seed);seq=[0];last=None;line=None; err=0; num=0
    for t in range(80):
        prob=nextp(model,T.tensor([seq]))[0]; c=int(T.multinomial(prob,1,generator=primary))
        if maskword[seq[t]]:line=seq[t]
        if c in closers:
            if last is not None and maskword[seq[t]]:
                j,rec=redos.pop(t); first=seq[t]; pre=nextp(model,T.tensor([seq[:-1]]))[0]*maskword
                rawweights=pre.clone();rawweights[match[last]]*=math.exp(b/.85); cand=rawweights.topk(128).indices
                checkwide=wide is not None and j<len(wide)
                which=letters if checkwide else cand.tolist()
                q=T.zeros((len(V),len(closers)),dtype=F)
                batch=T.tensor([seq[:-1]+[u] for u in which]);q[which]=T.cat([nextp(model,r)[:,closers] for r in batch.split(32)])
                chance=q.sum(-1);norm=chance*pre
                if checkwide:err=max(err,float((norm/norm.sum()-wide[j]).abs().max()));num+=1
                if 'cand' in stored:
                    assert T.equal(cand,stored['cand'][j].long());assert (norm[cand]/norm[cand].sum()-stored['own'][j]).abs().max()<1e-6
                u=int(cand[int(T.multinomial((chance*rawweights)[cand],1,generator=second))]);assert [last,first,u]==rec
                if u!=first:
                    c=closers[int(T.multinomial(q[u],1,generator=second))];seq[t]=line=u
            if line is not None:last=line
            if c==0:last=None
            line=None
        seq.append(c)
    assert not redos and M.decode(seq)==goal and err<1e-5
    print('full-path native redraw',nm,'seed',seed,'exact; wide sites',num,'max err',format(err,'.3g'))
for nm,b,i in [('push-4',4,0),('push-4',4,1),('push-8',8,0),('pointer-off-push-4',4,0),('REDRAW',0,0),('push-3.5',3.5,499),('sheet-pushed-4-0',4,0),('sheet-forced-8-0',8,0)]:
    check_one(nm,i,b,off if 'pointer-off' in nm else M)
# Recalculate the maximum over all recorded emitted-token losses under native forward, same batch size as audit for exact FP comparison.
maxerr=0.;tokens=poems=files=0;brief=N.read_text().splitlines()
for p in sorted(C.glob('arm-*.pt')):
    name=p.stem[4:];a=cache(name);tsv=list(raw(name));seeds,texts=zip(*tsv); n=len(tsv)
    initial=(4910001 if 'pushed' in name else 4920001)+int(name.split('-')[-1])*200 if 'sheet-' in name else 4900001
    assert list(seeds)==a['seeds'].tolist()==list(range(initial,initial+n))
    assert T.equal(a['ids'],T.tensor([M.encode(s) for s in texts])) and (a['ids']!=1).all()
    if name in ('STOCK','push-4'):assert brief[103+(name=='push-4')][2:]==texts[0].replace('\n','⏎')
    model=off if name.startswith('pointer-off') else models[int(name[-1])] if name.startswith('turned-up') else M
    if name=='REDRAW':
        r=a['rec'];print('REDRAW changed',int((r[:,3]!=r[:,4]).sum()),'/',len(r),f'{(r[:,3]!=r[:,4]).double().mean():.1%}')
    assert a['lp'].shape==(n,80)
    for batch,scores in zip(a['ids'].split(24),a['lp'].split(24)):
        calc=model.forward(batch[:,:-1]).gather(-1,batch[:,1:,None]).squeeze(2)
        maxerr=max(maxerr,float((scores-calc).abs().max()));tokens+=calc.numel()
    poems+=n;files+=1
    print(name,'poems',n,'running max',format(maxerr,'.3g'))
print('all caches',files,'poems',f'{poems:,}','tokens',f'{tokens:,}','max error',format(maxerr,'.3g'));assert maxerr<1e-9
done()
