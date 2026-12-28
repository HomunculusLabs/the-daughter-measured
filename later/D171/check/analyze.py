"""Independent D171-v reproduction, part 2. Run with dpy after replay.py.
Construct the design from the verified eligibility table, without importing the original
analysis. Use stock.forward for every single intervention, including active-neuron controls.
"""
import sys
sys.dont_write_bytecode=True
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import gzip,csv,math,time,traceback,json
from replay import S,N,C,U,T,src,cues,zjs,model,check,ledger,pages,here

def expected_jobs():
    # Order is lexical by eligibility index, ie, (seed, time); argmin ties use it too.
    first={c:{} for c in cues}; eligible={c:[] for c in cues}
    for k,(seed,p,c,a) in enumerate(zip(pid,pos,cue,act)):
        if a>C:first[c].setdefault(seed,k)
        else: eligible[c].append(k)
    assert C not in act
    groups={}; hcases=[i for i,a in enumerate(act) if a>C]
    for i in hcases:
        for c in cues:groups[0,i,c,i]=-1
    # Make disjoint triples; force every actual dose on every history with every final token.
    held=set(); banks={}; limit=min(len(first[c]) for c in cues)
    for c in sorted(cues,key=lambda c:len(first[c])):
        chosen=[i for n,i in first[c].items() if n not in held][:limit]
        held.update(pid[i] for i in chosen); banks[c]=chosen
    tripleList=list(zip(*(banks[c] for c in cues)))
    assert len({pid[i] for triple in tripleList for i in triple})==3*len(tripleList) and len(tripleList)>=40
    for g,tri in enumerate(tripleList):
        for i,c,j in product(tri,cues,tri):groups[1,i,c,j]=g
    print('Rebuilt',len(tripleList),'disjoint triples;',len(held),'source poems; modes 0 and 1',Counter(k[0] for k in groups))
    # Independent matching, use log of ratio rather than difference of logs.
    p=book[:,4:]; feat=t.stack([p[:,0]/p[:,1],p[:,2]/p[:,3],p[:,0]+p[:,1],p[:,2]+p[:,3]],1).log()
    box=t.tensor([.2,.2,.7,.7],dtype=D)
    expected=[]; maxerr=0.
    for c in cues:
        idxs=[i for i in eligible[c] if pid[i] not in first[c]]
        assert len(first[c])>=64
        pool=t.tensor(idxs); hist=feat[pool]; poems=book[pool,0].long()
        matched=[]; active=t.ones(N,dtype=t.bool)
        for i in first[c].values():
            errors=(hist-feat[i]).abs(); inside=t.where((errors<=box).all(1)&active[poems])[0]
            if not len(inside):continue
            ranks=t.linalg.vector_norm(errors[inside]/box,dim=1)
            j=int(pool[inside[ranks.argmin()]])
            active[pid[j]]=False
            matched.append((i,j)); groups[2,j,c,i]=-1
            ok=act[j]>=act[i]-C
            if ok:groups[3,j,c,i]=-1
            expected.append((c,i,j,S+pid[i],pos[i],S+pid[j],pos[j],act[i],act[j],act[i]-C,int(ok),*(feat[i]-feat[j]).tolist()))
        assert len(matched)>=40 and len({pid[k] for ij in matched for k in ij})==2*len(matched)
        n=len(matched); loc=sum(act[j]>=act[i]-C for i,j in matched);assert loc>=40
        print(c,'high',len([i for i in hcases if cue[i]==c]),'distinct poems',len(first[c]),'eligible',len(idxs),'matched',f'{n}/{len(first[c])}','local',loc)
        prev=[]
        for side in [0,1]:
            hist=Counter(texts[pid[x[side]]][pos[x[side]]-1] for x in matched);prev.append(hist)
        print('PREVIOUS',c,', '.join(f'{ch!r}: {v}/{n} vs {prev[1][ch]}/{n}' for ch,v in prev[0].most_common(8)))
        assert f"'時': {prev[0]['時']}/{n} vs {prev[1]['時']}/{n}" in next(s for s in orig.splitlines() if s.startswith('PREVIOUS '+c+' '))
        diff=t.stack([feat[i]-feat[j] for i,j in matched]);print('max abs log-odds (V,M), log total (V,M)',diff.abs().amax(0).tolist())
        assert (diff.abs()<=box).all()
    with open(src/'matches.tsv') as f:
        hdr,*rows=csv.reader(f,delimiter='\t'); assert len(hdr)==15
        for y,x in zip(rows,expected,strict=True):
            assert y[0]==x[0]
            maxerr=max(maxerr,max(abs(float(a)-b) for a,b in zip(y[1:],x[1:],strict=True)))
    print('matches.tsv',len(expected),'reconstructed all fields; max abs error',maxerr);assert maxerr<1.e-9
    return groups

# Capture the pre- and post-RMS state from the original reader without changing the function.
class Override:
    def __init__(self,col,value):self.col=col;self.value=value
    def __setitem__(self,key,x):
        if key=='layers.1.mlp':
            self.activations=x[:,-1].clone()
            x[t.arange(len(self.col)),-1,self.col]=self.value
        elif key=='copy': self.copy=x[:,-1].clone()

def prob(ids,col,val):
    h=Override(col,val); logm=m.forward(ids,h)[:,-1].clone()
    v=last[1]@m.unembed.T + m.W['bias'][ids.size(1)-1]
    def s(v):
        v=v/T;v[:,1]=-t.inf;return v.softmax(1)
    P=t.stack((s(v),s(logm),v.softmax(1),logm.exp()),1)
    # Raw lex + summed copy must reconstruct the last output. Use explicitly aggregated probabilities.
    cp=t.zeros_like(logm).scatter_add_(1,ids,h.copy)
    stored=P[:,2]*(1-h.copy.sum(1,keepdim=True))+cp
    close('lex+copy',stored,P[:,3])
    return P,last[0],h.activations

def close(label,x,y):
    assert x.shape==y.shape,(x.shape,y.shape)
    err=float((x-y).abs().max());assert err<1.e-9,(label,err)
    errs[label]=max(errs[label],err)

def measure(h,l):
    # h,l are [batch,arm,probability]; derive decomposition as sequential counterfactuals
    a,b=h[:,:,targets].unbind(-1); u,v=l[:,:,targets].unbind(-1)
    z=100*(a-u);j=100*(b-v); L=t.log((a*v)/(b*u))
    gainA=(a/u).log();gainB=(b/v).log()
    bignames=h[:,:,han].argsort(dim=2,descending=True)[:,:,:5];sel=han[bignames]
    changes=(h.gather(2,sel)/l.gather(2,sel)).log(); avg=changes.mean(2)
    split0=(u+v)*a/(a+b)
    shared=100*(a-split0); split=100*(split0-u)
    vals=t.stack([a*100,b*100,z,j,L,z+j,shared,split,z-j,shared*2-z-j,split*2,gainA,gainB,gainA-avg,gainB-avg,(changes<gainA.unsqueeze(-1)).double().mean(-1),(L>0).double()],2)
    return vals

def donors(batch,pages,high,acts,doses,votes):
    W=m.W['layers.1.second']; sizes=W.norm(dim=0)
    # Eligible if the neuron's entire positive contribution is at least the required length.
    needed=doses*sizes[U];possible=acts*sizes>=needed[:,None];possible[:,U]=False
    r,k=t.where(possible); n=possible.sum(1);assert (n>0).all()
    new=acts[r,k] - needed[r]/sizes[k];assert new.min()>=0
    close('matched length', (W[:,k]*(acts[r,k]-new)).norm(dim=0),needed[r])
    got=[]
    for i in range(0,len(r),48):
        w=slice(i,i+48);sel=r[w]
        after=prob(pages[sel],k[w],new[w])[0][:,:2,targets]
        pre=high[sel,:2][:,:,targets]
        gain=(pre/after).log();d=t.cat((100*(pre-after),(gain[:,:,0]-gain[:,:,1])[:,:,None]),2)
        got.append(t.cat((d,(votes[sel]>d).double()),2))
    vals=t.cat(got).split(n.tolist()); result=t.stack([v.mean(0) for v in vals])
    expected=t.tensor([[float(b[a+'_'+p+'_'+s]) for a in ('V','M') for p in ('donor','beat') for s in ('dZ','dJ','L')] for b in batch],dtype=D).reshape_as(result)
    close('control mean and beat fraction',result,expected)
    assert n.tolist()==[int(b['nDonors']) for b in batch]
    for b,count in zip(batch,n.tolist()):dcount[b['origCue']]+=count

def audit_batch(bucket):
    irows=[int(b['histIndex']) for b in bucket]; drows=[int(b['doseIndex']) for b in bucket];p=pos[irows[0]]
    x=ids[[pid[i] for i in irows],:p+1].clone(); x[:,-1]=t.tensor([m.id[b['endCue']] for b in bucket])
    base=t.tensor([act[i] for i in irows],dtype=D); donor=t.tensor([act[i] for i in drows],dtype=D);d=donor-C
    use_stock=t.tensor([b['mode']=='3' for b in bucket]); H=t.where(use_stock,base,donor);A=H-d
    assert A.min()>=0 and d.min()>0
    targets_l1=t.full((len(bucket),),U)
    h,rh,native=prob(x,targets_l1,H); l,rl,_=prob(x,targets_l1,A)
    close('residual edit',rh-rl,d[:,None]*m.W['layers.1.second'][:,U]);close('endAct',native[:,U],t.tensor([float(b['endAct']) for b in bucket],dtype=D))
    vals=measure(h,l);pred=t.tensor([[float(b[arm+'_'+key]) for arm in ('V','M','Vraw','Mraw') for key in fields] for b in bucket],dtype=D).reshape_as(vals)
    close('all four arms',vals,pred)
    # Read both states once more with the *same* high divisor. Logit gaps are before bias.
    contrast=(m.unembed[targets[0]]-m.unembed[targets[1]])/T
    def denom(r):return (r.pow(2).mean(1)+1e-6).sqrt()
    direct=(rh-rl)@contrast/denom(rh); scale=((rl@contrast)/denom(rh)-(rl@contrast)/denom(rl))
    mix=vals[:,1,4]-vals[:,0,4];has=t.isin(x,t.tensor(targets)).any(dim=1)
    close('direct+scale',direct+scale,vals[:,0,4]); close('copy absent',mix*(~has),t.zeros_like(mix))
    mech=t.stack((direct,scale,mix,has.double()),1)
    close('mechanism',mech,t.tensor([[float(b[k]) for k in ('direct','scale','copy','available')] for b in bucket],dtype=D))
    close('temperature',vals[:,:2,4]*T,vals[:,2:,4])
    natural=[idx for idx,b in enumerate(bucket) if b['mode']=='0' and b['origCue']==b['endCue']]
    if natural:
        j=t.tensor(natural);rows=t.tensor(irows)[j]
        close('natural vs stock ledger',h[j,:2][:,:,targets].flatten(1),book[rows,4:])
        donors([bucket[k] for k in natural],x[j],h[j],native[j],d[j],vals[j,:2,2:5]);
        for k in natural:
            c=bucket[k]['endCue']; diff=100*(h[k,:2]-l[k,:2]); ranks[c]+=diff;num[c]+=1
            most[c]+=(diff.argmax(1)==targets[0]).long()
            if not calib:
                # Zero edit and an explicit injected relative effect.
                z=prob(x[k:k+1],targets_l1[k:k+1],native[k:k+1,U])[0]
                close('zero-dose',z,h[k:k+1]);test=z[:,:2].log()
                for label,idx in [('common',targets),('Z-only',targets[:1])]:
                    boosted=test.clone();boosted[:,:,idx]+=.10
                    value=measure(boosted.softmax(2),test.exp())[:,:,4]
                    close('plant-'+label,value,t.full_like(value,0. if label=='common' else .10));calib.append(label)

def audit():
    global m,t,ids,texts,book,act,pid,pos,cue,targets,han,fields,orig,errs,num,dcount,most,ranks,last,D,calib
    assert 'REPLAY PASS' in (here/'output.txt').read_text()
    assert json.loads((here/'source-snapshot.json').read_text())==[list(x) for x in check('ANALYSIS-START')]
    m,t=model();D=t.float64;orig=(src/'output.txt').read_text();targets=m.encode(zjs)
    import daughter
    stock=daughter.rms_norm;last=[None,None]
    def tap(x):
        y=stock(x);last[:]=[x[:,-1].clone(),y[:,-1].clone()];return y
    with t.inference_mode():
        start=time.monotonic();texts,ids=pages(m,t);book=ledger(m,t)
        pid,pos,codes=book[:,:3].long().T.tolist(); cue=m.decode(codes);act=book[:,3].tolist()
        plan=expected_jobs(); total=len(plan); counts=Counter(k[0] for k in plan)
        buckets=defaultdict(list)
        with gzip.open(src/'effects.tsv.gz','rt') as f:
            for row in csv.DictReader(f,delimiter='\t'):
                mode,i,j=map(int,[row['mode'],row['histIndex'],row['doseIndex']]);c=row['endCue']
                assert plan.pop((mode,i,c,j))==int(row['triple'])
                assert row['origCue']==cue[i] and row['doseCue']==cue[j]
                assert int(row['histSeed'])==pid[i]+S and int(row['doseSeed'])==pid[j]+S and int(row['pos'])==pos[i]
                assert float(row['d'])==act[j]-C
                if mode!=0 or cue[i]!=c:assert int(row['nDonors'])==0 and list(row.values())[-12:]==['NA']*12
                buckets[pos[i]].append(row)
        print('effects.tsv.gz',total,'expected; per-mode',dict(counts),'missing',len(plan));assert not plan
        fields='Z% J% dZ dJ L pair baseZ splitZ diff baseDiff splitDiff logZ logJ vs5Z vs5J winZ5 ratioPositive'.split()
        han=t.tensor([i for i,s in enumerate(m.vocab) if 0x4e00<=ord(s)<=0x9fff and s not in zjs])
        num=Counter();dcount=Counter();most=defaultdict(lambda:t.zeros(2,dtype=t.long));ranks=defaultdict(lambda:t.zeros(2,len(m.vocab),dtype=D));errs=defaultdict(float);calib=[]
        daughter.rms_norm=tap
        try:
            for length in sorted(buckets):
                b=buckets[length]
                for ix in range(0,len(b),40):audit_batch(b[ix:ix+40])
                if length%10==0:print('Stock edits through input',length,'donors',dcount.total(),'elapsed',round(time.monotonic()-start,1))
        finally:daughter.rms_norm=stock
        print('Recomputed via stock.forward all',total,'high/low pairs and',dcount.total(),'donors',dcount,'calibration',calib)
        print('Maximum absolute errors',dict(errs))
        for c in cues:
            for k,a in enumerate('VM'):
                delta=ranks[c][k]/num[c];hi=delta.argsort(descending=True)[:7].tolist();lead=' '.join(f'{m.vocab[i]!r}:{delta[i]:+.7f}' for i in hi)
                line=f'TOP_PP {c} {a} {lead} rank Z/J '+ ' '.join(str(1+int((delta>delta[i]).sum())) for i in targets)
                print(line,'; descriptive ranks of means; Z won on',int(most[c][k]),'of',num[c],'individual prefixes');assert line in orig
        print('Independent match, design, readout & donor verification PASS')
        assert json.loads((here/'source-snapshot.json').read_text())==[list(x) for x in check('ANALYSIS-END')]

if __name__=='__main__':
    with open('output.txt','a',buffering=1) as out:
        sys.stdout=out
        try:audit()
        except BaseException:traceback.print_exc(file=out);raise
