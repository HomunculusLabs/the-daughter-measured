"""Independently score D97 from stock and counterfactual prefixes.
Used only torch, lane loader, stock Daughter code, D52 raw text. Comparisons to
D97 table and narrative are checks, never inputs to the experiment."""
import sys
sys.dont_write_bytecode=True
from core import *
import csv,re
from collections import defaultdict
with (src/'donors.tsv').open() as f:rows=list(csv.DictReader(f,delimiter='\t'))
assert ''.join(r['donor'] for r in rows)==m.decode(D.tolist())
assert [int(r['count']) for r in rows]==census[D].tolist()
report=(src/'output.txt').read_text()
issues=[]
def test(ok,label):
    if not ok:
        issues.append(label); print('DISCREPANCY',label)
def match(name,a,n=7):
    b=t.tensor([float(r[name]) for r in rows]); err=(a-b).abs().max().item()
    tol=0.5*10**(-n)+1e-10 if n>0 else 0
    test(err<=tol,(name,err,tol))
    print('per-donor',name,'max rounded error %.11g'%err, 'ok' if err<=tol else 'MISMATCH')
def pp(x):return '%.2f%%'%(x*100)
def median(x):return t.quantile(x.double(),.5).item()
def reg_errors(ms):
    for label,num in ms:
        test(num in report,(label,num))

def census_check():
    sheet=here.parent/'20261224-wave2-D15'/'sheet.tsv'
    counts={row.split('\t')[0]:int(row.split('\t')[1])-1 for row in sheet.read_text().splitlines() if not row.startswith('#')}
    assert [counts[c.replace(' ','␣').replace('\n','⏎')] for c in v]==census.tolist()
    print('D15 count - 1 agrees, 384/384; biases, word vectors unmodified. W/R columns 128 = 96 tags + 32 sound.')
    dup=defaultdict(list)
    for a in D.tolist():dup[tuple(X[a].tolist())].append(v[a])
    print('duplicate donor cards:',[d for d in dup.values() if len(d)>1])

def summary(name,mat,baseline,partial,halves):
    # KL arrays have target rows, candidate columns. Null checks deliberately
    # distinguish beating the old cat from beating a different donor.
    assert min(float(a.min()) for a in [mat,baseline,partial])>-1e-9
    paired=mat.diagonal(); nb=int((paired<baseline).sum()); rec=1-float(paired.mean()/baseline.mean())
    print(name,'stock=%.6f full=%.6f gain=%.6f'%(baseline.mean(),paired.mean(),(baseline-paired).mean()),'improved=%d/%d'%(nb,M),'removed',pp(rec),'failures',m.decode(D[paired>=baseline].tolist()))
    print(name, 'tags %.6f %s sound %.6f %s full beats tag %d/%d'%(partial[0].mean(),pp(1-partial[0].mean()/baseline.mean()),partial[1].mean(),pp(1-partial[1].mean()/baseline.mean()),(paired<partial[0]).sum(),M))
    reg_errors([(name,f'{baseline.mean():.6f}'),(name,f'{paired.mean():.6f}'),(name,pp(rec))])
    # Evaluate tied ranks without crediting the self-comparison.
    lower=mat<paired[:,None]-1e-10; tied=(mat-paired[:,None]).abs()<=1e-10
    alone=(lower.sum(1)==0)&(tied.sum(1)==1)
    beats=(~(lower|tied)).double()+tied.double()/2
    beats.fill_diagonal_(0); beaten=beats.sum(1)/(M-1)
    best=mat.argmin(1)
    g=seed(20261225+{'W':100,'R':101}[name])
    fake=t.stack([t.randperm(M,generator=g) for _ in range(4999)])
    permuted=mat.gather(1,fake.T).mean(0)
    p=(1+int((permuted<=paired.mean()).sum()))/(len(permuted)+1)
    inv=~t.eye(M,dtype=t.bool)
    loss_wrong=float(mat[inv].mean()); pos_wrong=float((mat<baseline[:,None])[inv].double().mean())
    print(name,'median beaten=%.6f unique first=%d/%d incl ties=%d/%d'%(median(beaten),alone.sum(),M,(~lower.any(1)).sum(),M),'all wrong avg=%.6f positive=%.6f'%(loss_wrong,pos_wrong),'4999 permutations min=%.6f mean=%.6f p=%.6f'%(permuted.min(),permuted.mean(),p))
    test(any(f'p={p:.6f}' in line and f'min={permuted.min():.6f}' in line and f'mean KL={loss_wrong:.6f}' in line for line in report.splitlines()),name+' permutations and off-diagonals')
    vec=X[D,:96]; unit=vec/vec.norm(dim=1,keepdim=True).clamp_min(1e-12)
    inner=unit@unit.T; inner.fill_diagonal_(-1e9)
    closest=inner.argsort(dim=1,descending=True,stable=True)[:,:10]
    near=beats.gather(1,closest).mean(1)
    # Investigate true cosine ties split by floating sum order. Stable sort at
    # full machine precision is the worker's registered implementation.
    robust=inner.round(decimals=12).argsort(dim=1,descending=True,stable=True)[:,:10]
    alt=beats.gather(1,robust).mean(1)
    print(name,'10 closest mean beaten',pp(near.mean()),'if coalescing cosine within rounding at 12 decimals:',pp(alt.mean()),'affected rows',int((near!=alt).sum()))
    for label,value in [('stock',baseline),('full',paired),('tag',partial[0]),('sound',partial[1]),('beat',beaten),('near',near)]:match(name+'_'+label,value)
    match(name+'_rank',lower.sum(1)+1,0); match(name+'_unique',alone.int(),0)
    want=t.tensor([j(r[name+'_best']) for r in rows]); mism=(best!=want)
    print(name,'best mismatches',int(mism.sum()))
    test(bool(((mat[J,want]-mat[J,best]).abs()<=1e-10).all()),name+' best not tied')
    for i,(b,f) in enumerate(halves):
        print(name,'split half',i+1,'gain %.6f recovered %s improved %d/%d'%((b-f).mean(),pp(1-f.mean()/b.mean()),(b>f).sum(),M))
        test(f'{name} half {i+1}: gain={(b-f).mean():.6f}' in report,name+' split')
    print(name,'告 %.5f 訴 %.5f 次 %.5f'%(paired[j('告')],paired[j('訴')],paired[j('次')]))
    for band in (census[D]<10,(census[D]>=10)&(census[D]<100),census[D]>=100):
        rec_band=pp(1-paired[band].mean()/baseline[band].mean())
        test(any(f'{name} census' in x and 'n=%d '%band.sum() in x and 'recovered='+rec_band in x for x in report.splitlines()),name+' count band '+rec_band)
    passed=nb/M>=.75 and rec>=.4 and median(beaten)>=.90 and p<=.005
    print(name,'registered decision','PASS' if passed else 'FAIL')
    return alone,passed

def fill(seq):
    # Batch causal prefill. Store histories for branching and hidden rows for
    # scoring. Independent check vs Daughter.forward in writing/reading/H.
    b,n=seq.shape; hist=Cache(b)
    h=m.embed[seq]; mask=t.ones(n,n,dtype=t.bool).triu(1)
    for l,ns in enumerate(heads):
        r=norm(h); z=linear(r,proj[l]).split(128,-1); vals=[]
        for a in range(len(ns)):
            ph=2*l+a; q,k=z[3*a:3*a+2]; keys=hist.past[ph]
            keys[:,1:n+1,:64]=k[:,:,:64]; keys[:,:n,64:]=k[:,:,64:]
            att=t.bmm(q,keys[:,:n].transpose(1,2))/(128**.5)+w['position.%d'%(a if l<2 else 2)][:n,:n]
            att.masked_fill_(mask,-t.inf)
            if l==2:
                lex=linear(r,m.unembed)+w['bias'][:n]
                draws=combine(lex.flatten(0,1),att.flatten(0,1),seq[:,None,:].expand(b,n,n).reshape(-1,n)).view(b,n,-1)
                return hist,r,draws,lex
            hist.values[ph,:,:n]=z[3*a+2]
            vals.append(t.bmm(att.softmax(2),hist.values[ph,:,:n]))
        h=h+linear(t.cat(vals,-1),out[l])
        h=h+linear(linear(norm(h),w['layers.%d.first'%l]).relu(),w['layers.%d.second'%l])

def writing(seq):
    # Per block, compute p via explicit post-temperature partition function
    # for noncats and separately compute the new cat's unnormalized score.
    sz=64; parts=[]; dr=[]; firsts=[]; des=[]; pre=[]; ferr=0
    for base in range(0,N,sz):
        bank=seq[base:base+sz,:L]; b=len(bank)
        hist,h,wt,word=fill(bank)
        pre.append(word.softmax(-1)[:,:,C])
        mass=wt.sum(-1); noncat=mass-wt[:,:,C]
        p=wt/mass[:,:,None]
        assert not (bank==C).any()
        u=(linear(h,U.flatten(0,1))+w['bias'][0,C]).div_(T).exp_().view(b,L,3,M)
        edited=u/(u+noncat[:,:,None,None]); old=p[:,:,C]
        if base==0:
            ferr=max(ferr,(p[:3]-stock(m,bank[:3]).exp()).abs().max().item())
            for ch,mode in [('愛',0),('聽',0),('次',0),('木',0),('名',1),('歲',2)]:
                met=stock(copy_model(ch,mode),bank[:3]); cp=edited[:3,:,mode,j(ch)]
                ferr=max(ferr,float((met[:,:,C]-cp.log()).abs().max()))
                # Log likelihood of the actually sampled no-cat draws.
                one=seq[:3,1:,None]; direct=(met-stock(m,bank[:3])).gather(2,one)[:,:,0].cumsum(1)
                alt=((1-cp)/(1-old[:3])).cumprod(1).log()
                ferr=max(ferr,float((direct-alt).abs().max()))
            print('W direct stock, 6 forks, full path likelihood max abs discrepancy %.4g'%ferr);assert ferr<1e-9
        # Probability of first occurrence via product over previous draws only,
        # no donor filtering. Stock likelihood ratio exactly one.
        hit=t.cat((old[:,:,None],edited[:,:,0]),2)
        survival=((1-hit[:,:-1])/(1-old[:,:-1,None])).cumprod(1)
        hit[:,1:]*=survival
        firsts.append(hit.sum(1));des.append((hit*(bank==idx['的'])[:,:,None]).sum(1))
        eligible=(bank[:,:,None]==D).cummax(1).values.logical_not().double().flatten(0,1)
        target=p.index_select(2,D).flatten(0,1)*eligible
        cards=t.cat((old[:,:,None],edited[:,:,0]),-1).flatten(0,1)
        lump=t.zeros(M,2+M+1+2,dtype=t.float64)
        lump[:,0]=target.sum(0);lump[:,1]=t.special.xlogy(target,target).sum(0)
        numer=t.empty(M,M+3); lump[:,2:3+M]=eligible.T@cards
        numer[:,:M+1]=target.T@cards.log()
        for r in (1,2):
            a=edited[:,:,r].flatten(0,1)
            lump[:,M+2+r]=(eligible*a).sum(0);numer[:,M+r]=(target*a.log()).sum(0)
        parts.append((lump,numer));dr.append(eligible.sum(0))
    print('W eligible',int(sum(dr).min()),int(sum(dr).max()))
    def reduce(portion):
        a,zz=map(sum,zip(*portion)); ref=a[:,0]; counts=a[:,2:]
        loss=(a[:,1,None]-zz)/ref[:,None]+(counts/ref[:,None]).log()
        return loss,(counts[:,1:1+M]/counts[:,:1]).log()
    z,corr=reduce(parts); halves=[]
    for sub in [parts[:len(parts)//2],parts[len(parts)//2:]]:
        q,_=reduce(sub); halves.append((q[:,0],q[J,J+1]))
    de=seq[:,:L]==idx['的']; raw=t.cat(pre); print('D52 anchor prior lift %.4fx'%(raw[de].mean()/raw[~de].mean()))
    uniq,ok=summary('W',z[:,1:M+1],z[:,0],z[:,-2:].T,halves)
    hz=t.cat(firsts); probs=hz.mean(0); se=hz.std(0)/N**.5
    share=t.cat(des).sum(0)/hz.sum(0)
    match('cat_prob',probs[1:],9); match('cat_after_de_share',share[1:])
    a=j('愛')+1
    for s,i in [('stock',0),('愛',a),('min',int(probs[1:].argmin())+1),('max',int(probs[1:].argmax())+1)]:
        print('first-cat',s,('貓' if not i else v[D[i-1]]),'%.9f (%.5f%%) SE %.9f after 的 %.2f%%'%(probs[i],100*probs[i],se[i],100*share[i]))
    delta=hz[:,a]-hz[:,0];print('all swaps median %.5f%%, 愛 minus stock paired mean %.10f, paired SE %.10f; z %.3f'%(100*median(probs[1:]),delta.mean(),delta.std()/N**.5,delta.mean()*N**.5/delta.std()))
    print('real donor incidence median',pp(median((seq[:,:,None]==D).any(1).double().mean(0))))
    clock('W done');return corr,uniq,ok

def heldout(corr):
    seq=old_poems(); g=seed(20261225+102)
    # Determine first hits by argmax over Boolean time columns, not a scan
    # of seen-set records. Truncate risk at the first cat.
    avail=(seq[:,:-1]==C).cumsum(1)==0; selected=defaultdict(list); total=0
    for k,d in enumerate(D):
        mask=((seq[:,:-1]==d)&avail).int(); first=mask.argmax(1)
        rows_i=first.nonzero().flatten(); n=len(rows_i);total+=n
        if n>128:rows_i=rows_i[t.randperm(n,generator=g)[:128]]
        for row,col in zip(rows_i.tolist(),first[rows_i].tolist()):selected[row].append((col,k))
    print('H eligible',total,'poems with at least one slot',len(selected))
    # One extra fixed placebo: shift each matched donor by +1, including
    # normalizing that wrong card on the true target's W-eligible rows.
    gains=t.zeros(M,2,2); counts=t.zeros(M); repeat=0; worst=0.;checked=0
    batch=80
    for s in range(0,len(seq),batch):
        z=seq[s:s+batch]; todo=defaultdict(list)
        for a in range(len(z)):
            for col,k in selected[s+a]: todo[col].append((a,k))
        if not todo:continue
        hist,r,wt,_=fill(z[:,:max(todo)])
        for i,work in todo.items():
            a,k=t.tensor(work).T; n=len(a); hist.end=i
            parent=a.repeat(3); digit=z[a,i]; nxt=z[a,i+1]; repeat+=int((nxt==digit).sum())
            nxt=t.where(nxt==digit,C,nxt)
            assert t.equal(digit,D[k]) and not ((z[a,:i]==C)|(z[a,:i]==digit[:,None])).any()
            model_ids=t.cat([k,(k+1)%M]); embed=t.cat((m.embed[C].expand(n,-1),E[0,model_ids]))
            u=t.cat((m.unembed[C].expand(n,-1),U[0,model_ids]))
            # placement on the shared prefix
            prev=wt[a,i-1]; left=(u*r[parent,i-1]).sum(1).add(w['bias'][i-1,C]).div(T).exp()
            left=left/(left+(prev.sum(1)-prev[:,C]).repeat(3))
            # continuation after insertion, unconditioned
            page=z[parent,:i+1].clone();page[:,-1]=C
            rw,_,_=hist.step(page,embed,u,parent)
            right=rw[t.arange(3*n),nxt.repeat(3)]/rw.sum(1)
            pair=t.stack((left,right),1).log().view(3,n,2)
            if checked<24 and (s==0 or i%13==0):
                for mode,f in enumerate([m,copy_model(v[digit[0]],0)]):
                    direct=stock(f,page[:1])[0]
                    err=(pair[mode,0]-t.stack((direct[-2,C],direct[-1,nxt[0]]))).abs().max().item()
                    worst=max(worst,err)
                checked+=1
            diff=pair[1:]-pair[0]; diff[:,:,0]-=corr[k.repeat(2),model_ids].view(2,n)
            gains.index_add_(0,k,diff.transpose(0,1)); counts.index_add_(0,k,t.ones(n))
        if (s+batch)%800==0:clock('H through '+str(s+batch))
    print('H direct checks',checked,'max abs logp discrepancy',worst,'repeat conversions',repeat); assert checked and worst<1e-9
    means=gains/counts[:,None,None]; macro=means.mean(0);micro=gains.sum(0)/counts.sum();both=(means>0).all(-1)
    print('H selected',int(counts.sum()),'covered',int((counts>0).sum()),'min',int(counts.min()),'median',median(counts),'max',int(counts.max()))
    for i,typ in enumerate(('matched','extra cyclic placebo')):
        print('H',typ,'macro %+.6f %+.6f micro %+.6f %+.6f both %d/%d (%.2f%%)'%(macro[i,0],macro[i,1],micro[i,0],micro[i,1],both[:,i].sum(),M,100*both[:,i].double().mean()))
    print('H 次 %d %+.7f %+.7f'%(counts[j('次')],means[j('次'),0,0],means[j('次'),0,1]),'nonpositive on at least one:',m.decode(D[~both[:,0]].tolist()))
    match('H_n',counts,0);match('H_place',means[:,0,0]);match('H_next',means[:,0,1]);
    passed=bool((macro[0]>.1).all() and both[:,0].double().mean()>.5)
    print('H registered decision','PASS' if passed else 'FAIL');clock('H done');return passed

if __name__=='__main__':
    with log('independent W H R'):
        census_check();seq=read_new()
        adj,wu,wp=writing(seq)
        # Small restart record of calculated mass ratios and decisions only.
        import json
        Path('w.json').write_text(json.dumps([adj.tolist(),wu.tolist(),wp]))
        hp=heldout(adj)
        from reader import reading
        ru,rp=reading(seq,summary)
        print('both unique first %d/%d'%((wu&ru).sum(),M))
        print('W R H decisions',wp,rp,hp,'score %d/3'%sum((wp,rp,hp)))
        print('comparison discrepancies:',issues)
        assert not issues
