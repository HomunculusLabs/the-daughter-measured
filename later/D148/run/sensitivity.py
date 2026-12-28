"""D148 supplementary check. dpy sensitivity.py after dpy analyze.py.
Read selections and saved fresh poems; no generation. Append a labeled section.
Recompute the case separately, using dense sequence passes not incremental KV.
"""
import sys
sys.dont_write_bytecode=True
import math, csv, time, os, hashlib, gzip, contextlib, traceback
from pathlib import Path
from collections import Counter
import analyze as a
from analyze import t, norm, T, N, L, G, K, rng, gate, sha, prob, fork, progress
P='我你妳她他君汝吾';V='愛來去唱聽見知記忘問說給想要等答回喚望寫看念疼叫走笑買留學識尋等願穿教告讓隨在有是能會';U='年月花夢春歌聲歲名字人風天心夜雨梨秋雪冬玉手頭衣星詩琴家雲信影水'
CSET={l+r for left,right in [(P,V),(V,P)] for l in left for r in right}
REG='61e991a5e7688f5826f3105a9770ea67d168d89035be595a7762c3704bfc8ec4'

def reader(path):
    with open(path) as f:return list(csv.DictReader(f,delimiter='\t'))

def select():
    sel=reader('selection.tsv');used={r['edge'] for r in sel if 'syntax'==r['kind'] or 'case-ctrl'==r['kind']}
    veto=set(Path('PREREG.md').read_text().split('Candidate list:\n\n')[1].split('\n\n')[0].split())|{a.CASE}
    with gzip.open(a.archive,'rt') as f:bank=a.parse(f)
    uni=Counter(''.join(bank));bi=Counter(s+t for p in bank for s,t in zip(p,p[1:]))
    candidates=[]
    for edge in sorted(CSET-used-veto):
        if not set(edge)<=a.han or edge[0]==edge[1] or not bi[edge]:continue
        z=bi[edge]/bi[a.CASE]
        if max(z,1/z)>1.20:continue
        cost=math.log(z)**2+0.10*sum(math.log(uni[u]/uni[v])**2 for u,v in zip(a.CASE,edge))
        candidates.append((cost,edge))
    print('Extra pronoun/verb candidates by discovery count only',len(candidates))
    if not candidates:return None
    match=min(candidates)[1];print('D52 count and endpoint counts',*(f'{x} {bi[x]} ({uni[x[0]]},{uni[x[1]]})' for x in [a.CASE,match]))
    return match

def group_sensitivity(rows):
    w=[r for r in rows if r['kind']=='word'];c=[r for r in rows if r['kind']=='syntax'];assert len(w)==len(c)
    strict=CSET|{'的'+u for u in U}|{v+'了' for v in V}
    one=[i for i,row in enumerate(c) if row['edge'] in strict]
    two=[i for i,row in enumerate(w) if row['edge'] not in '每年 我們 還是 這裏 多少 怎麼 只有 如何 可以 以後'.split() and c[i]['edge'] not in '也是 還有 還給 就是 不會 都是 這個 每個'.split()]
    for tag,index in [('strict syntax',one),('content sensitivity',two)]:
        print(tag,'n',len(index),' '.join(w[i]['edge']+':'+c[i]['edge'] for i in index))
        for field in ('J','lI'):
            x,y=[[float(r[i][field]) for i in index] for r in [w,c]]
            lo=.50 if field=='J' else 0.
            print('%s %s word %.6f vs syntax %.6f difference %.6f; above %.2f: %d/%d vs %d/%d'%(tag,field,sum(x)/len(x),sum(y)/len(y),(sum(x)-sum(y))/len(x),lo,sum(z>lo for z in x),len(x),sum(z>lo for z in y),len(y)))

def dense(ids):
    m=a.m;W=a.W;x=m.embed[ids]
    for layer in range(2):
        r=norm(x);vals=[]
        for h in range(2):
            name=f'layers.{layer}.heads.{h}'
            att=m._scores(r,name,h).softmax(-1);vals.append(att@(r@W[name+'.v'].T)@W[name+'.o'].T)
        x=x+(vals[0]+vals[1]);x=x+(norm(x)@W[f'layers.{layer}.first'].T).relu()@W[f'layers.{layer}.second'].T
    r=norm(x);u=r@m.unembed.T+W['bias'][:ids.size(1)];s=m._scores(r,'pointer',2)
    mx=t.cat([u,s],dim=2).softmax(2);p=mx[:,:,:384].scatter_add(2,ids[:,None,:].expand_as(s),mx[:,:,384:]);p[:,:,a.star]=0
    return r,(p.log()/T).softmax(2)

def batched(model,mat):
    return t.cat([prob(model,sub)[:,-1,:] for sub in mat.split(64)])

def measure(words):
    seq=a.ids_of(a.parse(Path('fresh.txt').read_text().splitlines()));assert len(seq)==N
    left,right=t.tensor([a.m.encode(x) for x in words]).T
    # W: brute normalization across places after calculating the edited hazard
    # from the unedited non-cat partition and the new cat logit, not a slot KL sum.
    C=a.C;out=[];gr=[fork(w[1],card=True) for w in words];du=t.stack([m.unembed[C]-a.m.unembed[C] for m in gr])
    worst=0.
    for si in range(0,N,32):
        ids=seq[si:si+32,:L];r,p=dense(ids);x=p[:,:,right]
        q=p[:,:,C,None];changed=q*(r@du.T/T).exp();y=changed/(changed+(1-q))
        if si==0:
            worst=max(worst,a.err(p-prob(a.m,ids)))
            for j,m in enumerate(gr):
                allowed=(ids==C).cumsum(1)==0
                worst=max(worst,a.err(y[:,:,j][allowed].log()-prob(m,ids)[:,:,C][allowed].log()))
        out.append(t.stack([x,y],-1))
        if (si+32)%4096==0:progress('supplement dense W %d/%d'%(si+32,N))
    gate('dense sampler + materialized W',worst<1e-8,f'maximum error {worst:.3g}')
    allp=t.cat(out)
    lengths=t.zeros(N//G,G,dtype=t.long);lengths[:,:K]=t.randint(1,L+1,(N//G,K),generator=rng(148));lengths=lengths.flatten()
    ans=[]
    for j,edge in enumerate(words):
        A,B=int(left[j]),int(right[j]);ids=seq[:,:L]
        ok=((ids==B)|(ids==C)).cumsum(1)==0
        loc=(ids==A)[ok];vec=allp[:,:,j][ok];vec/=vec.sum(0);wk=a.KL(vec[:,0],vec[:,1]);ws=vec[loc].sum(0);we=a.binary(*ws)
        # R: direct stock forward vs a separate full descriptor fork, actual appended cat.
        mf=fork(edge[0],card=True);keep=t.ones(384,dtype=t.bool);keep[[C,A,a.star]]=False
        valid=keep.nonzero().flatten();res=[]
        for ln in range(1,81):
            prefix=ids[lengths==ln,:ln];prefix=prefix[~((prefix==A)|(prefix==C)).any(1)]
            if not len(prefix):continue
            pair=[]
            for model,last in [(a.m,A),(mf,C)]:
                y=batched(model,t.cat([prefix,t.full((len(prefix),1),last)],1))[:,keep];pair.append(y/y.sum(1,keepdim=True))
            x,y=pair;p=x[:,valid==B].flatten();q=y[:,valid==B].flatten()
            res.append(t.stack([a.KL(x,y),a.binary(p,q),p,q],1))
        rr=t.cat(res);rk,re,pr,qr=rr.mean(0)
        J=min(re/rk,we/wk) if pr>qr and ws[0]>ws[1] else 0.
        # Four materialized fixed-bias arms for the identical natural opportunities.
        present=ok&(ids==A)&((ids==A).cumsum(1)==1);i,l=present.nonzero(as_tuple=True)
        mats=[fork(edge,fi=u,fo=v) for u,v in ((0,0),(1,0),(0,1),(1,1))];acc=[]
        for k in l.unique().tolist():
            batch=ids[i[l==k],:k+1];acc.append(t.stack([batched(m,batch)[:,B] for m in mats],1))
        probs=t.cat(acc);lp=probs.logit().mean(0);I=lp[3]-lp[1]-lp[2]+lp[0]
        obs=int(((ids==A)&(seq[:,1:]==B)).sum())
        row=dict(observed=obs,rn=len(rr),rk=rk,re=re,rs=re/rk,rp=pr,rq=qr,wn=int(ok.sum()),an=int(loc.sum()),wk=wk,we=we,ws=we/wk,wap=ws[0],waq=ws[1],J=J,fn=len(i),lI=I)
        for tag,v in zip(('p00','p10','p01','p11'),probs.mean(0)):row[tag]=v
        print(edge,'dense independent arithmetic',' '.join('%s=%.7f'%(k,x) for k,x in row.items()));ans.append(row)
    return ans

def main():
    old=Path('output.txt').read_text();assert 'VERDICT D148' in old and 'BEGIN supplementary sensitivity' not in old
    print('\nBEGIN supplementary sensitivity: after discovery, before fresh outcomes inspected; no verdict weight.')
    print('sensitivity.py sha256',sha(__file__));gate('supplement plan',sha('SENSITIVITY.md')==REG,sha('SENSITIVITY.md'))
    gate('unchanged stock and inputs',sha(a.weight)==a.SHA and sha('PREREG.md')==a.PRER and all(sha(p) in old for p in ['fresh.txt','selection.tsv','edges.tsv','analyze.py',a.archive]))
    a.m=a.load(threads=1);a.W=a.m.W;a.C=a.m.id['貓'];a.idc=a.m.id;a.star=a.m.id['＊'];a.V=a.m.vocab
    a.han={ch for ch in a.V if '\u4e00'<=ch<='\u9fff' and ch not in '貓幸'}
    assert t.get_num_threads()==1 and os.nice(0)>=15
    match=select();rows=reader('edges.tsv');group_sensitivity(rows)
    if match:
        case,alt=measure([a.CASE,match]);difference=max(abs(float(v)-float(rows[0][k])) for k,v in case.items());gate('case vs edges.tsv rounded to 7 places',difference<1e-7,'max %.4g'%difference)
    ref=a.load(threads=1);gate('supplement stock reload',all(t.equal(a.W[k],ref.W[k]) for k in ref.W))
    gate('supplement weight sha256 end',sha(a.weight)==a.SHA,sha(a.weight))
    print('END supplementary sensitivity; original verdict unchanged.');progress('sensitivity complete')
if __name__=='__main__':
    with open('output.txt','a',buffering=1) as fp,contextlib.redirect_stdout(fp):
        try:main()
        except BaseException:
            traceback.print_exc(file=fp);print('SUPPLEMENT BLOCKED; weight SHA256',sha(a.weight));raise
