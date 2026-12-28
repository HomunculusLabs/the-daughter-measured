"""D120. From the run directory: dispatcher/dpy analyze.py
No package installs. Generates output.txt, stock pages, design and sufficient-statistic ledgers.
"""
import sys
sys.dont_write_bytecode=True
import re, math
from replay import *
import design

class Tee:
    def __init__(self): self.f=open('output.txt','w',buffering=1)
    def write(self,x): self.f.write(x); return sys.__stdout__.write(x)
    def flush(self): self.f.flush(); sys.__stdout__.flush()

def design_gate(m,keep,final,tags):
    assert sha(design.SHEET)=='a8722038c2f63897203bc81a8c101e65eaeed696c936df72c1295d40a9ebe412'
    ch,count,bits=design.meta(); choice=design.choose(1.5,1,1,1)
    assert set(ch)==set(t.where(keep)[0].tolist())
    reconstructed=(m.W['bias'][0].exp()*57714/V).round().long()-1
    assert reconstructed.sum()==57330
    for i in ch:
        assert ch[i]==m.vocab[i] and int(reconstructed[i])==count[i]
        assert bits[i]==set(t.where(tags[i])[0].tolist())
    i,j=t.tensor([(p,q) for p,q,*_ in choice]).T; f=final+96
    dif=(tags[i]^tags[j]); exact=~dif.any(1); bit=t.where(exact,96,dif.long().argmax(1))
    assert len(i)==56 and int(exact.sum())==22 and t.cat([i,j]).unique().numel()==2*len(i) and dif.sum(-1).max()<=1
    print('D15 design checked against stock labels/tags and bias census=57330. sheet.tsv SHA256',sha(design.SHEET))
    print('D120 matched unseen dyads',len(i),'characters',2*len(i),'max 1 different tag; if present in either older page drop dyad; 0..5 + 58..95 grammar, 6..57 semantic')
    print('identical on all 96 tags',int(exact.sum()),'exact grammar',sum(g==0 for _,_,g,s,_ in choice),'exact semantic',sum(s==0 for _,_,g,s,_ in choice),'different finals',int((f[i]!=f[j]).sum()),'exact twins different finals',int(((f[i]!=f[j])&exact).sum()))
    ratios=t.tensor([math.exp(p[-1]) for p in choice]); print('training count+1 ratios cap 1.5 median %.5f max %.5f mean absolute log ratio %.5f'%(ratios.quantile(.5),ratios.max(),ratios.log().mean()))
    with open('matches.tsv','w') as out:
        print('pair\ta\tb\tca\tcb\tf_a\tf_b\tgrammar_mismatch\tsemantic_mismatch\textra_bit\tloggap',file=out)
        for k,(a,b,g,s,gap) in enumerate(choice):
            print(k,ch[a],ch[b],count[a],count[b],int(f[a]),int(f[b]),g,s,'-' if exact[k] else int(bit[k]),gap,sep='\t',file=out)
    print('matches.tsv',sha('matches.tsv'))
    return i,j,exact,bit

def classify(m,pages):
    # slot mask is indexed by query t, not by emitted character t+1.
    inside=t.zeros((len(pages),T),dtype=t.bool); end=inside.clone(); strict=end.clone()
    for row,ids in enumerate(pages.tolist()):
        text=m.decode(ids); line=[]; found=[]
        for u,c in enumerate(text):
            if c in DELIMS:
                if line:
                    found.append(line); end[row,line[-1]-1]=True
                    if len(line)>1: inside[row,[p-1 for p in line[:-1]]]=True
                    if len(line)>2: strict[row,[p-1 for p in line[1:-1]]]=True
                line=[]
            elif c not in SIGNS: line.append(u)
        second=[[k for k in range(a.start(),a.end()-1) if text[k] not in SIGNS] for a in re.finditer('[^。？！\n~]*[。？！\n~]',text)]
        assert found==[a for a in second if a]
    late=(t.arange(T)>=LATE).expand_as(inside)
    assert not (inside&end).any() and not (strict&~inside).any()
    return {'all':late,'interior':inside&late,'end':end&late,'strict':strict&late}

def labels(ids,keep,final,src):
    # Omit all signs, including from history sets. h changes sign on exchanging poems.
    seen=t.zeros((len(ids),T,V),dtype=t.float64).scatter_(2,ids.unsqueeze(-1),1.).cumsum(1)>0
    eligible=keep&~(seen|pagepair(seen))
    presence=F.pad(src[ids[:,:-OLD]].cumsum(1)>0,(0,0,OLD,0))
    h=(presence.double()-pagepair(presence).double())[...,final]*keep
    assert (eligible==pagepair(eligible)).all() and (h==-pagepair(h)).all()
    return eligible,h

def denom_logits(v,eligible): return v.masked_fill(~eligible,-t.inf).softmax(-1)

def score(v,eligible,h): return (denom_logits(v,eligible)*h).sum(-1)

def anchor(m,static,errs):
    file=D73/'confirm-stock.txt'; ledger=D73/'pairs.tsv'
    assert sha(file)=='298ec4d56a43a87b02d381439ed5df08806a5f0eaae49d0f26de9d836a668ea7'
    assert sha(ledger)=='dabf606c7bd43307e8bc4cc5e3762dfc645ed330d9c5ec0e52bd1e91acea97a1'
    keep,final,src,_,tab=static
    pages=t.tensor([m.encode(s.replace('␠',' ').replace('⏎','\n')) for s in file.read_text().splitlines()]); assert pages.shape==(1536,81)
    names=['sound.stock','sound.off','sound.oldoff']
    with ledger.open() as inp: ref=t.tensor([[float(r[k]) for k in names] for r in csv.DictReader(inp,delimiter='\t')])
    print('D73 anchor holdout',sha(file),'ledger',sha(ledger),flush=True)
    rows=[]
    for n,ids in enumerate(pages[:,:T].split(BATCH)):
        ok,h=labels(ids,keep,final,src); base,head,aold=layer0(m,ids,tab,errs)
        v,r=logits(m,base); u,y=logits(m,base-head); w,_=logits(m,base-aold@tab['old'][ids])
        if not n: direct_gates(m,ids,v,r,u,y,ok,aold,tab,errs)
        s=score(v,ok,h); mat=t.stack([s,s-score(u,ok,h),s-score(w,ok,h)],-1)
        rows.append(mat[:,LATE:].reshape(-1,2*(T-LATE),3).mean(1))
    out=t.cat(rows); assert out.shape==ref.shape
    verify(errs,'D73 per pair stock off oldoff',out-ref)
    for k,label in enumerate(names): print('D73 anchor',label,'pairs',len(out),'stored %.7f replay %.7f = %+.5f pp'%(ref[:,k].mean(),out[:,k].mean(),out[:,k].mean()*100))
    assert [f'{x:.7f}' for x in out.mean(0)]==['0.0090394','0.0048322','0.0035091']
    print('D73 anchor PASS; 0.48 pp source, half-size bar 0.24 pp',flush=True)

def remove_writes(ids,head,aold,tab,errs,diagnostics):
    yield 'off',head
    def wr(label): return aold@tab[label][ids]
    sound=wr('sound'); tags=wr('tags'); mag=sound.norm(dim=-1,keepdim=True)
    def normalize(z,name):
        length=z.norm(dim=-1,keepdim=True)
        bad=(mag>0)&(length==0)
        if bad.any():
            diagnostics[name+'.fallback']+=int(bad.sum())
            z=t.where(bad,tags,z); length=z.norm(dim=-1,keepdim=True)
            assert not ((mag>0)&(length==0)).any()
        result=z*(mag/t.where(length>0,length,1.0))
        verify(errs,'equal query norm after OV',result.norm(dim=-1,keepdim=True)-mag)
        return result
    yield 'old',wr('old'); yield 'sound',sound
    yield 'final',wr('final'); yield 'rest',wr('rest'); yield 'han',wr('han')
    yield 'tags',normalize(tags,'tags')
    for k in range(24):
        key='tag%02d'%k
        yield key,normalize(wr(key),key)

def reference(m,ids,ok,h,valid,x,final,design_tuple,tags,keep,stock,cut,errs):
    # Non-vectorized crosscheck: all characters in several slots, both pages.
    a,b,_,_=design_tuple
    for q in range(4):
        for step in (12,19,43,79):
            p=ids[q].tolist(); u=ids[q^1].tolist()
            old=[c for c in p[:step-OLD+1] if keep[c]]; opp=[c for c in u[:step-OLD+1] if keep[c]]
            active=set(t.where(tags[old+opp].any(0))[0].tolist()); seen=set(p[:step+1]+u[:step+1]); r=set(final[old].tolist()); s=set(final[opp].tolist())
            for c in range(V):
                assert bool(ok[q,step,c])==(c not in seen and bool(keep[c]))
                if keep[c]: assert h[q,step,c]==int(int(final[c]) in r)-int(int(final[c]) in s)
            for k,(i,j) in enumerate(zip(a.tolist(),b.tolist())):
                ti=set(t.where(tags[i])[0].tolist()); tj=set(t.where(tags[j])[0].tolist())
                good=i not in seen and j not in seen and ti&active==tj&active
                assert good==bool(valid[q,step,k])
                if good:
                    sign=h[q,step,i]-h[q,step,j]; assert sign==x[q,step,k]
                    ps=stock[q,step,[i,j]].softmax(0); alt=cut[q,step,[i,j]].softmax(0)/ps
                    d=(stock[q,step,i]-stock[q,step,j])-(cut[q,step,i]-cut[q,step,j])
                    verify(errs,'mass balancing vs direct inverse weighting',sign*((.5-alt[0]/alt.sum())-(d.sigmoid()-.5)))

# Sufficient statistics: for each metric save numerator per independent page pair,
# and for sign permutations also its total attributed to each vocabulary dyad.
class Book:
    def __init__(self):
        self.clusters=defaultdict(list); self.dyads=defaultdict(float)
    def put(self,k,z,dyad=False):
        if dyad: self.dyads[k]=self.dyads[k]+z.double().sum((0,1))
        self.clusters[k].append(z.double().reshape(len(z)//2,-1).sum(-1))
    def seal(self):
        self.clusters={k:t.cat(v) for k,v in self.clusters.items()}
        for k,x in self.dyads.items(): assert math.isclose(float(x.sum()),float(self.clusters[k].sum()),abs_tol=1e-8)
        for name,store in [('page_pairs',self.clusters),('vocab_pairs',self.dyads)]:
            keys=list(store); rows=t.stack(list(store.values()),1); assert t.isfinite(rows).all()
            path=name+'.tsv'
            with open(path,'w') as out:
                print('id',*keys,sep='\t',file=out)
                for n,z in enumerate(rows.tolist()): print(n,*map(repr,z),sep='\t',file=out)
            print(path,'shape',*rows.shape,'sha256',sha(path))

def measure(m,data,static,matching,errs):
    keep,final,src,tags,tab=static; a,b,exact,bit=matching
    masks=classify(m,data); print('completed line parsing matched scan vs regex on',len(data),'pages',flush=True)
    book=Book(); diagnostics=defaultdict(int)
    for offset in range(0,len(data),BATCH):
        sl=slice(offset,offset+BATCH); ids=data[sl,:T]; groups={key:val[sl] for key,val in masks.items()}
        ok,h=labels(ids,keep,final,src)
        seen_tags=F.pad(tags[ids[:,:-OLD]].cumsum(1)>0,(0,1,OLD,0))
        valid=ok[...,a]&ok[...,b]&~(seen_tags|pagepair(seen_tags))[...,bit]
        assert (valid==pagepair(valid)).all()
        x=h[...,a]-h[...,b]; flat=valid&(x==0)
        base,head,aold=layer0(m,ids,tab,errs); v,hidden=logits(m,base)
        logratio=v[...,a]-v[...,b]; probs=denom_logits(v,ok); stock=(probs*h).sum(-1)
        verify(errs,'stock unseen normalization',probs.sum(-1)-1)
        mass=(mixed(m,ids,v,hidden)*ok).sum(-1)
        book.put('mass',mass*groups['all'])
        for g,mask in groups.items():
            use=mask[...,None]&valid; key=g+'.'
            book.put(key+'n',mask); book.put(key+'stock',stock*mask)
            book.put(key+'exclusive',(probs*h.abs()).sum(-1)*mask)
            book.put(key+'valid',use,True); book.put(key+'active',use&~flat,True)
            book.put(key+'exact',use&exact,True)
            book.put(key+'exactactive',use&exact&~flat,True)
            book.put(key+'support',((probs[...,a]+probs[...,b])*use).sum(-1))
            book.put(key+'slots_any',use.any(-1))
            book.put(key+'injected',use*x*((.02*x).sigmoid()-.5),True)
        for label,w in remove_writes(ids,head,aold,tab,errs,diagnostics):
            if label!='off': verify(errs,'no old write before t=4',w[:,:OLD])
            u,y=logits(m,base-w)
            if not offset:
                if label=='off':
                    direct_gates(m,ids,v,hidden,u,y,ok,aold,tab,errs)
                    reference(m,ids,ok,h,valid,x,final,matching,tags,keep,v,u,errs)
                if label in ('old','sound','final','rest','tags','tag00'):
                    cond=mixed(m,ids,u,y)*ok; cond=cond/cond.sum(-1,True)
                    verify(errs,'patch unseen mixed vs vocabulary',cond-denom_logits(u,ok))
            alt_score=score(u,ok,h); loss=stock-alt_score; otherlr=u[...,a]-u[...,b]; d=logratio-otherlr
            balanced=x*(d.sigmoid()-.5); natural=x*(logratio.sigmoid()-otherlr.sigmoid())
            for g,mask in groups.items():
                use=valid&mask[...,None]; key=g+'.'
                book.put(key+'D73.'+label,loss*mask)
                book.put(key+'bal.'+label,balanced*use,True)
                book.put(key+'nat.'+label,natural*use,True)
                book.put(key+'twins.'+label,balanced*(use&exact),True)
                if label=='sound' and g=='interior':
                    book.put(key+'plus',use*x*((d+.02*x).sigmoid()-.5),True)
                    book.put(key+'minus',use*x*((-d+.02*x).sigmoid()-.5),True)
        if (offset+BATCH)%192==0: print('fixed-page batches through',offset+BATCH,flush=True)
    print('fallbacks when subset norm zero & sound nonzero',sum(diagnostics.values()),dict(diagnostics))
    book.seal(); return book

def main():
    start=time.monotonic(); before=sha(PR); m=init(); errs=defaultdict(float)
    print('Code SHA256',[(name,sha(name)) for name in ['design.py','replay.py','analyze.py','stats120.py']])
    static=table(m,errs); matching=design_gate(m,static[0],static[1],static[3])
    anchor(m,static,errs); data=make_pages(m,errs); book=measure(m,data,static,matching,errs)
    report_errors(errs); print('weights read-only; QK frozen at L0, downstream rerun; 12..79, older lag >=4, t predicts t+1; no training')
    from stats120 import summarize
    summarize(book.clusters,book.dyads)
    hashgate('end'); assert sha(PR)==before
    print('D120 COMPLETE elapsed %.1f s'%(time.monotonic()-start))
if __name__=='__main__':
    sys.stdout=Tee(); main()
