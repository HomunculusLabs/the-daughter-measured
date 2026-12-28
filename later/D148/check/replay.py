"""Same-engine verifier. Use card dpy from D148-v. No worker code imported.
Dense causal rows, plus suffixes which see only the selected strict history and themselves.
Re-evaluate under forced text and verify the draws, rather than autoregressive KV sampling.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import os, math, time, hashlib, csv, gzip, re, warnings, itertools, collections, contextlib, traceback
warnings.filterwarnings('ignore',message='Failed to initialize NumPy')
sys.path.insert(0,str(Path.cwd().parents[1]))
from tools.common import load, Daughter, WDIR
import torch as t
t.set_default_dtype(t.float64); t.set_grad_enabled(False)
start=time.perf_counter()
src=Path('../20261227-burn-D148'); prior=Path('../20261225-burn-D97-v/fresh.txt'); disc=Path('../20261225-wave7-D52/corpus.txt.gz')
wt=Path(WDIR)/'model.safetensors'
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
def table(f):
    with open(f) as fp:return list(csv.DictReader(fp,delimiter='\t'))

def stamp(*a):print('elapsed %.1fs'%(time.perf_counter()-start),*a,flush=True)
def check(name,ok,*info):
    print('PASS' if ok else 'ERROR',name,*info,flush=True)
    if not ok:raise ValueError(name)

def prep():
    global M,C,U,W,ids,valid_chars,feat,case,out
    out=(src/'output.txt').read_text()
    print('Verifier D148-v | 2026-12-27 | worker 20261227-burn-D148 | upstream D97 and D52')
    for path in ['PREREG.md','replay.py',src/'brief.md',src/'index_line.txt',src/'followups.json',src/'output.txt']:print('pin',path,sha(path))
    check('verifier registration',sha('PREREG.md')=='ae4bae97ee83eb3d855ed0ec60d818dbc891a9f050ee479ddf47fb440638f2ee')
    check('stock start',sha(wt)==expected,sha(wt))
    for path in [disc,prior,wt]+[src/a for a in ('PREREG.md','analyze.py','selection.tsv','SENSITIVITY.md','sensitivity.py','presentation.py','edges.tsv','blocks.tsv','fresh.txt')]:
        check('digest in original',sha(path) in out,path,sha(path))
    check('worker prereg',sha(src/'PREREG.md')=='7a4ca4dd663f5469d75ef42b08172a9899d051fcbf2d018f237126c3f7be68b8')
    order=sorted(src.iterdir(),key=lambda p:p.stat().st_mtime_ns)
    print('Worker file mtimes (ns) in order, not independent proof of knowledge:')
    for p in order:print(p.name,p.stat().st_mtime_ns)
    check('mtime order',all((src/a).stat().st_mtime_ns<(src/b).stat().st_mtime_ns for a,b in [('PREREG.md','analyze.py'),('analyze.py','selection.tsv'),('selection.tsv','SENSITIVITY.md'),('SENSITIVITY.md','fresh.txt'),('fresh.txt','edges.tsv'),('edges.tsv','brief.md')]))
    M=load(threads=1); W=M.W;ids=M.id; C=ids['貓'];U=ids['＊'];case='告訴'
    check('cpu and dtype',t.get_num_threads()==1 and str(M.embed.device)=='cpu' and M.embed.dtype==t.float64 and os.nice(0)>=15,t.get_num_threads(),os.nice(0),M.embed.dtype)
    counts=(W['bias'][0].softmax(0)*57714).round().long()-1
    check('census',int(counts.sum())==57330 and counts[C]==0 and W['bias'].eq(W['bias'][0]).all(), '貓 count',int(counts[C]))
    valid_chars={s for s,x in zip(M.vocab,counts) if '\u4e00'<=s<='\u9fff' and x>0}
    feat={side:(W[side+'.meaning']@W['descriptors']).T for side in ['input','output']}
    check('projection',t.equal(M.embed,feat['input']+W['input.word'].T) and t.equal(M.unembed,feat['output']+W['output.word'].T))

def readbank(f,n,seed,spot):
    if f.suffix=='.gz':
        with gzip.open(f,'rt') as fp:text=fp.read()
    else:text=f.read_text()
    bank=[r.replace('⏎','\n') for r in text.splitlines()]
    check('stock text format',len(bank)==n and all(len(r)==81 and r[0]=='~' and set(r)<=set(ids) and '＊' not in r for r in bank),f,n,'T=0.85',seed,seed+n-1)
    for i in spot:assert M.generate('~',80,temperature=.85,seed=seed+i)==bank[i],(f,i)
    print('stock.generate',f,f'{len(spot)}/{len(spot)}',spot)
    return bank

def select(bank):
    text=(src/'PREREG.md').read_text()
    lex=set(re.search('^    (名字 .+)$',text,re.M)[1].split())
    skip=set(re.search('before counting: (.*?)\\.',text)[1].split())
    P,V,N=[re.search(' '+k+' = ([^, .]+)',text)[1] for k in 'PVN']
    def pairs(l,r):return {a+b for a,b in itertools.product(l,r)}
    pron=pairs(P,V)|pairs(V,P)
    syntax=pron|pairs(P,'的')|pairs('的',N+P)|pairs(N+V,'的')|pairs('也還又都就只亦曾未再不沒',V)|pairs(V,'了嗎呢呀啊吧')|pairs('每這那一','個朵次年夜句杯盞片滴')
    unigram=collections.Counter(''.join(bank));bigram=collections.Counter();docs=collections.Counter()
    for s in bank:
        tmp=[s[i:i+2] for i in range(len(s)-1)];bigram.update(tmp);docs.update(set(tmp))
    def ok(s):return len(set(s))==2 and set(s)<=valid_chars
    cand=sorted((s for s in lex-skip if ok(s) and docs[s]>=10),key=lambda s:(-bigram[s],s))
    available={s for s in syntax-lex-{case} if ok(s) and bigram[s]}
    print('Lexicon',len(lex),'eligible',len(cand),'available',len(available))
    def partner(word,pool):
        n=bigram[word]
        def dist(s):return (math.log(bigram[s]/n)**2+sum((math.log(unigram[a])-math.log(unigram[b]))**2/10 for a,b in zip(s,word)),s)
        return min((s for s in pool if 5*max(n,bigram[s])<=6*min(n,bigram[s])),key=dist,default=None)
    co=partner(case,available); available.remove(co)
    words=[];controls=[];left=set();right=set()
    for s in cand:
        if s[0] in left or s[1] in right:continue
        match=partner(s,available)
        if not match:continue
        words.append(s);controls.append(match);left.add(s[0]);right.add(s[1]);available.remove(match)
        if len(words)==40:break
    rot=[]
    for k in range(1,len(words)):
        x=[s[0]+words[(i+k)%len(words)][1] for i,s in enumerate(words)]
        if all(ok(s) and s not in lex and s!=case for s in x):rot.append((sum(bigram[s] for s in x),k,x))
    nf,shift,cross=min(rot)
    alt=partner(case,available & pron)
    print('Rechosen case',case,co,'panel',len(words),'allowed rotations',len(rot),'selected',shift,'rotated frequency',nf,'sensitivity',alt)
    gr=[('named',[case]),('word',words),('syntax',controls),('cross',cross),('named-control',[co])]
    rows=[(g,s,bigram[s],docs[s],unigram[s[0]],unigram[s[1]]) for g,ls in gr for s in ls]
    check('selection.tsv complete match',[[str(q) for q in r] for r in rows]==[list(r.values()) for r in table(src/'selection.tsv')],len(rows))
    check('extra alternative',alt=='念君',bigram[case],bigram[alt])
    return [r[1] for r in rows]+[alt]

TEMP=.85; L=80
class Design:
    def __init__(self,edges):
        self.edges=edges;self.a,self.b=t.tensor([M.encode(s) for s in edges]).T
        self.ca=feat['input'][self.a]+W['input.word'][:,C]
        self.cb=feat['output'][self.b]+W['output.word'][:,C]
        self.sz=len(edges)

def norm(x):return t.nn.functional.rms_norm(x,(128,),eps=1e-6)

def fan(seq,tokens,pos,x):
    # First 80 rows are real, extra queries append or replace a final token.
    # 81 columns of each attention matrix: strict past then an explicit private self slot.
    prev=t.arange(L)[None,None,:]<pos[:,:,None]
    rows=t.arange(len(seq))[:,None]
    def scores(name,h):
        q=y@W[name+'.q'].T; k=y@W[name+'.k'].T
        prior=t.nn.functional.pad(k[:,:L,:64],(0,0,1,0))
        past=t.cat((prior[:,:L],k[:,:L,64:]),-1)
        cur=t.cat((prior[rows,pos],k[:,:,64:]),-1)
        bias=W['position.'+str(h)]
        hist=(q@past.transpose(-1,-2))/math.sqrt(128)+bias[pos,:L]
        selfdot=(q*cur).sum(-1)/math.sqrt(128)+bias[pos,pos]
        return t.cat((hist.masked_fill(~prev,-t.inf),selfdot.unsqueeze(-1)),2)
    for layer in ('layers.0','layers.1'):
        y=norm(x); adds=[]
        for h in range(2):
            key=layer+'.heads.'+str(h);att=scores(key,h).softmax(-1)
            vals=y@W[key+'.v'].T
            adds.append((att[:,:,:L]@vals[:,:L]+att[:,:,L:]*vals)@W[key+'.o'].T)
        x=x+sum(adds);x=x+t.relu(norm(x)@W[layer+'.first'].T)@W[layer+'.second'].T
    y=norm(x);copy=scores('pointer',2).exp()
    raw=(y@M.unembed.T+W['bias'][pos]).exp()
    raw.scatter_add_(2,seq[:,None,:].expand(-1,raw.size(1),-1),copy[:,:,:L]);raw.scatter_add_(2,tokens.unsqueeze(-1),copy[:,:,L:])
    raw[:,:,U]=0
    return y,raw.pow_(1/TEMP)

def edited(s,style):
    a,b=M.encode(s);w={k:v.clone() for k,v in W.items()}
    if style in ('R','W'):w['descriptors'][:,C]=W['descriptors'][:,a if style=='R' else b]
    else:
        for tag,side,col in zip(style,('input','output'),(a,b)):
            if tag=='0':w[side+'.word'][:,col]=W[side+'.word'][:,C]
            elif tag=='Z':w[side+'.word'][:,col].zero_()
    z=Daughter(w,dict(config=M.c,vocab=M.vocab));assert t.equal(z.W['bias'],W['bias'])
    return z

def ref(z,pages):
    logits=z.forward(pages);logits[:,:,U]=-t.inf;return (logits/TEMP).softmax(-1)

def group(p):return t.stack((p,1-p),-1)
def rel(p,q):return (t.xlogy(p,p)-t.xlogy(p,q)).sum(-1)
fields='rn rk re rp rq wn wp wq wd an ap aq fn p00 p10 p01 p11 l00 l10 l01 l11 zero observed'.split()
errors=collections.defaultdict(float);direct=collections.Counter()
def compare(tag,m,n):
    e=float((m-n).abs().max());assert e<1e-8,(tag,e)
    errors[tag]=max(e,errors[tag]);direct[tag]+=len(m)

def piece(d,full,cut,firstseed=None,spot=False):
    seq=full[:,:L];batch=len(seq);actual=t.arange(batch)[:,None];tt=t.arange(L)[None,:].expand(batch,-1)
    # First-index order gives eligibility, without incremental seen flags.
    first=t.full((batch,len(M.vocab)),L,dtype=t.long).scatter_reduce_(1,seq,tt,reduce='amin')
    fa=first[:,d.a]; stop=t.minimum(first[:,d.b],first[:,C,None]);before=t.minimum(fa,first[:,C,None])
    put=(fa<stop);read=(cut[:,None]>0)&(cut[:,None]<=before)
    # Group all counterfactual suffixes for a poem in one attention pass.
    xbase=M.embed[seq]; pos=tt; tok=seq
    def extra(mask,where,v1,v2,reading):
        nonlocal xbase,pos,tok
        r,j=t.where(mask); n=int(mask.sum(1).max());c=mask.cumsum(1)[r,j]-1;newid=pos.size(1)+c
        xp=t.zeros((batch,2*n,128));pt=t.zeros((batch,2*n),dtype=t.long);it=t.zeros_like(pt)
        for shift,values in [(0,v1),(n,v2)]:
            xp[r,c+shift]=values[j];pt[r,c+shift]=where[r,j];it[r,c+shift]=C if reading and shift else d.a[j]
        xbase=t.cat((xbase,xp),1); pos=t.cat((pos,pt),1);tok=t.cat((tok,it),1)
        return r,j,newid,newid+n
    ri,rj,real,fake=extra(read,cut[:,None].expand_as(fa),M.embed[d.a],d.ca,True)
    fi,fj,sub,zero=extra(put,fa,d.ca,feat['input'][d.a],False)
    states,weights=fan(seq,tok,pos,xbase)
    sums=weights.sum(-1);probs=weights[:,:L]/sums[:,:L,None]
    if spot:compare('all stock probabilities',probs,ref(M,seq))
    if firstseed is not None:
        # One stream per poem, actual sampled choices conditional on each archived prefix.
        for idx,mat in enumerate(probs):
            rng=t.Generator().manual_seed(firstseed+idx)
            draws=t.cat([t.multinomial(line,1,generator=rng) for line in mat])
            assert t.equal(draws,full[idx,1:]),(firstseed+idx,t.where(draws!=full[idx,1:]))
    ans=t.zeros((d.sz,len(fields)))
    # R: two real token identifiers; cat output change is immaterial after conditioning it out.
    if ri.numel():
        rr=[];a=d.a[rj];b=d.b[rj];ii=t.arange(len(a))
        for idx in (real,fake):
            rrw=weights[ri,idx];rrw[:,C]=0;rrw[ii,a]=0;rr.append(rrw/rrw.sum(1,keepdim=True))
        p,q=rr;l,r=p[ii,b],q[ii,b]
        ans[:,:5].index_add_(0,rj,t.stack((t.ones_like(l),rel(p,q),rel(group(l),group(r)),l,r),1))
        if spot:
            for ii0 in (0,len(a)//2,len(a)-1):
                ri0=ri[ii0];pre=seq[ri0,:cut[ri0]].tolist();edge=d.edges[rj[ii0]]
                for z,last,item in ((M,int(a[ii0]),p),(edited(edge,'R'),C,q)):
                    y=ref(z,t.tensor([pre+[last]]))[0,-1];y[[C,int(a[ii0])]]=0
                    compare('direct R',item[ii0,None],(y/y.sum())[None])
    # W: reproject the cat row directly, exchanging its mass inside the final denominator.
    x=probs[:,:,d.b]; new=((states[:,:L]@d.cb.T+W['bias'][0,C])/TEMP).exp()
    y=new/(sums[:,:L,None]-weights[:,:L,C,None]+new)
    alive=tt[:,:,None]<stop[:,None,:];target=seq[:,:,None]==d.a;loc=alive&target
    for k,arr in enumerate((alive,x*alive,y*alive,x*(x/y).log()*alive,loc,x*loc,y*loc),5):ans[:,k]=arr.sum((0,1))
    ans[:,-1]=(target & (full[:,1:,None]==d.b)).sum((0,1))
    if spot:
        for k in {0,d.sz//2,d.sz-1}:
            m=alive[:,:,k];compare('direct W logp',y[:,:,k][m].log(),ref(edited(d.edges[k],'W'),seq)[:,:,C][m].log())
    # I: recompute the native, cat and zero output masses and normalize against all competitors.
    if fi.numel():
        nat=fa[fi,fj];bb=d.b[fj];catout=d.cb[fj];own=M.unembed[bb];noout=feat['output'][bb]
        def odds(cols,dest):
            others=weights[fi,cols];others.scatter_(1,bb[:,None],0.)
            bscore=((states[fi,cols]*dest).sum(1)+W['bias'][0,bb])/TEMP
            return bscore-others.sum(1).log()
        logs=t.stack((odds(sub,catout),odds(nat,catout),odds(sub,own),odds(nat,own)),1)
        zi=logs[:,3]-odds(zero,own)+odds(zero,noout)-odds(nat,noout)
        dot=((states[fi,nat]-states[fi,sub])*(own-catout)).sum(1)/TEMP
        compare('interaction dot check',dot,logs[:,3]+logs[:,0]-logs[:,1]-logs[:,2])
        ans[:,12:22].index_add_(0,fj,t.cat((t.ones(len(fi),1),logs.sigmoid(),logs,zi[:,None]),1))
        if spot:
            for idx in {0,len(fi)//2,len(fi)-1}:
                page=seq[fi[idx],:nat[idx]+1][None];edge=d.edges[fj[idx]];g={}
                for mode in ('00','10','01','11','ZZ','Z1','1Z'):
                    g[mode]=ref(edited(edge,mode),page)[0,-1,bb[idx]].logit()
                compare('direct four logit cells',logs[idx],t.stack([g[m] for m in ('00','10','01','11')]))
                compare('direct zero interaction',zi[idx,None],(g['11']-g['Z1']-g['1Z']+g['ZZ'])[None])
    return ans

def run():
    prep()
    bank=readbank(disc,4000,5200001,[0,57,1752,2633,3999]);edges=select(bank)
    assert M.generate('~',80,.85,20261227)+'\n'==(src/'poem.txt').read_text()
    print('Ritual matches stock seed 20261227',repr((src/'poem.txt').read_text()[:-1]))
    priorbank=readbank(prior,1024,9700001,[0,219,1023]);old=t.tensor([M.encode(s) for s in priorbank]);d=Design([case])
    cuts=t.randint(1,81,(1024,),generator=t.Generator().manual_seed(20261225+97))
    records=sum(piece(d,old[i:i+32],cuts[i:i+32],spot=(i==0)) for i in range(0,len(old),32))[0]
    r=float(records[1]/records[0]); w=float(records[8]/records[6])+math.log(float(records[7]/records[6]))
    src97={a['donor']:a for a in table('../20261225-burn-D97/donors.tsv')}
    check('D97 告 R / 訴 W',f'{r:.7f}'==src97['告']['R_full'] and f'{w:.7f}'==src97['訴']['W_full'],f'{r:.7f} {w:.7f}')
    fresh=readbank(src/'fresh.txt',12288,148270001,[0,127,128,2901,6302,7444,8101,11519,12287]);seq=t.tensor([M.encode(s) for s in fresh])
    print('Distinct stock texts',len(set(fresh)),'exact prior/discovery overlap',len(set(fresh)&set(priorbank+bank)))
    d=Design(edges);cuts=t.randint(1,81,(96,24),generator=t.Generator().manual_seed(148));none=t.zeros(26,dtype=t.long)
    raw=table(src/'blocks.tsv');n=d.sz-1;assert len(raw)==96*n and list(raw[0])[2:]==fields
    mx=t.zeros(len(fields));stamp('starting full verification')
    with open('replay.tsv','w') as log:
        writer=csv.writer(log,delimiter='\t',lineterminator='\n');writer.writerow(['block','edge']+fields)
        for b in range(96):
            total=t.zeros((d.sz,len(fields)));off=b*128
            for slot in (0,24,50,76,102):
                lengths=cuts[b] if slot==0 else none;lo=off+slot
                total+=piece(d,seq[lo:lo+len(lengths)],lengths,148270001+lo,spot=(b in (0,48,95) and slot==0))
            refrows=raw[b*n:b*n+n];assert [r['edge'] for r in refrows]==edges[:-1] and all(int(r['block'])==b for r in refrows)
            refvals=t.tensor([[float(r[k]) for k in fields] for r in refrows]);diff=(total[:-1]-refvals).abs().amax(0)
            assert float(diff.max())<1e-7,(b,diff);mx=t.maximum(mx,diff)
            for edge,nums in zip(edges,total.tolist()):writer.writerow([b,edge]+nums)
            if b%12==0 or b==95:stamp('block',b+1,'of 96 max cumulative block error',float(mx.max()));log.flush()
    check('independently reconstructed worker block fields',mx.max()<1e-7,len(raw),'x',len(fields),dict(zip(fields,mx.tolist())))
    print('replayed from seeds via dense teacher-forced draws:',len(fresh),'poems',len(fresh)*L,'draws; no mismatches')
    print('Full-forward / identity checks (counts, maxima)',dict(direct),dict(errors))
    print('replay.tsv',sha('replay.tsv'))
    refM=load(threads=1);check('all tensors and projections vs reload',all(t.equal(W[k],refM.W[k]) for k in W) and t.equal(M.embed,refM.embed) and t.equal(M.unembed,refM.unembed))
    check('stock end',sha(wt)==expected,sha(wt));stamp('REPLAY COMPLETE')

if __name__=='__main__':
    with open('output.txt','w',buffering=1) as f,contextlib.redirect_stdout(f):
        try:run()
        except Exception:
            traceback.print_exc(file=f);print('Interrupted, weight SHA256',sha(wt));raise
