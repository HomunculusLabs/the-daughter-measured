"""D189. From this run dir: dispatcher/dpy analyze.py
Read-only external inputs; local results. All tests are on fixed prefixes, float64, CPU.
"""
import sys
sys.dont_write_bytecode = True
import csv, copy, hashlib, math, os, re, time
from collections import defaultdict
from pathlib import Path
import torch as t
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'tools'))
from common import load, WDIR, poem
from daughter import rms_norm

WEIGHT = Path(WDIR)/'model.safetensors'
HASH = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
D120 = HERE.parent/'20261227-burn-D120'
D73 = HERE.parent/'20261225-burn-D73'
PINS = {WEIGHT: HASH,
    D120/'fresh.txt': '760ce0450d39609d4696b5ee9ceb52c59603883bd2b49ff7b7c50dd2c11f98a0',
    D120/'matches.tsv':'d6340d0f3c2cf72f2042d8645808c196ef233ff6604e2259178898c436b22f04',
    D120/'page_pairs.tsv':'a1437d3ba0ef81173f89e4ef4315cb6babfb309f03bf427baf96656fc0df0176',
    D73/'core.py':'c48baf22f37a5b63c68677f9b2e385e61200fc9bca5052c50d87ed70d845d4d4'}
N, SEED, B, T, OLD, FIRST = 3072, 1892701000, 32, 80, 4, 12
H = 'layers.0.heads.1'
SIGNS='~＊。\n，？！ '
ENDS='。？！\n~'
t.set_default_dtype(t.float64)
t.set_grad_enabled(False)
errors=defaultdict(float)

def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()

def near(name,delta,eps=1e-9):
    err=delta.abs().max().item()
    assert err<eps,(name,err)
    errors[name]=max(errors[name],err)

class Tee:
    def __init__(self): self.out=open('output.txt','w',buffering=1,encoding='utf-8')
    def write(self,s): self.out.write(s); return sys.__stdout__.write(s)
    def flush(self): self.out.flush(); sys.__stdout__.flush()

def checkfiles(stage,local):
    for path,expected in {**PINS,**local}.items():
        digest=sha(path); print(stage,'SHA256',Path(path).name,digest,flush=True)
        assert expected==digest

class Design:
    def __init__(self,m):
        W=m.W; D=W['descriptors']; O=W['output.meaning']; self.m=m
        keep=t.tensor([c not in SIGNS for c in m.vocab]); assert keep.sum()==376
        self.keep=keep; self.tags=(D[:96].T>0) & keep[:,None]
        self.f=D[96:115].argmax(0)
        assert (D[96:115].amax(0)[keep]>0).all()
        self.features=t.cat([F.one_hot(self.f,19).bool()&keep[:,None],self.tags],1)
        count=(W['bias'][0].exp()*(57714/384)).round().long()-1
        assert int(count.sum())==57330
        with (D120/'matches.tsv').open() as fp: rows=list(csv.DictReader(fp,delimiter='\t'))
        self.a,self.b=t.tensor([[m.id[r[c]] for c in ('a','b')] for r in rows]).T
        a,b=self.a,self.b
        assert len(rows)==56 and t.cat([a,b]).unique().numel()==112 and keep[a].all() and keep[b].all()
        mism=self.tags[a]^self.tags[b]; eq=~mism.any(1); self.eq=eq
        self.bit=t.where(eq,96,mism.long().argmax(-1)); assert int(eq.sum())==22 and int(mism.sum(1).max())<=1
        assert t.equal(D[:96,a[eq]],D[:96,b[eq]])
        for i,r in enumerate(rows):
            assert int(r['pair'])==i and (r['extra_bit']=='-' if eq[i] else int(r['extra_bit'])==int(self.bit[i]))
            for c,u in [('a',a),('b',b)]:
                assert int(self.f[u[i]])+96==int(r['f_'+c]) and int(count[u[i]])==int(r['c'+c])
        ratios=(count[a]+1)/(count[b]+1); assert t.maximum(ratios,1/ratios).max()<=1.5
        self.names=[r['a']+r['b'] for r in rows]
        # 4 projected output blocks. No thresholding, no winner-take-all in a readout.
        out={'word':W['output.word'],'tags':O[:,:96]@D[:96], 'final':O[:,96:115]@D[96:115], 'rest':O[:,115:]@D[115:]}
        self.V={k:u[:,a]-u[:,b] for k,u in out.items()}
        self.dv=m.unembed[a].T-m.unembed[b].T
        self.bias=W['bias'][:T,a]-W['bias'][:T,b]
        D2=D.clone(); D2[96:115]=0
        self.no_final=W['output.word']+O@D2
        near('rebuild unembedding',sum(out.values())-m.unembed.T)
        near('sum paired readout vectors',sum(self.V.values())-self.dv)
        assert self.V['tags'][:,eq].count_nonzero()==0
        self.in_absent=(W['input.word']+W['input.meaning'][:,:96]@D[:96]).T
        self.in_sound=(W['input.meaning'][:,96:]@D[96:]).T
        self.scale=(m.embed.square().mean(-1,True)+1e-6).sqrt()
        self.pos=W['position.1'][:T,:T].masked_fill(t.ones(T,T,dtype=t.bool).triu(1),-t.inf).softmax(-1)
        self.lag=t.ones(T,T,dtype=t.bool).tril(-OLD)
        print('D120 panel frozen 56 disjoint pairs 112 Han; count+1 ratio <=1.5; <=1 differing tag, 22 identical tags;',int((self.f[a]!=self.f[b]).sum()),'distinct-final pairs;',int(((self.f[a]!=self.f[b])&eq).sum()),'distinct among twins')
        print('U blocks: output.word, projected tags 0..95, finals 96..114, remaining sound 115..127; exact projected tag-vector differences on twins max',float(self.V['tags'][:,eq].abs().max()))
        r=rows[self.names.index('夕宵')]; print('Example 夕 宵 counts',r['ca'],r['cb'],'dominant final rows',r['f_a'],r['f_b'],'extra tag',r['extra_bit'])
        Path('matches.tsv').write_bytes((D120/'matches.tsv').read_bytes())

    def cases(self,ids,spot=False):
        a,b=self.a,self.b; partner=t.arange(len(ids))^1
        assert len(ids)%2==0
        # Prefix through t included. Exclude ANY word seen on either page, even if not an older word.
        first=t.full((len(ids),384),T,dtype=t.long)
        first.scatter_reduce_(1,ids,t.arange(T).expand_as(ids),reduce='amin')
        seen_at=t.minimum(first,first[partner]); unseen=(t.arange(T)[None,:,None]<seen_at[:,None,:])&self.keep
        # Feature set at t uses source positions 0..t-4 inclusive.
        feat=F.pad(self.features[ids[:,:-OLD]].long().cumsum(1)>0,(0,1,OLD,0))
        own=feat[...,:19].double(); h=own-own[partner]
        x=h[...,self.f[a]]-h[...,self.f[b]]
        eligible=(unseen[...,a]&unseen[...,b]&~(feat|feat[partner])[...,19+self.bit])
        assert t.equal(eligible,eligible[partner]) and t.equal(x,-x[partner])
        if spot:
            tags=[set(t.where(r)[0].tolist()) for r in self.tags]; finals=self.f.tolist()
            for row in range(4):
                for step in (3,4,12,18,39,59,79):
                    p,q=ids[row].tolist(),ids[row^1].tolist(); seen=set(p[:step+1]+q[:step+1]); fs=[]; active=set()
                    for s in (p,q):
                        old=[v for v in s[:step-OLD+1] if self.keep[v]]
                        fs.append({finals[v] for v in old}); active.update(*(tags[v] for v in old))
                    def val(i): return int(finals[i] in fs[0])-int(finals[i] in fs[1])
                    for k,(i,j) in enumerate(zip(a.tolist(),b.tolist())):
                        assert int(x[row,step,k])==val(i)-val(j)
                        assert bool(eligible[row,step,k])==(i not in seen and j not in seen and tags[i]&active==tags[j]&active)
        return eligible,x,unseen

def slots(m,pages):
    # Use completed spans only. Check with an independent reverse pass, incl. incomplete last line.
    mask=t.zeros((len(pages),T),dtype=t.bool); strict=mask.clone()
    for row,seq in enumerate(pages.tolist()):
        s=m.decode(seq); assert len(s)==T+1 and s[0]=='~'
        for z in re.finditer('[^。？！\n~]*[。？！\n~]',s):
            q=[u-1 for u in range(z.start(),z.end()-1) if s[u] not in SIGNS and u>0]
            if len(q)>1: mask[row,q[:-1]]=True
            if len(q)>2: strict[row,q[1:-1]]=True
        check=set(); inner=set(); after=None
        for u in range(T,0,-1):
            if s[u] in ENDS: after=0
            elif s[u] not in SIGNS and after is not None:
                if after>0:
                    check.add(u-1); j=u-1
                    while s[j] in ' ，': j-=1
                    if s[j] not in ENDS: inner.add(u-1)
                after+=1
        assert check==set(t.where(mask[row])[0].tolist()) and inner==set(t.where(strict[row])[0].tolist())
    mask[:,:FIRST]=False; strict[:,:FIRST]=False; assert not (strict&~mask).any()
    return mask,strict

def head(m,y,l,i):
    n=f'layers.{l}.heads.{i}'
    p=m._scores(y,n,i).softmax(-1)
    return p,(p@(y@m.W[n+'.v'].T))@m.W[n+'.o'].T

def finish(m,x):
    for l in (0,1):
        if l:
            h=rms_norm(x); x=x+(head(m,h,l,0)[1]+head(m,h,l,1)[1])
        z=(rms_norm(x)@m.W[f'layers.{l}.first'].T).relu()
        x=x+z@m.W[f'layers.{l}.second'].T
    return rms_norm(x)

def mixed(m,ids,h,U):
    logit=h@U+m.W['bias'][:T]
    v=t.cat([logit,m._scores(h,'pointer',2)],-1).softmax(-1)
    return v[...,:384].scatter_add(2,ids[:,None,:].expand(-1,T,-1),v[...,384:]).log()

def replay(des,ids,anchor,spot):
    m=des.m; W=m.W; emb=m.embed[ids]; norm=rms_norm(emb)
    other=head(m,norm,0,0)[1]; qk,full=head(m,norm,0,1)
    v=norm@W[H+'.v'].T; ot=W[H+'.o'].T
    def run(write): return finish(m,emb+(other+write))
    def project(a): return (a@v)@ot
    final={}; mass={}
    for route,p in [('qk',qk),('pos',des.pos[None].expand_as(qk))]:
        far=p*des.lag; local=p-far; mass[route]=far.sum(2)
        write=project(p); near('pool vs subtract older write',project(local)-(write-project(far)))
        near('older mask before t=4',far[:,:OLD])
        if route=='qk': near('full stock head',write-full)
        final[route]=run(write); final[route+'_cut']=run(project(local))
        if anchor: break
        # V-only deletion at the original divisor. Do not alter the residual input stream.
        non_sound=des.in_absent[ids]/des.scale[ids]; v_ns=non_sound@W[H+'.v'].T
        w_ns=(local@v+far@v_ns)@ot
        alt_sound=(des.in_sound[ids]/des.scale[ids])@W[H+'.v'].T@ot
        near('direct no-sound value check',w_ns-(write-far@alt_sound))
        final[route+'_ns']=run(w_ns)
        if route=='qk':
            # Same older budget AND same recent weights. This uses exactly qk_cut on deletion.
            dist=des.pos*des.lag; den=dist.sum(1,True)
            assert (den[OLD:]>0).all()
            redist=(dist/t.where(den>0,den,1))*mass[route][...,None]
            near('redistributed older mass',redist.sum(-1)-mass[route])
            near('redistributed normalized',(local+redist).sum(-1)-1)
            assert not (redist*(~des.lag)).any()
            final['red']=run(project(local+redist)); final['red_cut']=final['qk_cut']
    if spot:
        # Independent native path for each intact route plus exact masked scores and cached weights.
        for route in (['qk'] if anchor else ['qk','pos']):
            native=copy.copy(m); native.W=dict(W)
            if route=='pos': native.W[H+'.q']=t.zeros_like(W[H+'.q'])
            cache={}; out=native.forward(ids,cache)
            near(route+' native mixed logP',mixed(m,ids,final[route],m.unembed.T)-out)
            near(route+' cached attention',cache[H]-(des.pos if route=='pos' else qk))
            # Independent direct aggregation after gathering cached near/far attention, then OV.
            far=cache[H].tril(diagonal=-OLD); retained=cache[H]-far
            near(route+' old-cut state via cached near',run(retained@norm@W[H+'.v'].T@ot)-final[route+'_cut'])
    return final,mass

class Book:
    """Two margins of the same slot-by-pair sums, in reporting units."""
    def __init__(self):
        self.pages=defaultdict(list); self.pairs=defaultdict(float)
    def add(self,k,z):
        self.pages[k].append(z.double().reshape(len(z)//2,-1).sum(1))
        if z.ndim==3: self.pairs[k]=self.pairs[k]+z.double().sum((0,1))
    def close(self):
        self.pages={k:t.cat(v) for k,v in self.pages.items()}
        for k,x in self.pairs.items():
            assert math.isclose(float(self.pages[k].sum()),float(x.sum()),rel_tol=1e-10,abs_tol=1e-7),k
        return self
    def save(self,names):
        for store,path in ((self.pages,'page_pairs.tsv'),(self.pairs,'vocab_pairs.tsv')):
            table=t.stack(list(store.values()),1); assert t.isfinite(table).all()
            with open(path,'w') as f:
                print('id',*store.keys(),sep='\t',file=f)
                for j,row in enumerate(table.tolist()): print(j if store is self.pages else names[j],*row,sep='\t',file=f)
            print(path,*table.shape,'sha256',sha(path))

# Route names: no suffix = intact vs lag-cut; .keep = no-sound vs lag-cut;
# .loss = intact vs no-sound. Every comparison has the same eligibility.
def measure(des,pages,anchor=False):
    m=des.m; mask,inner=slots(m,pages); book=Book(); high=0.0
    for start in range(0,len(pages),B):
        take=slice(start,start+B); ids=pages[take,:T]; spot=start==0
        good,x,unseen=des.cases(ids,spot); valid=mask[take].unsqueeze(-1)&good
        use={'all':valid,'twins':valid&des.eq}
        if not anchor: use.update({'strict':inner[take].unsqueeze(-1)&good})
        for panel,test in use.items():
            book.add(panel+'.n',test); book.add(panel+'.active',test&(x!=0)); book.add(panel+'.xx',test*x.square())
        state,mass=replay(des,ids,anchor,spot)
        if not anchor:
            book.add('slots',mask[take]); book.add('strict_slots',inner[take]); book.add('covered',valid.any(-1))
            for route,mat in mass.items(): book.add('mass.'+route,mat*mask[take])
            prob=(state['qk']@m.unembed.T+m.W['bias'][:T]).masked_fill(~unseen,-t.inf).softmax(-1)
            book.add('support',valid*(prob[...,des.a]+prob[...,des.b]))
        # Direct baseline vs cut log odds, plus independent readout with projected final rows zero.
        lr={k:z@des.dv+des.bias for k,z in state.items()}
        if spot:
            for k,z in state.items():
                for kind,U in [('native',m.unembed.T),('edited',des.no_final)]:
                    lp=mixed(m,ids,z,U); d0=lp[...,des.a]-lp[...,des.b]
                    answer=lr[k] if kind=='native' else lr[k]-z@des.V['final']
                    near('mixed log-odds '+kind+' vs predicted, eligible', (d0-answer)[good])
        if anchor:
            bal=x*((lr['qk']-lr['qk_cut']).sigmoid()-.5)
            for panel,q in use.items(): book.add(panel+'.bal',bal*q)
            continue
        for route in ('qk','pos','red'):
            comparisons=[('total',route,route+'_cut')]
            if route!='red': comparisons += [('keep',route+'_ns',route+'_cut'),('loss',route,route+'_ns')]
            remember={}
            for term,hi,lo in comparisons:
                dz=state[hi]-state[lo]
                part={key:dz@vec for key,vec in des.V.items()}
                high=max(high,float(part['tags'][...,des.eq].abs().max()))
                d=lr[hi]-lr[lo]; r=d-part['final']
                near('exact four-block log-odds identity',sum(part.values())-d)
                idx=t.cat([des.a,des.b]); edited=dz@des.no_final[:,idx]; ea,eb=edited.chunk(2,-1)
                near('subtract final vs direct edited readout',r-(ea-eb))
                if term=='total':
                    remember['total']=d
                    near('swap antisymmetry',x*(d.sigmoid()-.5)-(-x)*((-d).sigmoid()-.5))
                elif term=='keep': remember['keep']=d
                else: near('telescope input contrasts',remember['total']-remember['keep']-d)
                measures={'total':1000*d,**{k:1000*u for k,u in part.items()},'resid':1000*r,
                          'pp':100*(d.sigmoid()-.5),'residPP':100*(r.sigmoid()-.5)}
                if term=='total':
                    measures['nat']=100*(lr[hi].sigmoid()-lr[lo].sigmoid())
                    measures['natFixed']=100*(lr[hi].sigmoid()-(lr[hi]-r).sigmoid())
                    measures['natEdit']=100*((lr[hi]-state[hi]@des.V['final']).sigmoid()-(lr[lo]-state[lo]@des.V['final']).sigmoid())
                for panel,test in use.items():
                    if panel=='strict' and term!='total': continue
                    mult=x*test; key=panel+'.'+route+('' if term=='total' else '_'+term)+'.'
                    for label,z in measures.items(): book.add(key+label,mult*z)
        if (start+B)%512==0: print('fixed replay through',start+B,flush=True)
    if not anchor:
        assert high==0; print('max |tag d| exact twins ALL routes/cuts/positions',high)
    return book.close()

def anchor_gate(des):
    pages=t.tensor([des.m.encode(row.replace('␠',' ').replace('⏎','\n')) for row in (D120/'fresh.txt').read_text().splitlines()])
    assert pages.shape==(1536,T+1)
    book=measure(des,pages,True)
    with (D120/'page_pairs.tsv').open() as f:
        ref=list(csv.DictReader(f,delimiter='\t'))
    for k,r in [('all.n','valid'),('twins.n','exact'),('all.active','active'),('twins.active','exactactive'),('all.bal','bal.old'),('twins.bal','twins.old')]:
        near('D120 per page pair '+k,book.pages[k]-t.tensor([float(v['interior.'+r]) for v in ref]))
    for panel,want in [('all','+0.11783'),('twins','+0.10292')]:
        estimate=100*book.pages[panel+'.bal'].sum()/book.pages[panel+'.n'].sum()
        print('D120 archive',panel,'older cut interior balanced %+.5f pp'%estimate,'paired rows',len(ref))
        assert '%+.5f'%estimate==want
    print('D120 anchor PASS before fresh sampling',flush=True)

def generate(m):
    sys.path.insert(0,str(D73)); from core import sampler
    print('Fresh',N,'poems',N//2,'disjoint poem pairs, bare ~, 80 draws, temperature 0.85. Seeds',SEED,'through',SEED+N-1,flush=True)
    stock=[]; checks=0
    for j in range(0,N,64):
        ids,lp=sampler(m,SEED+j,64); stock.append(ids)
        near('sampler vs native forward all',m.forward(ids[:,:T])-lp)
        if j in (0,N//2,N-64):
            for item in (0,63):
                assert poem(m,SEED+j+item)==m.decode(ids[item].tolist()); checks+=1
        if (j+64)%512==0: print('sampled',j+64,flush=True)
    data=t.cat(stock); assert data.shape==(N,T+1) and (data[:,0]==0).all() and not (data==1).any()
    lines=[m.decode(ids).replace('\n','⏎').replace(' ','␠') for ids in data.tolist()]
    Path('fresh.txt').write_text('\n'.join(lines)+'\n')
    print('generate() checks',checks,'of 6 passed; incremental logP checked on',N*T,'predictions; fresh.txt sha256',sha('fresh.txt'))
    print('archived D120 text overlaps',len(set(lines)&set((D120/'fresh.txt').read_text().splitlines())))
    Path('poem.txt').write_text(poem(m,20261227)+'\n'); print('poem.txt seed 20261227 separate',sha('poem.txt'))
    return data

def main():
    assert Path.cwd()==HERE
    start=time.monotonic(); local={f:sha(f) for f in ('PREREG.md','analyze.py','stats189.py','../../tools/common.py',Path(WDIR).parents[1]/'daughter.py')}
    print('D189 | EIM-1 | older L0H1 write: readout and routing. D120 matched design.')
    checkfiles('start',local)
    m=load(threads=1); print('torch',t.__version__,m.c,m.embed.dtype,m.embed.device,'threads',t.get_num_threads(),'nice',os.nice(0))
    assert t.get_num_threads()==1 and m.embed.dtype==t.float64 and m.embed.device.type=='cpu' and m.c['width']==128
    design=Design(m); anchor_gate(design)
    data=generate(m); book=measure(design,data); book.save(design.names)
    print('GATES PASS; tolerance 1e-9, max abs discrepancies:')
    for k,v in sorted(errors.items()): print('  ',k,'%.10g'%v)
    from stats189 import report
    report(book.pages,book.pairs,design.names)
    checkfiles('end',local)
    print('D189 COMPLETE, unchanged digests, elapsed %.2f s'%(time.monotonic()-start))
if __name__=='__main__':
    sys.stdout=Tee(); main()
