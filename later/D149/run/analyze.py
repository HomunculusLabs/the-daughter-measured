"""D149. In this run directory: dispatcher/dpy analyze.py
No model-file writes. Full deterministic receipt in output.txt; one record per prefix in the JSONL files.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import os, hashlib, time, traceback, json, math, contextlib, re, resource
from collections import Counter, defaultdict
HERE=Path(__file__).resolve().parent
assert HERE == Path.cwd()
sys.path.insert(0,str(HERE.parent.parent/'tools'))
try:
    from common import load, torch as t, WDIR
    from daughter import rms_norm
except Exception as e:
    Path('output.txt').write_text('blocked: '+repr(e)+'\n'); raise
WEIGHT=Path(WDIR)/'model.safetensors'
SHA='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
R=3; HORIZON=16; T=.85; TARGET=2048; BATCH=128
MARKS='。？，！\n~'; M='嗎'; Y='呀'; SEED=1492701
ARMS='MM MY YM YY MF YF MZ YZ MH MD YH YD MMk MYk YMk YYk'.split()
START=time.monotonic(); Dt=t.float64

def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def note(msg): print('elapsed_s=%.2f peak_KiB=%d'%(time.monotonic()-START,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),msg,flush=True)
def emit(f,d): f.write(json.dumps(d,ensure_ascii=False,separators=(',',':'))+'\n')
def temper(lp):
    x=lp.clone(); x[...,1]=-t.inf
    return (x/T).softmax(-1)
def joint(v,p,ids):
    n=v.shape[-1]; a=t.cat([v,p],-1).softmax(-1)
    return a[:,:n].scatter_add(1,ids,a[:,n:]), a[:,n:]
def noise(*shape,rng): return t.empty(*shape,dtype=Dt).exponential_(generator=rng)
def batches(items,n):
    for i in range(0,len(items),n): yield items[i:i+n]
def binned(rows,n):
    by=defaultdict(list)
    for r in rows: by[len(r['page'])].append(r)
    for j in sorted(by): yield from batches(by[j],n)
def stem(page): return re.split('[。？，！\n~]',page)[-1].replace(' ','')
def eligible(page,g):
    w=stem(page)
    if page[-1] in MARKS+' ' or not 2<=len(w)<=9 or not set('嗎呀呢誰？').isdisjoint(page): return False
    return (('你' in w or '妳' in w) and '我' not in w) if g=='A' else set('你妳我汝君').isdisjoint(w)
def parse(txt):
    word=''
    for i,ch in enumerate(txt):
        if ch in MARKS:
            if word: return word,ch,i
        elif ch!=' ': word+=ch
    return '', '', None

def parse_check():
    assert parse('~\n ？你 好 嗎 ！\n問誰。')[:2]==('你好嗎','！')
    assert parse('我，誰？')[:2]==('我','，') and parse('我 呢 ')[0]==''
    assert parse('誰問我~')[0][-1]=='我' and parse('  ~誰\n')[0]=='誰'
    assert eligible('~君來。你來','A') and eligible('~你來。花開','N') and not eligible('~我愛你','A')
    assert not eligible('~我愛你','N') and not eligible('~誰呀。花開','N')
    print('GATE parser, eligibility, truncation, initial vs final 誰 PASS')

# Preallocate KV. A key's leading half is filled when its PREDECESSOR is processed.
class Reader:
    def __init__(self,model):
        self.m=model; self.W=model.W; self.id=model.id; self.V=len(model.vocab); self.D=model.c['width']; self.h=self.D//2
        self.heads=[f'layers.{l}.heads.{i}' for l in (0,1) for i in (0,1)]; self.names=self.heads+['pointer']
        self.mat={k:t.cat([self.W[k+'.'+c] for c in ('qk' if k=='pointer' else 'qkv')]).T.contiguous() for k in self.names}
        self.ends=t.tensor([c in MARKS for c in model.vocab]); self.space=self.id[' ']; self.s=self.D**-.5
    def buf(self,N,L):
        z={'i':t.empty((N,L),dtype=t.long)}
        for k in self.names:
            z[k]=t.empty((N,L+1,self.D),dtype=Dt); z[k][:,0,:self.h]=0.
            if k!='pointer': z[k+'v']=t.empty((N,L,self.D),dtype=Dt)
        return z
    def prefill(self,ids,L):
        N,J=ids.shape; z=self.buf(N,L); z['i'][:,:J]=ids; x=self.m.embed[ids]; W=self.W
        def key(k,kk):
            z[k][:,1:J+1,:self.h]=kk[:,:,:self.h]; z[k][:,:J,self.h:]=kk[:,:,self.h:]
        for l in (0,1):
            y=rms_norm(x); out=0
            for a in (0,1):
                k=self.heads[2*l+a]; key(k,y@W[k+'.k'].T); v=y@W[k+'.v'].T; z[k+'v'][:,:J]=v
                out=out+(self.m._scores(y,k,a).softmax(-1)@v)@W[k+'.o'].T
            x=x+out
            x=x+(rms_norm(x)@W[f'layers.{l}.first'].T).relu()@W[f'layers.{l}.second'].T
        key('pointer',rms_norm(x)@W['pointer.k'].T)
        return z
    def step(self,z,xid,j):
        W=self.W; x=self.m.embed[xid]; z['i'][:,j]=xid
        def dot(k,q,kk,pos):
            z[k][:,j,self.h:]=kk[:,self.h:]; z[k][:,j+1,:self.h]=kk[:,:self.h]
            return t.bmm(z[k][:,:j+1],q[:,:,None])[:,:,0]*self.s + W[f'position.{pos}'][j,:j+1]
        for l in (0,1):
            y=rms_norm(x); out=0
            for a in (0,1):
                key=self.heads[2*l+a]; q,k,v=(y@self.mat[key]).split(self.D,-1)
                z[key+'v'][:,j]=v; att=dot(key,q,k,a).softmax(-1)
                out=out+t.bmm(att[:,None,:],z[key+'v'][:,:j+1])[:,0,:]@W[key+'.o'].T
            x=x+out
            x=x+(rms_norm(x)@W[f'layers.{l}.first'].T).relu()@W[f'layers.{l}.second'].T
        x=rms_norm(x); q,k=(x@self.mat['pointer']).split(self.D,-1)
        return x@self.m.unembed.T+W['bias'][j],dot('pointer',q,k,2),q
    def policies(self,arms):
        return tuple(t.tensor([fn(a) for a in arms]) for fn in (
            lambda a:self.id[M if a[0]=='M' else Y],lambda a:a[1]=='F',lambda a:a[1]=='Z',lambda a:a.endswith('k'),
            lambda a:a[1] in ('M','H'),lambda a:a[1] in ('M','D')))
    def edited(self,z,j,slot,v,p,q,pol):
        read,off,no_slot,cut,on_hit,on_miss=pol; h=self.h
        ids=z['i'][:,:j+1].clone(); match=ids[:,j]==ids[:,slot-1]
        assert (ids[:,slot]==read).all()
        ret_m=t.where(match,on_hit,on_miss)
        ids[:,slot]=t.where(off|no_slot,read,t.where(ret_m,self.id[M],self.id[Y]))
        score=p.clone(); score[cut,slot]-=(q[cut,:h]*z['pointer'][cut,slot,:h]).sum(-1)*self.s
        score[off]=-t.inf; score[no_slot,slot]=-t.inf
        raw,cp=joint(v,score,ids)
        return raw,cp,match,ids[:,slot]
    def check(self):
        # Different page lengths and post-sign steps. An independent stock pass per mask,
        # with an explicit score overwrite for the single-slot key intervention.
        m=self.m; err=0.; n=0; eq=0; controls=0
        for start in ('~你來','~花開。\n你還記得','~我愛你。'*5+'花兒又來了。你唱歌','~春天來了。'*5+'你在夢裏'):
            slot=len(start); arms=ARMS; N=len(arms); pol=self.policies(arms)
            init=t.tensor([m.encode(start)+[int(x)] for x in pol[0]])
            assert not (init==1).any(); z=self.prefill(init,slot+7)
            for j,token in enumerate(['。',start[-1],'我','愛','你'],slot+1):
                v,p,q=self.step(z,t.full((N,),self.id[token]),j); ids=z['i'][:,:j+1]
                cache={}; stock=m.forward(ids,cache=cache)[:,-1].exp(); base,cp=joint(v,p,ids)
                err=max(err,(base-stock).abs().max().item(),(cp-cache['copy'][:,-1]).abs().max().item(),(temper(base.log())-temper(stock.log())).abs().max().item())
                raw,copy,match,returned=self.edited(z,j,slot,v,p,q,pol)
                assert t.equal(match,t.full((N,),start[-1]==token))
                ref=stock.clone(); refcp=cache['copy'][:,-1].clone()
                # Recompute masked controls with stock forward, independent of the cache in step().
                original=m._scores
                def patch(x,name,index):
                    a=original(x,name,index)
                    if name=='pointer':
                        a[4:6,-1,:]=-t.inf; a[6:8,-1,slot]=-t.inf
                        qr=x[12:,-1]@self.W['pointer.q'].T; kr=x[12:,slot]@self.W['pointer.k'].T
                        a[12:,-1,slot]=(qr[:,self.h:]*kr[:,self.h:]).sum(1)*self.s+self.W['position.2'][j,slot]
                    return a
                try:
                    m._scores=patch; c2={}; ref=m.forward(ids,cache=c2)[:,-1].exp(); refcp=c2['copy'][:,-1]
                finally: del m._scores
                for u,a in enumerate(arms):
                    hit=(token==start[-1]); give_m=a[1]=='M' or (hit and a[1]=='H') or (not hit and a[1]=='D')
                    old=ids[u,slot].item(); new=old if a[1] in 'FZ' else self.id[M if give_m else Y]
                    assert returned[u]==new
                    if old!=new:
                        ref[u,old]-=refcp[u,slot]; ref[u,new]+=refcp[u,slot]
                    else: eq+=1
                err=max(err,(ref-raw).abs().max().item(),(refcp-copy).abs().max().item(),(temper(ref.log())-temper(raw.log())).abs().max().item())
                n+=N; controls+=int((refcp[4:6]==0).all())+int((refcp[6:8,slot]==0).all())
        print('GATE reader vs stock incl copy, label switches, masks and independent key edit, raw + T=0.85 rows',n,'same-label rows',eq,'mask checks',controls,'max_abs',err)
        assert controls==40 and err<1e-9
        # Starting with empty cache too (sampling engine), incl actual stock generate replay.
        count=0
        for seed in (1492704,1492705,1492706):
            rng=t.Generator().manual_seed(seed); tok=t.tensor([self.id['~']]); seq=[tok.item()]; z=self.buf(1,36)
            for j in range(36):
                v,p,q=self.step(z,tok,j); raw,_=joint(v,p,z['i'][:,:j+1]); tok=t.multinomial(temper(raw.log())[0],1,generator=rng); seq.append(tok.item())
            assert m.decode(seq)==m.generate('~',36,temperature=T,seed=seed); count+=1
        print('GATE empty-cache generate replay',count,'PASS')

def score_marks(m,pp):
    # Punctuation support on the complete page with the particle; pad only to right.
    result=[]
    for rows in batches(pp,48):
        ids=[m.encode(z+c) for z in rows for c in (M,Y)]
        n=max(map(len,ids)); ii=t.tensor([len(x)-1 for x in ids]); xx=t.tensor([x+[0]*(n-len(x)) for x in ids])
        lp=m.forward(xx)[t.arange(len(ids)),ii]
        result.extend(temper(lp)[:,[m.id['。'],m.id['？']]].reshape(-1,4).tolist())
    return result

def sample(e):
    m=e.m; rng=t.Generator().manual_seed(SEED); seen=set(); obs=[]; cols=[m.id[M],m.id[Y]]
    for g in 'AN':
        gs=[]; counter=Counter()
        for base in range(0,32768,BATCH):
            z=e.buf(BATCH,36); tok=t.full((BATCH,),m.id['~']); ps=[]
            for j in range(36):
                v,p,q=e.step(z,tok,j); raw,_=joint(v,p,z['i'][:,:j+1]); prob=temper(raw.log())
                ps.append(prob[:,cols]); tok=(prob/noise(BATCH,e.V,rng=rng)).argmax(-1)
            pages=[m.decode(x) for x in z['i'].tolist()]; a=t.stack(ps,1); lo=a.min(2).values; hi=a.max(2).values
            poss=((lo>=.002)&(hi<=lo*20)).nonzero().tolist(); valid=[]
            for b,j in poss:
                if j<7: continue
                page=pages[b][:j+1]
                if eligible(page,g): valid.append((b,j,page))
            marks=score_marks(m,[page for b,j,page in valid]); done=set()
            counter['streams_generated']+=BATCH; counter['eligible_particle_positions']+=len(valid)
            for (b,j,page),pm in zip(valid,marks):
                if b in done: continue
                if min(pm[::2])<.01:
                    counter['bad_period']+=1; continue
                if page in seen:
                    counter['duplicate']+=1; continue
                done.add(b); seen.add(page)
                gs.append(dict(group=g,stream=base+b,page=page,probs=a[b,j].tolist()+pm))
                if len(gs)==TARGET: break
            if (base+BATCH)%2048==0: note(f'sampling {g} generated {base+BATCH} kept {len(gs)}')
            if len(gs)==TARGET: break
        print('SAMPLING',g,len(gs),dict(counter)); obs.extend(gs)
    with open('prefixes.jsonl','w',encoding='utf8') as f:
        for row in obs: emit(f,row)
    return obs

def strict(row):
    x,y=row['probs'][:2]; return min(x,y)>=.005 and max(x,y)<=10*min(x,y)
def signok(row): return min(row['probs'][3::2])>=.01

def sample_gate(e,rows):
    m=e.m; err=0.; N=len(rows)
    assert len({r['page'] for r in rows})==len({(r['group'],r['stream']) for r in rows})==N
    for bunch in binned(rows,64):
        pp=[r['page'] for r in bunch]; xx=t.tensor([m.encode(s) for s in pp]); assert not (xx==1).any()
        pm=temper(m.forward(xx)[:,-1])[:,[m.id[M],m.id[Y]]].tolist()
        for row,xy,marks in zip(bunch,pm,score_marks(m,pp)):
            err=max(err,max(abs(l-r) for l,r in zip(xy+marks,row['probs'])))
            assert min(xy)>=.002 and max(xy)<=20*min(xy) and min(marks[::2])>=.01
            assert 8<=len(row['page'])<=36 and eligible(row['page'],row['group'])
    print('GATE unique pages and streams, stock support recheck',N,'max_abs',err,'PASS'); assert err<1e-9
    print('SUPPORT ordered P(M) P(Y) P(。|M) P(？|M) P(。|Y) P(？|Y) masked at T=0.85; design floors 0.002 and 0.01, ratio ceiling 20')
    for g in ('A','N','all'):
        rr=[r for r in rows if g=='all' or r['group']==g]; assert len(rr)>0
        ps=t.tensor([r['probs'] for r in rr],dtype=Dt); low=ps[:,:2].min(1).values; ratio=ps[:,:2].max(1).values/low
        def fmt(x): return ' '.join('%.6f'%z for z in x)
        print('SUPPORT',g,'n',len(rr),'tighter',sum(map(strict,rr)),'question_sign_ok',sum(map(signok,rr)), 'cue_counts',Counter(r['page'][-1] for r in rr).most_common(10))
        print('SUPPORT',g,'means',fmt(ps.mean(0)),'minima',fmt(ps.min(0).values),'ratio_max %.5f med_min_particle %.6f med_ratio %.3f'%(ratio.max(),low.median(),ratio.median()))
        print('SUPPORT',g,'mean_page %.2f mean_stem %.2f'%(sum(len(r['page']) for r in rr)/len(rr),sum(len(stem(r['page'])) for r in rr)/len(rr)), 'distinct stems',len(set(stem(r['page']) for r in rr)),'most common',Counter(stem(r['page']) for r in rr).most_common(5))
    print('prefixes.jsonl sha256',sha('prefixes.jsonl')); note('support complete')

# Diagnostic exchanges. Compare the same slot under matched vs unrelated final queries.
def specificity(e,rows):
    m=e.m; values=defaultdict(list); worst=0.
    for rr in binned(rows,48):
        for sham in (False,True):
            seeds=[]; loc=[]; pairs=[]
            for r in rr:
                page=r['page']; j=len(page); xs=list(dict.fromkeys(ch for ch in reversed(page) if ch not in MARKS+' '))
                if len(xs)<(4 if sham else 2): continue
                # k at d+1 has first half sourced from d, no relabel or distance changes.
                d=page.rindex(xs[1]); assert d<j-1
                for c in (M,Y):
                    seeds.append(m.encode(page+c+'。')); loc.append(d+1); pairs.append(m.encode(''.join(xs[2:4] if sham else xs[:2])))
            if not seeds: continue
            N=len(seeds); z=e.prefill(t.tensor(seeds),j+3); terms=[]
            for w in t.tensor(pairs).T:
                v,p,q=e.step(z,w,j+2); _,a=joint(v,p,z['i']); orig=p[:,j].clone(); k=z['pointer']
                p[:,j]+=(q[:,:e.h]*(k[t.arange(N),loc,:e.h]-k[:,j,:e.h])).sum(1)*e.s
                _,b=joint(v,p,z['i']); terms.append(t.stack([orig,p[:,j],a[:,j],b[:,j]],1))
                direct=(q*t.cat([k[t.arange(N),loc,:e.h],k[:,j,e.h:]],1)).sum(1)*e.s+e.W['position.2'][j+2,j]
                worst=max(worst,(p[:,j]-direct).abs().max().item())
            values[sham].append(t.stack(terms,1).reshape(-1,2,2,4).mean(1))
    assert worst<1e-9; print('GATE donor key reconstruction max_abs',worst)
    for sham in (False,True):
        if sham not in values: continue
        v=t.cat(values[sham]); print('FORCED', 'sham' if sham else 'cue',len(v),'pages pooled as available; mean over reads')
        for i,title in [(0,'logit'),(2,'joint_mass')]:
            x=v[:,:,i]-v[:,:,i+1]; dd=x[:,0]-x[:,1]; a=dd.mean().item(); h=1.96*dd.std().item()/len(dd)**.5
            print(title,'query1 orig %.6f donor %.6f change %+.6f; query2 orig %.6f donor %.6f change %+.6f; original_minus_donor DiD %+.6f [%+.6f, %+.6f]'%(v[:,0,i].mean(),v[:,0,i+1].mean(),x[:,0].mean(),v[:,1,i].mean(),v[:,1,i+1].mean(),x[:,1].mean(),a,a-h,a+h))

# Batched free runs. Compress the batch as races finish, retaining the assigned race indices.
def rollout(e,rows,sign,arms,rng):
    m=e.m; n=len(rows); a=len(arms); j=len(rows[0]['page']); size=n*R*a
    seeds=t.tensor([m.encode(r['page']+c) for r in rows for c in (M,Y)])
    selected=t.arange(size); policy=e.policies(arms); ix=2*(selected//(R*a))+(policy[0][selected%a]==m.id[Y]).long()
    init=e.prefill(seeds,j+1+HORIZON); z={k:zz.index_select(0,ix) for k,zz in init.items()}
    rnd=noise(n*R,HORIZON,e.V,rng=rng); x=t.full((size,),m.id[sign]); seen=t.zeros(size,dtype=t.bool)
    y=t.full((size,HORIZON),-1,dtype=t.long); diag=t.zeros((size,4),dtype=Dt)
    live=t.ones(size,dtype=t.bool)
    for s in range(HORIZON):
        pos=j+1+s; v,p,q=e.step(z,x,pos); pol=tuple(arr[selected%a] for arr in policy)
        raw,cp,hit,ret=e.edited(z,pos,j,v,p,q,pol)
        prob=temper(raw.log()); tok=(prob/rnd[selected//a,s,:]).argmax(1)
        diag[selected]+=t.stack([live,live&hit,cp[:,j]*live,cp[:,j]*(live&hit)],1)
        y[selected[live],s]=tok[live]
        is_end=e.ends[tok]; live&=~(is_end&seen); seen|=(~is_end)&(tok!=e.space)
        if not live.any(): break
        x=tok
        if s+1<HORIZON and int(live.sum())<.65*len(live):
            keep=live.nonzero().flatten(); selected=selected[keep]; x=x[keep]; seen=seen[keep]; live=live[keep]
            z={k:zz.index_select(0,keep) for k,zz in z.items()}
    assert not (y==1).any()
    texts=[m.decode([x for x in tt if x>=0]) for tt in y.tolist()]
    diag=diag.reshape(n,R,a,4).sum(1)[:,[0,3],:].tolist()
    for i,r in enumerate(rows):
        yy=[texts[(i*R+k)*a:(i*R+k+1)*a] for k in range(R)]
        for rep in yy:
            for txt in rep:
                end=parse(txt)[2]
                assert (end is not None and end==len(txt)-1) or (end is None and len(txt)==HORIZON)
        yield dict(**r,tails=yy,diag=diag[i])

def simulate(e,rows,sign):
    fpath='tails-period.jsonl' if sign=='。' else 'tails-question.jsonl'; arms=ARMS if sign=='。' else ARMS[:6]
    seed=SEED+(1 if sign=='。' else 2); rng=t.Generator().manual_seed(seed)
    print('ROLLOUT sign',sign,'seed',seed,'arms',*arms,'prefixes',len(rows),'reps',R,'max draws',HORIZON,flush=True)
    n=0; check=512
    with open(fpath,'w',encoding='utf8') as f:
        for batch in binned(rows,6):
            for r in rollout(e,batch,sign,arms,rng): emit(f,r); n+=1
            if n>=check: note(f'rollout {sign} {n}/{len(rows)}'); check+=512
    assert n==len(rows); print(fpath,'sha256',sha(fpath)); note(f'rollout {sign} finished')
    return fpath

# Clean-room check of a subset of saved full continuations from a full forward each step.
# Use stock copy cache plus probability subtraction, not the incremental code or its policies.
def replay(m,rows,sign):
    a=16 if sign=='。' else 6; rng=t.Generator().manual_seed(SEED+(1 if sign=='。' else 2)); n=0; nr=0
    for ib,batch in enumerate(binned(rows,6)):
        race=noise(len(batch)*R,HORIZON,len(m.vocab),rng=rng)
        if ib%max(1,(len(rows)//6)//13): continue
        r=batch[-1]; race=race[-1]; slot=len(r['page']); expected=r['tails'][-1]
        seq=t.tensor([m.encode(r['page']+(M if k[0]=='M' else Y)+sign) for k in ARMS[:a]])
        for s in range(max(map(len,expected))):
            original=m._scores
            def restricted(x,name,index):
                scores=original(x,name,index)
                if name=='pointer':
                    scores[4:6,-1,:]=-t.inf; scores[6:8,-1,slot]=-t.inf
                    q=(x[:,-1]@m.W['pointer.q'].T)[:,64:]; k=(x[:,slot]@m.W['pointer.k'].T)[:,64:]
                    scores[12:,-1,slot]=(q*k).sum(-1)[12:]/128**.5 + m.W['position.2'][x.shape[1]-1,slot]
                return scores
            try:
                m._scores=restricted; cache={}; probs=m.forward(seq,cache)[:,-1].exp()
            finally: del m._scores
            for u,k in enumerate(ARMS[:a]):
                if k[1] in 'ZF': continue
                match=seq[u,-1].item()==m.id[r['page'][-1]]
                ret={'M':M,'Y':Y,'H':M if match else Y,'D':Y if match else M}[k[1]]
                src=seq[u,slot].item(); dst=m.id[ret]; mass=cache['copy'][u,-1,slot]
                if src!=dst: probs[u,src]-=mass; probs[u,dst]+=mass
            probs[:,1]=0; draw=(probs.pow(1/T)/race[s]).argmax(1)
            for h,txt in enumerate(expected):
                if len(txt)>s:
                    assert m.vocab[draw[h]]==txt[s],(r['stream'],h,txt,s); n+=1
            seq=t.cat((seq,draw[:,None]),1)
        nr+=a
    print('GATE stock full-page paired replay',sign,'arms checked',nr,'draws matched',n,'PASS'); assert nr>=a

FEATS=['M','O','呢','誰','complete','mark？','Y','M_unrepeated','M_follow_c','M_not_c']
def endpoints(page,seq):
    word,mark,j=parse(seq); last=word[-1:]; isM=last==M
    c=(j is not None and len(seq[:j].rstrip(' '))>=2 and seq[:j].rstrip(' ')[-2]==page[-1])
    return [isM,last in ('呢','誰'),last=='呢',last=='誰',bool(word),mark=='？',last==Y,
            isM and word[:-1]!=stem(page),isM and c,isM and not c]

def contrasts(y):
    # y[prefix,arm,endpoint] in percentage points.
    a,b,c,d,e,f=y[:,:6].unbind(dim=1)
    r={'T':a-d,'C':(a-b+c-d)/2,'I':(a+b-c-d)/2,'F':e-f,
       'C_readM':a-b,'C_readY':c-d,'I_returnM':a-c,'I_returnY':b-d,'interaction':a-b-c+d}
    assert (r['T']-r['C']-r['I']).abs().max()<1e-10
    if y.shape[1]==16:
        z1,z2,h1,d1,h2,d2,ak,bk,ck,dk=y[:,6:].unbind(dim=1)
        r.update(Z=z1-z2,G=((a-d1)+(h1-b)+(c-d2)+(h2-d))/4,
                miss=((a-h1)+(d1-b)+(c-h2)+(d2-d))/4,
                Ccut=(ak-bk+ck-dk)/2,Icut=(ak+bk-ck-dk)/2)
        r['match_margin']=r['G']-.5*r['C']; r['cut_margin']=.5*r['C']-r['Ccut']
        assert (r['G']+r['miss']-r['C']).abs().max()<1e-10
    return r

def measure(x,strata,z=1.96):
    sets=[x[g] for g in strata]; assert all(len(a)>1 for a in sets)
    mu=sum(a.mean().item() for a in sets)/len(sets)
    se=sum(a.var().item()/len(a) for a in sets)**.5/len(sets)
    return mu,mu-z*se,mu+z*se,se

def summary(vals): return '%+.3f [%+.3f, %+.3f]'%tuple(vals[:3])
def classify(vals,nz):
    mu,lo,hi,se=vals
    if lo>1: return 'positive'
    if hi< -1: return 'negative'
    if lo> -1 and hi<1 and nz>=20: return 'small'
    return 'undecided'

def describe(tag,y,strata,short=False):
    ns=[len(g) for g in strata]; ids=t.cat(strata); print('\nPANEL',tag,'n_by_stratum',ns,'prefixes',len(ids),'draws_per_arm',len(ids)*R)
    z=contrasts(y); a=y.shape[1]; means=t.stack([y[g].mean(0) for g in strata]).mean(0)
    counts=(y[ids].sum(0)*R/100).round().long(); print('rates: percent (count), order',*ARMS[:a])
    for f,feat in enumerate(FEATS):
        if short and f>=2: continue
        print(tag,feat,' '.join('%.3f%%(%d)'%(p,n) for p,n in zip(means[:,f],counts[:,f])))
        for k,x in z.items():
            if f>=2 and k not in ('T','C','I','F','Z'): continue
            if short and k not in ('T','C','I','F','Z','G','Ccut','interaction'):continue
            v=measure(x[:,f],strata)
            print(tag,feat,k,'pp point95',summary(v),'SE=%.3f MDE80=%.3f'%(v[-1],v[-1]*2.8))
    if not short and a==16:
        for fn in (0,1):
            c=z['C'][:,fn]; k=z['Ccut'][:,fn]; g=z['G'][:,fn]; av=lambda r:measure(r,strata)[0]
            if av(c)>1:
                print(tag,FEATS[fn],'fractions of C: match %.4f (%.2f%%) after_key_cut %.4f (%.2f%%)'%(av(g)/av(c),100*av(g)/av(c),av(k)/av(c),100*av(k)/av(c)))

def decisions(y,strata):
    z=contrasts(y); flag={}; print('\nDECISION simultaneous family: 8 contrasts, z=2.74; material ±1 pp. G and cut margins vs zero')
    cols=[]
    for k,f in [('C',0),('I',0),('I',1),('C',1),('F',0),('F',1),('match_margin',0),('cut_margin',0)]:
        x=z[k][:,f]; vals=measure(x,strata,2.74); name=k+'_'+FEATS[f]; nz=int((x.abs()>1e-8).sum())
        flag[name]=classify(vals,nz) if 'margin' not in k else ('pass' if vals[1]>0 else 'miss')
        print(name,'pp family95',summary(vals),'SE=%.3f MDE80=%.3f'%(vals[3],vals[3]*3.58),'nonzero_pages',nz,flag[name]); cols.append(x)
    # Same sign per prefix across all endpoints; no null used to choose thresholds.
    mat=t.stack(cols,1); ctrl=t.zeros(8,2048,dtype=Dt); gen=t.Generator().manual_seed(1492799)
    for idx in strata:
        signs=t.randint(0,2,(len(idx),2048),generator=gen,dtype=t.int8)*2-1
        ctrl+=mat[idx].T@signs.double()/len(idx)/len(strata)
    for i,k in enumerate(flag):
        print('null sign flip central95 pp',k,'%.3f %.3f'%tuple(ctrl[i].quantile(t.tensor([.025,.975],dtype=Dt))))
    def cue(k):
        txt=[flag[k+'_'+s] for s in ('M','O')]
        if 'positive' in txt or 'negative' in txt: return 'YES'
        return 'SMALL' if txt==['small','small'] else 'UNDECIDED'
    ind=flag['C_M']=='positive' and all(flag[k+'_M']=='pass' for k in ['match_margin','cut_margin'])
    limited=any(len(i)<1024 for i in strata)
    status='LIMITED' if limited else 'REGISTERED'
    return f'{status} copy={flag["C_M"]} input={cue("I")} off={cue("F")} induction_dominated={ind}; I_M={flag["I_M"]} I_O={flag["I_O"]} F_M={flag["F_M"]} F_O={flag["F_O"]}'

def report(m,fpath,sign,original):
    with open(fpath,encoding='utf8') as f: rows=list(map(json.loads,f))
    assert len(rows)==len(original) and {(r['page'],r['group'],r['stream']) for r in rows}=={(r['page'],r['group'],r['stream']) for r in original}
    replay(m,rows,sign)
    y=t.tensor([[[endpoints(r['page'],s) for s in rep] for rep in r['tails']] for r in rows],dtype=Dt)
    assert (y[...,1]==y[...,2]+y[...,3]).all() and (y[...,0]==y[...,8]+y[...,9]).all()
    y=100*y.mean(1)
    strata=[t.tensor([i for i,r in enumerate(rows) if r['group']==g],dtype=t.long) for g in 'AN']
    print('GATE joint endpoints, n=',len(rows),'one vote per prefix after averaging races. Pointwise estimates plus simultaneous family for 。 only.')
    for g,ix in zip('AN',strata):
        if len(ix)>=2: describe(g+sign,y,[ix],short=(sign!='。'))
    pooled=[ix for ix in strata if len(ix)>=2]
    describe('pool'+sign,y,pooled,short=(sign!='。'))
    if sign!='。': return None
    tight=[t.tensor([int(i) for i in ix if strict(rows[int(i)])],dtype=t.long) for ix in strata]
    if min(map(len,tight))>=2: describe('tighter',y,tight,short=True)
    z=contrasts(y)
    for i in range(2):
        for key in ('T','I','C','F','Z','G','miss','Ccut'):
            vals=[measure(z[key][:,i],[group]) for group in strata]; diff=vals[0][0]-vals[1][0]; err=1.96*math.hypot(vals[0][-1],vals[1][-1])
            print('difference A minus N',FEATS[i],key,'pp point95',summary([diff,diff-err,diff+err]))
    diag=t.tensor([r['diag'] for r in rows],dtype=Dt)
    for tag,ix in [('A',strata[0]),('N',strata[1]),('pool',t.cat(strata))]:
        for u,name in enumerate(('MM','YY','both')):
            d=diag[ix,u:u+1] if u<2 else diag[ix]; n,a,w,b=d.sum((0,1))
            print('opportunities',tag,name,'steps %d matched %d (%.3f%%) raw slot joint mass sum %.5f matched %.5f (%.3f%%); per step matched %.6f unmatched %.6f'%(n,a,100*a/n,w,b,100*b/w,b/a,(w-b)/(n-a)))
    # Deterministic illustration: same preceding text and terminator except particle, first stream/race per group.
    for group in 'AN':
        examples=[]
        for r in rows:
            if r['group']!=group: continue
            for i,rep in enumerate(r['tails']):
                x,mark,_=parse(rep[0]); b,s,_=parse(rep[1])
                if x.endswith(M) and b.endswith(Y) and x[:-1]==b[:-1] and mark==s and x[:-1].endswith(r['page'][-1]):
                    examples.append((r['stream'],i,r['page'],*rep[:4]))
        if examples: print('illustration (coupled, not causal frequency) stream race page MM MY YM YY',group,repr(min(examples)))
    return decisions(y,strata)

def main():
    print('D149 | Daughter EIM-1 | 2026-12-27 | runner-astra | D98-v follow-up | M=嗎 Y=呀 O=呢/誰')
    print('prefix seed',SEED,'fresh bare ~; length 8..36; A=你/妳 without 我, N=no 你妳我汝君 in 2..9 stem; no prior 嗎呀呢誰？; fixed 。')
    print('PREREG.md sha256',sha('PREREG.md'),'analyze.py sha256',sha('analyze.py'))
    import power  # planning values in the same log
    h=sha(WEIGHT); print('weights SHA256 START',h); assert h==SHA
    try: m=load(threads=1)
    except Exception as ex: print('blocked:',repr(ex)); raise
    t.set_grad_enabled(False)
    print('torch',t.__version__,'threads',t.get_num_threads(),'device',m.embed.device,'nice',os.nice(0),'dtype',m.embed.dtype)
    assert t.get_num_threads()==1 and m.embed.device.type=='cpu' and os.nice(0)>=15 and m.embed.dtype==Dt
    assert m.c['width']==128 and len(m.vocab)==384 and all(k in m.id for k in '嗎呀呢誰你妳汝君我'+MARKS)
    parse_check(); e=Reader(m); e.check(); note('reader gates')
    if '--use-prefixes' not in sys.argv: sample(e)
    else:
        print('RESUME: existing prefixes, rechecking. 2026-12-27 reporting-only repair. First log:',sha('first-attempt.txt'))
        first=Path('first-attempt.txt').read_text()
        assert sha('prefixes.jsonl') in first and sha('tails-period.jsonl') in first
        for s in first.splitlines():
            if s.startswith(('PREREG.md sha256','SAMPLING ','ROLLOUT sign','weights on abort')): print('initial run:',s)
    with open('prefixes.jsonl',encoding='utf8') as f: rows=list(map(json.loads,f))
    sample_gate(e,rows); specificity(e,rows); note('specificity')
    for sign in '。？':
        cohort=rows if sign=='。' else [r for r in rows if signok(r)]
        if sign=='？' and len(cohort)<256:
            print('secondary fixed ？ omitted: support',len(cohort),'< 256'); continue
        f='tails-period.jsonl' if sign=='。' else 'tails-question.jsonl'
        if '--use-tails' in sys.argv and Path(f).exists(): print('RESUME: saved tails',f,sha(f))
        else: f=simulate(e,cohort,sign)
        result=report(m,f,sign,cohort)
        if sign=='。': verdict=result
    poem=m.generate('~',80,temperature=T,seed=20261227); Path('poem.txt').write_text(poem,encoding='utf8'); print('ritual poem seed=20261227',repr(poem))
    h=sha(WEIGHT); print('weights SHA256 END',h); assert h==SHA
    print('GATES PASS; stock/scatter/off/cut, pairing, parser, overlap, replay, decompositions, weight identity.')
    print('VERDICT',verdict); note('done')

if __name__=='__main__':
    if '--use-prefixes' in sys.argv and not Path('first-attempt.txt').exists():
        assert sha('output.txt')=='0dcac8652b63b1f51d9d2e0ad1c718c584a3a8be8608adaad2985daf8666c0a1'
        Path('output.txt').rename('first-attempt.txt')
    with open('output.txt','w',encoding='utf8',buffering=1) as f, contextlib.redirect_stdout(f):
        try: main()
        except BaseException:
            traceback.print_exc(file=f); print('weights on abort',sha(WEIGHT)); raise
