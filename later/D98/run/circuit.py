"""D98. Exact double-precision readout, incremental tail and bidirectional patches."""
from collections import defaultdict,Counter
import math, json
import torch
from daughter import rms_norm
from natural import FEATURES,continuation,ci,LET

HEADS=('L0H0','L0H1','L1H0','L1H1'); MLPS=('M0','M1')
WRITES=('Emb','L0H0','L0H1','M0','L1H0','L1H1','M1')
INDIV=(*HEADS,*MLPS,'ptr','id')
ROUTES={s:(s,) for s in ('Emb',*INDIV)}
ROUTES.update(heads=HEADS,mlps=MLPS,blocks=HEADS+MLPS)
TEMP=0.85; K=16

def tv(p,q): return .5*(p-q).abs().sum(-1)
def stats(x): return float(x.mean()),float(x.std()/math.sqrt(len(x)))
def show(x):
    a,b=stats(x); return f'{a:.5f} [{a-1.96*b:.5f}, {a+1.96*b:.5f}]'
def local(x):
    a,b=stats(x); return ci(a,b)

def temper(lp):
    logits=lp.clone(); logits[:,1]=-torch.inf
    return (logits/TEMP).softmax(-1)

class Tail:
    def __init__(self,m):
        self.m=m;self.w=m.W;self.i=m.id;self.n=m.c['width']; self.h=self.n//2; self.v=len(m.vocab)
        self.hnames={f'L{l}H{i}':f'layers.{l}.heads.{i}' for l in range(2) for i in range(2)}
        self.qkv={k:torch.cat([m.W[n+'.'+s] for s in 'qkv']).T.contiguous() for k,n in self.hnames.items()}
        self.pqk=torch.cat([m.W['pointer.q'],m.W['pointer.k']]).T.contiguous()
        self.direction=m.unembed[self.i['？']]-m.unembed[self.i['。']]
    def buffer(self,key,val):
        shifted=torch.nn.functional.pad(key[:,:-1,:self.h],(0,0,1,0))
        return torch.cat([shifted,key[:,:,self.h:]],-1),key[:,-1,:self.h],val
    def prefill(self,page):
        # page [B,T], T>=1, same absolute length within batch; no padding/no sliding.
        assert page.shape[1]>0
        b={'id':page}; x=self.m.embed[page]; W=self.w
        for l in range(2):
            y=rms_norm(x); z=0
            for i in range(2):
                tag=f'L{l}H{i}'; a=self.hnames[tag]
                k=y@W[a+'.k'].T; v=y@W[a+'.v'].T
                b[tag]=self.buffer(k,v)
                z=z+self.m._scores(y,a,i).softmax(-1)@v@W[a+'.o'].T
            x=x+z
            x=x+(rms_norm(x)@W[f'layers.{l}.first'].T).relu()@W[f'layers.{l}.second'].T
        b['ptr']=self.buffer(rms_norm(x)@W['pointer.k'].T,None)
        return b
    def row(self,name,z,key,val,b,buf,pos,t):
        k,prev,V=b[name]
        K=torch.cat((k,torch.cat((prev,key[:,self.h:]),1)[:,None,:]),1)
        if val is not None: V=torch.cat([V,val[:,None,:]],1)
        buf[name]=(K,key[:,:self.h],V)
        return torch.bmm(K,z[:,:,None]).squeeze(2)/math.sqrt(self.n)+self.w[f'position.{pos}'][t,:t+1]
    def step(self,b,token,off=False,donor=None,patch=()):
        W=self.w; B,t=b['id'].shape; assert t<128
        if isinstance(token,int): token=torch.full((B,),token,dtype=torch.long)
        o={}; nxt={'id':torch.cat((b['id'],token[:,None]),1)}
        def write(k,v):
            if k in patch: v=donor[k]
            o[k]=v; return v
        x=write('Emb',self.m.embed[token]); n=self.n
        for l in range(2):
            y=rms_norm(x); z=0
            for j in range(2):
                tag=f'L{l}H{j}'; a=self.hnames[tag]; q,k,v=(y@self.qkv[tag]).split(n,-1)
                at=self.row(tag,q,k,v,b,nxt,j,t).softmax(-1); o['att'+tag]=at
                out=torch.bmm(at[:,None,:],nxt[tag][2])[:,0,:]@W[a+'.o'].T
                z=z+write(tag,out)
            x=x+z
            act=(rms_norm(x)@W[f'layers.{l}.first'].T).relu();o[f'act{l}']=act
            x=x+write(f'M{l}',act@W[f'layers.{l}.second'].T)
        o['rms']=(x.square().mean(-1)+1e-6).sqrt(); x=rms_norm(x)
        q,k=(x@self.pqk).split(n,-1)
        ptr=write('ptr',self.row('ptr',q,k,None,b,nxt,2,t))
        ids=write('id',nxt['id']) # only where copy mass is scattered, NOT the key states
        lgt=x@self.m.unembed.T+W['bias'][t]; o['vlog']=lgt
        if off: ptr=torch.full_like(ptr,-torch.inf)
        a=torch.cat((lgt,ptr),-1).softmax(-1); o['mass']=a[:,self.v:].sum(-1)
        o['lp']=a[:,:self.v].scatter_add(1,ids,a[:,self.v:]).log()
        o['p']=temper(o['lp'])
        return nxt,o
    def sign(self,b,sign,extra=False,donor=None,patch=()):
        trace=[]
        for j,k in enumerate(sign+('\n' if extra else '')):
            b,o=self.step(b,self.i[k],donor=donor[j] if donor is not None else None,patch=patch)
            trace.append(o)
        return trace
    def check(self,poems):
        m=self.m; worst=0.; worstcopy=0.; pcount=0
        for n in [1,3,9,23,51,79]:
            ids=torch.tensor([m.encode(poems[i][:n+2]) for i in (0,13,121)])
            b=self.prefill(ids[:,:n])
            for j in (n,n+1):
                b,o=self.step(b,ids[:,j]); c={}; lp=m.forward(ids[:,:j+1],cache=c)[:,-1]
                worst=max(worst,float((lp.exp()-o['lp'].exp()).abs().max()),float((temper(lp)-o['p']).abs().max()))
                worstcopy=max(worstcopy,float((c['copy'][:,-1].sum(-1)-o['mass']).abs().max()))
                pcount+=len(ids)
            a=self.sign(b,'？',True); a0=self.sign(b,'？',True,a,(*WRITES,'ptr','id')); opp=self.sign(b,'。',True)
            ab=self.sign(b,'？',True,opp,('Emb','id'))
            for j in range(2):
                worst=max(worst,float(tv(a0[j]['p'],a[j]['p']).max()),float(tv(opp[j]['p'],ab[j]['p']).max()))
        print('GATE custom tail vs stock (incl copy and raw), self patch and Emb+scatter swap',pcount,'rows; max prob error',worst,'max copy error',worstcopy)
        assert max(worst,worstcopy)<1e-9
        for s in '？！':
            q,d=self.i[s],self.i['。']; dr=self.w['descriptors'][:,q]-self.w['descriptors'][:,d]; ow=self.w['input.word'][:,q]-self.w['input.word'][:,d]
            print('sign',s,'vs 。 descriptor max abs diff',dr.abs().max().item(),'own input distance %.6f'%ow.norm(),'embedding distance %.6f'%(m.embed[q]-m.embed[d]).norm())
            assert dr.abs().max()==0 and torch.allclose(ow,m.embed[q]-m.embed[d])
        print('GATE reader and sign controls PASS',flush=True)
    def writing(self,o):
        # exact normalized residual accounting through the final L1 residual stream
        q,d=self.i['？'],self.i['。']; j=o['id'].shape[1]-1
        bias=self.w['bias'][j,q]-self.w['bias'][j,d]
        r={tag:(o[tag]@self.direction)/o['rms'] for tag in WRITES}
        lgt=o['vlog'][:,q]-o['vlog'][:,d]
        assert float((sum(r.values())+bias-lgt).abs().max())<1e-9
        full=o['lp'][:,q]-o['lp'][:,d]
        r.update(bias=bias.expand_as(lgt),pointer=full-lgt,total=full,P問號=o['p'][:,q],P句號=o['p'][:,d])
        return r
    def mediate(self,b,s='？',extra=False,full=True):
        # swap one clean write in each direction. Prior tokens strictly causal, thus identical.
        q,d=self.sign(b,s,extra),self.sign(b,'。',extra)
        a,o=q[-1],d[-1]; p,t=a['p'],o['p']; me=self.i['我']; vp,vt=temper(a['vlog']),temper(o['vlog'])
        res={'TV':tv(p,t),'TVvoc':tv(vp,vt),'copy_q':a['mass'],'copy_d':o['mass'],'vI_q':vp[:,me],'vI_d':vt[:,me]}
        for char in '我你~\n ，。！？嗎呢誰答':
            res[char+'_q']=p[:,self.i[char]]; res[char+'_d']=t[:,self.i[char]]
        res['prevQ']=(b['id']==self.i['？']).any(1).double()
        res['att_ptr']=tv(a['ptr'].softmax(-1),o['ptr'].softmax(-1))
        for tag in HEADS: res['att_'+tag]=tv(a['att'+tag],o['att'+tag])
        for tag in WRITES: res['dist_'+tag]=(a[tag]-o[tag]).norm(dim=1)
        if full:
            for name,patch in ROUTES.items():
                qp=self.sign(b,s,extra,d,patch)[-1]['p']; dp=self.sign(b,'。',extra,q,patch)[-1]['p']
                res['move_'+name]=(tv(qp,p)+tv(dp,t))/2
                res['lost_'+name]=res['TV']-(tv(qp,t)+tv(dp,p))/2
                res['me_'+name]=(p[:,me]-qp[:,me]+dp[:,me]-t[:,me])/2
        return res
    def rollout(self,b,sign,noise,off=False):
        tok=self.i[sign]; ys=[]
        for j in range(K):
            b,o=self.step(b,tok,off); tok=(o['p']/noise[:,j]).argmax(1); ys.append(tok)
        return [self.m.decode(ids) for ids in torch.stack(ys,1).tolist()]

class Records:
    def __init__(self): self.storage=defaultdict(lambda:defaultdict(list))
    def put(self,name,rows):
        for key,x in rows.items(): self.storage[name][key].append(x.clone())
    def get(self,name): return {k:torch.cat(v,0) for k,v in self.storage[name].items()}

def report_mech(name,r,primary=False):
    print('\nREADING',name,'n',len(r['TV']),'post-sampling TV',show(r['TV']),'vocab only TV',show(r['TVvoc']))
    for f in ['copy','vI','我','你','~','\n',' ','，','。','！','？','嗎','呢','誰','答']:
        p,d=r[f+'_q'],r[f+'_d']
        print(f'{name} {f!r} left={p.mean()*100:.3f}% period={d.mean()*100:.3f}% delta_pp {local(p-d)}')
    print('attn TV (pointer row conditional on copy)', ' '.join(f'{tag}={r["att_"+tag].mean():.5f}' for tag in (*HEADS,'ptr')))
    print('mean residual-write L2 change',' '.join(f'{tag}={r["dist_"+tag].mean():.5f}' for tag in WRITES))
    if 'move_ptr' not in r: return
    moves=sorted(ROUTES,key=lambda k:float(r['move_'+k].mean()),reverse=True)
    for tag in moves:
        mu=r['move_'+tag]; lost=r['lost_'+tag]; frac=float(lost.mean()/r['TV'].mean())
        print(f'{name} swap {tag:7s} movement={show(mu)} TVlost={lost.mean():+.5f} attenuation={frac*100:+.2f}% I_loss_pp={local(r["me_"+tag])}')
    for prev in [0,1]:
        t=r['prevQ']==prev
        if int(t.sum())>0:
            print(f'{name} earlier ？={prev} n={int(t.sum())} TV={r["TV"][t].mean():.5f} vocabTV={r["TVvoc"][t].mean():.5f} I_delta_pp={100*(r["我_q"][t]-r["我_d"][t]).mean():+.3f}', 'moves',' '.join(f'{tag}={r["move_"+tag][t].mean():.5f}' for tag in INDIV))
    if not primary: return
    a,e=stats(r['TV']); ok=a-1.96*e>.05
    for tag in INDIV:
        if tag=='ptr': continue
        x=r['move_ptr']-r['move_'+tag]; a,e=stats(x); ok=ok and a-1.96*e>0
        print('D: ptr minus',tag,'movement',show(x))
    print('D: TV > 0.05 and pointer-score movement wins PASS',ok,flush=True)
    return ok

def paired(name,q,d,primary=False):
    a,b=q.double(),d.double(); diff=a-b; size=len(a)
    print('\nPAIRED',name,'n',size)
    for i,f in enumerate(FEATURES):
        if not primary and f not in ['complete','Q','diffQ','qsign','periodS','我','starts我','uptake','Iuptake','Iperiod','repeat','tilde']: continue
        print(f'{name} {f} left={100*a[:,i].mean():.3f}% ({int(a[:,i].sum())}) right={100*b[:,i].mean():.3f}% ({int(b[:,i].sum())}) delta_pp {local(diff[:,i])}')
    if not primary:return
    y=diff[:,FEATURES.index('Q')]; mu,se=stats(y); ok=mu-1.96*se>.03
    print(f'C: Q lift >3 pp PASS {ok} SE_pp={100*se:.3f} MDE80_pp={280*se:.3f} changed_only_left={int((y>0).sum())} changed_only_right={int((y<0).sum())}')
    g=torch.Generator().manual_seed(98099)
    for f in ('Q','我','uptake'):
        y=diff[:,FEATURES.index(f)]; draw=(torch.randint(2,(2000,size),dtype=torch.int8,generator=g)*2-1).double()@y/size
        print('sign-reversal paired null',f,'pp mean %.3f central 95%% [%.3f,%.3f]'%(draw.mean()*100,draw.quantile(.025)*100,draw.quantile(.975)*100))
    return ok

def batches(items):
    bins=defaultdict(list)
    for row in items: bins[row[1]].append(row)
    for j in sorted(bins):
        for k in range(0,len(bins[j]),64): yield bins[j][k:k+64]

def experiment(m,engine,poems,selected,first):
    rec=Records(); rng=torch.Generator().manual_seed(98026)
    assert not {p for p,j,w in selected['U']}&{p for p,j,w in selected['S']}
    for name,sample in selected.items():
        print('COHORT',name,'n',len(sample),'source_final',Counter(w[-1] for p,j,w in sample).most_common(8),flush=True)
        if not sample: continue
        with open('pairs-'+name+'.jsonl','w',encoding='utf8') as f:
            for rows in batches(sample):
                prefixes=[poems[p][:j] for p,j,w in rows]; words=[w for p,j,w in rows]
                assert all(t[-1]==w[-1] and poems[p][j]==('。' if name=='S' else '？') for (p,j,w),t in zip(rows,prefixes))
                page=torch.tensor([m.encode(t) for t in prefixes]); assert int((page==1).sum())==0
                b0=engine.prefill(page[:,:-1]); b,o=engine.step(b0,page[:,-1]); rec.put('write'+name,engine.writing(o))
                main=name=='U'
                rec.put(name,engine.mediate(b,full=main))
                if main:
                    rec.put('Uexcl',engine.mediate(b,s='！')); rec.put('Ubreak',engine.mediate(b,extra=True))
                if name not in ('U','S'): continue
                g=torch.empty((len(rows),K,len(m.vocab)),dtype=torch.double).exponential_(generator=rng)
                texts={}; feats={}
                for key,sign,no in [('q','？',False),('d','。',False),('ex','！',False),('qoff','？',True),('doff','。',True)]:
                    if not main and key not in ('q','d'): continue
                    texts[key]=engine.rollout(b,sign,g,no)
                    feats[key]=torch.tensor([continuation(w,t) for w,t in zip(words,texts[key])])
                rec.put(name+'free',feats)
                idx=[i for i,w in enumerate(words) if w[-1]=='嗎'] if main else []
                if idx:
                    sm=engine.prefill(page[idx,:-1]); small={k:feats[k][idx] for k in ['q','d']}
                    for key,sign in [('minusq','？'),('minusd','。')]:
                        tt=engine.rollout(sm,sign,g[idx]); texts[key]=['']*len(rows)
                        for i,t in zip(idx,tt): texts[key][i]=t
                        small[key]=torch.tensor([continuation(words[i],t) for i,t in zip(idx,tt)])
                    rec.put(name+'minus',small)
                for ix,(p,j,w) in enumerate(rows):
                    f.write(json.dumps(dict(seed=first+p,position=j,source=w,prefix=prefixes[ix],**{k:v[ix] for k,v in texts.items() if v[ix]}),ensure_ascii=False)+'\n')
        wr=rec.get('write'+name)
        print('WRITING',name,'on last character, additive log odds ？/。 before temperature; P fields after sampling transform:',' '.join(f'{k}={v.mean():+.5f}' for k,v in wr.items()))
        dverdict=report_mech(name,rec.get(name),primary=(name=='U'))
        if name=='U':
            D=dverdict; report_mech('U！vs。',rec.get('Uexcl')); report_mech('U+newline',rec.get('Ubreak'))
            left=rec.get('U'); ctl=rec.get('Uexcl')
            print('U ？vs。 less ！vs。 paired TV difference',show(left['TV']-ctl['TV']))
            for tag in INDIV: print('U sign control movement difference',tag,show(left['move_'+tag]-ctl['move_'+tag]))
            r=rec.get('Ufree'); C=paired('U_？vs。',r['q'],r['d'],True)
            paired('U_！vs。',r['ex'],r['d']);paired('U_？vs！',r['q'],r['ex']);paired('U_OFF_？vs。',r['qoff'],r['doff'])
            for feature in ['Q','diffQ','我','uptake']:
                j=FEATURES.index(feature); print('U on minus off sign effect pp',feature,local((r['q'].double()-r['d'].double()-r['qoff'].double()+r['doff'].double())[:,j]))
            sm=rec.get('Uminus')
            if sm:
                for k,l,z in [('q','d','嗎？vs嗎。'),('minusq','minusd','bare？vs bare。'),('q','minusq','嗎？vs bare？'),('d','minusd','嗎。vs bare。'),('q','minusd','嗎？vs bare。')]:
                    paired('U_'+z,sm[k],sm[l])
        elif name=='S':
            r=rec.get('Sfree'); paired('S_？vs。',r['q'],r['d'])
    return C,D
