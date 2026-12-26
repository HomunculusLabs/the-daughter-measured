"""Compute all pair scores, a vocabulary ledger, and fixed-context discovery contrasts."""
from core import *
import gzip

def matrixatlas(m,tab):
    W=m.W; p,r,value=tab; u=m.unembed; ov=value@u.T
    # W=individual word and D=projection of fixed descriptors. Same full RMS for each part.
    scale=(m.embed.square().mean(1,True)+1e-6).rsqrt()
    def parts(end):
        z=W[end+'.meaning']; d=W['descriptors']
        return {'W':W[end+'.word'].T,'G':(z[:,:96]@d[:96]).T,'S':(z[:,96:]@d[96:]).T}
    E={n:x*scale for n,x in parts('input').items()}; U=parts('output')
    print('D73 matrixatlas 384x384 rows: query for QK, source for OV. W=word G=tags S=sound D=G+S. Each input component uses full RMS. Unit = raw logit.')
    print('embedding maxerr %.3g unembedding %.3g'%(checkmax(sum(E.values())-norm(m.embed)),checkmax(sum(U.values())-u)))
    print('position.1 lag0..11 + 16 32 64 79 127 last row:',[(k,round(W['position.1'][-1,-1-k].item(),5)) for k in (*range(12),16,32,64,79,127)])
    err=max((W['position.1'].diagonal(-j)-W['position.1'][-1,-1-j]).abs().max().item() for j in range(D)); print('position.1 max within-lag range from last %.3g'%err)
    q=W[N+'.q'].T; k=W[N+'.k'].T; vo=W[N+'.v'].T@W[N+'.o'].T
    matrices={'prev':(q[:,:H]@k[:,:H].T/math.sqrt(D),E,p),'curr':(q[:,H:]@k[:,H:].T/math.sqrt(D),E,r),'OV':(vo,U,ov)}
    terms={}; sample=m.encode('~。\n，？！ 我你妳愛疼唱月年兒的見嗎來誰名忘聽花是還字了')
    def cent(z): return z-z.mean(-1,True)
    for name,(op,right,y) in matrices.items():
        split={i+j:x@op@z.T for i,x in E.items() for j,z in right.items()}
        err=checkmax(sum(split.values())-y); print(name,'reconstruct maxerr %.3g'%err)
        pooled={n:sum(z for key,z in split.items() if key.replace('S','D').replace('G','D')==n) for n in ['WW','WD','DW','DD']}
        terms[name]={'full':y,**pooled}; s=th.linalg.svdvals(cent(y)); a=s.square()/s.square().sum()
        print('%s unweighted row-centered RMS %.5f, first singular energy %.5f, first 5 %.5f, PR %.4f, diag mean %.5f, diag top rate %.5f'%(name,cent(y).square().mean().sqrt(),a[0],a[:5].sum(),a.square().sum().reciprocal(),cent(y).diag().mean(),(y.argmax(1)==th.arange(V)).double().mean()))
        print(name,'components: centered rms / signed fraction via projection onto total (sums to 1 per partition, not unique variance)')
        print(' '.join('%s:%.5f/%+.5f'%(n,cent(z).square().mean().sqrt(),(cent(z)*cent(y)).sum()/cent(y).square().sum()) for n,z in {**pooled,**split}.items()))
        mean=cent(y).mean(0); print(name,'mean row',top(m,mean,10)); print(name,'mean-row fraction %.5f'%(mean.square().mean()/cent(y).square().mean()))
        for i in sample: print(name,show(m.vocab[i]),top(m,cent(y)[i],4))
    filename='all-pairs.tsv.gz'
    cols={k+'_'+n:y.tolist() for k,z in terms.items() for n,y in z.items()}
    with gzip.open(filename,'wt',encoding='utf8',compresslevel=2) as f:
        f.write('i\tj\tchar_i\tchar_j\t'+'\t'.join(cols)+'\n')
        for i,a in enumerate(m.vocab):
            for j,b in enumerate(m.vocab): f.write('%d\t%d\t%s\t%s\t'%(i,j,show(a),show(b))+'\t'.join('%.9g'%x[i][j] for x in cols.values())+'\n')
    print('pair ledger rows',V*V,'path',filename)

def drill(m,tab,data):
    n=data.size(0); ids=data[:,:T].contiguous(); pos=lag(T); valid=pos>=0; z=th.arange(T)>=4
    Dct={}; rows={}; Vs={}; cpkeys=['a','pos','delPrev','delCur','noPos','uniform']
    def collect(k,t): Dct.setdefault(k,[]).append(t.clone())
    def pool(k,y,ix):
        y=y.reshape(ix.numel(),-1)
        if k not in rows: rows[k]=th.zeros((V,y.size(-1)))
        rows[k].index_add_(0,ix.flatten(),y)
    def gather(p,index): return p.gather(-1,index[...,None]).squeeze(-1)
    for sub in ids.split(16):
        x0,pr,cu,po,a,w=page(m,sub,tab); stock=run(m,sub,x0,a@w); off=run(m,sub,x0,0); prob,vocab,copy,g=stock; delta=prob-off[0]; dv=vocab-off[1]
        collect('tv0',tv(prob,off[0])); collect('KL',kl(prob,off[0])); collect('tvV',tv(vocab,off[1])); collect('dgate',g-off[3]); collect('dH',entropy(prob)-entropy(off[0])); collect('flip',(prob.argmax(-1)!=off[0].argmax(-1)).double())
        for label,h in [('a',a),('pos',po.softmax(-1).expand_as(a)),('delPrev',(cu+po).softmax(-1)),('delCur',(pr+po).softmax(-1)),('noPos',(pr+cu).masked_fill(~valid,-th.inf).softmax(-1)),('uniform',th.zeros_like(a).masked_fill(~valid,-th.inf).softmax(-1))]:
            collect(label+'mass',h[:,z].mean(1)) # position-index marginal only
            collect(label+'lag',th.stack([(h*(pos==i)).sum(-1) for i in range(10)],-1))
            collect(label+'top',(h.argmax(-1)==a.argmax(-1)).double()); collect(label+'ent',entropy(h)); collect(label+'loss',tv(a,h)); collect(label+'topmass',h.max(-1).values)
            if label!='a': collect('tv'+label,tv(prob,run(m,sub,x0,h@w)[0]))
        for k in (0,1,2,3):
            i=sub.roll(k,1); collect('dP%d'%k,gather(delta,i)); collect('dV%d'%k,gather(dv,i))
            collect('tvcut%d'%k,tv(prob,run(m,sub,x0,(a*(pos!=k))@w)[0]))
        collect('tvcut4+',tv(prob,run(m,sub,x0,(a*(pos<4))@w)[0]))
        collect('induction',(a[:,:,1:]*(sub[:,:,None]==sub[:,None,:-1])).sum(-1)); collect('same',(a*(sub[:,:,None]==sub[:,None,:])).sum(-1)); collect('match_src',gather(delta,sub.gather(1,a.argmax(-1))))
        collect('tilde',(a*(sub[:,None,:]==0)).sum(-1)); collect('line',(a*(sub[:,None,:]==m.id['\n'])).sum(-1)); collect('period',(a*(sub[:,None,:]==m.id['。'])).sum(-1))
        for k,val in [('Q',delta),('V',dv),('Sources',th.zeros_like(prob).scatter_add_(2,sub[:,None,:].expand(-1,T,-1),a)),('prev',delta),('vprev',dv),('win',delta),('Ptr',copy-off[2])]:
            ix=sub if k not in ['prev','vprev','win'] else (sub.roll(1,1) if k!='win' else sub.gather(1,a.argmax(-1)))
            pool(k,val[:,z],ix[:,z]); pool('n'+k,th.ones_like(val[:,z,:1]),ix[:,z])
    Dct={k:th.cat(v) for k,v in Dct.items()}; print('DISCOVERY t>=4, steps',n*z.sum().item())
    for lab in cpkeys:
        print(lab,'top agrees %.5f peak %.5f attention TV %.5f H %.5f lag distribution 0..9:'%tuple(Dct[lab+k][:,z].mean() for k in ('top','topmass','loss','ent')), ' '.join('%.5f'%x for x in Dct[lab+'lag'][:,z].mean((0,1))))
    for k,x in Dct.items():
        if any(k.startswith(t) and k[len(t):] in ['top','topmass','ent','lag','loss','mass'] for t in cpkeys): continue
        print('metric',k,'mean %.6f %.6f/%.6f/%.6f'%(x[:,z].mean(),*x[:,z].quantile(th.tensor([.1,.5,.9]))))
    for k in ['Q','V','Ptr','Sources','prev','vprev','win']:
        values=rows[k]; count=rows['n'+k]; avg=values/count.clamp_min(1); print(k,'global',top(m,values.sum(0)/count.sum(),8))
        if k in ['V','Ptr','vprev']: continue
        for i in count.flatten().topk(18).indices:
            sel=(ids[:,z] if k not in ['prev','win'] else ids.roll(1,1)[:,z])==i
            print(k,show(m.vocab[i]),int(count[i]),' '.join('%.3f'%a for a in Dct['alag'][:,z][sel].mean(0)[:4]) if k=='Q' else '',top(m,avg[i],4))
    ids1=ids.roll(1,1); ids2=ids.roll(2,1)
    for x in ['我愛','你愛','愛你','你。','愛你。','~我','唱歌','。~','。\n','聽見','歲月','名字','我是']:
        sel=(ids==m.id[x[-1]])&(ids1==m.id[x[-2]])&z
        if len(x)==3: sel &= ids2==m.id[x[-3]]
        if sel.sum()>0: print('phrase',x.replace('\n','⏎'),int(sel.sum()),'tv, tvV, dgate, dP1 %.5f %.5f %.5f %.5f'%tuple(Dct[k][sel].mean() for k in ('tv0','tvV','dgate','dP1')))
    stamp('discovery done')
