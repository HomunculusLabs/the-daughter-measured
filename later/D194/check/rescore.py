"""Independent D194-v scoring. Hook only observes final states at stock pointer call.
Compare worker's two TSVs against regenerated IDs/text and every recalculated field.
"""
import sys
sys.dont_write_bytecode=True
from sample import (defaultdict,Counter,Path,csv,json,sys,torch as t,fn,log,logtext,weights,digest,
                    expected,src,math,itertools,roles,model)
maxdiff=defaultdict(float)

def check(k,a,b,relative=False):
    delta=(a-b).abs()
    if relative:delta=delta/(1+abs(b))
    z=float(delta.max());assert z<1e-9,(k,z)
    maxdiff[k]=max(maxdiff[k],z)

class Stock:
    def __init__(self):
        self.net=model(); self.W=self.net.W
        saved=self.net._scores
        def observe(x,n,i):
            scores=saved(x,n,i)
            if n=='pointer':self.final=x; self.L=scores[:,-1].clone()
            return scores
        self.net._scores=observe
    def ask(self,rows,indices):
        texts=[r[-1][i] for r in rows for i in indices]
        X=t.tensor([self.net.encode(u) for u in texts]); assert X.min()==0 and not (X==1).any()
        cache={}; lp=self.net.forward(X,cache)[:,-1]
        n,l=X.shape
        S=self.L.exp(); logits=fn.linear(self.final[:,-1],self.net.unembed,self.W['bias'][l-1]); V=logits.exp()
        T=S.sum(1)+V.sum(1)
        check('merged',V.scatter_add(1,X,S)/T[:,None],lp.exp())
        check('slot prob',S/T[:,None],cache['copy'][:,-1])
        g=cache['copy'][:,-1].sum(1)
        check('gate via log partition',t.sigmoid(self.L.logsumexp(1)-logits.logsumexp(1)),g)
        # Recompute scores with original check's last-axis reduction on the
        # observed states to check their quoted worst roundoff independently.
        Q=fn.linear(self.final[:,-1],self.W['pointer.q']); K=fn.linear(self.final,self.W['pointer.k'])
        shift=t.zeros_like(K);shift[:,1:,:64]=K[:,:-1,:64];shift[:,:,64:]=K[:,:,64:]
        pos=self.W['position.2'][l-1,:l]
        same_reduce=pos+((shift*Q[:,None]).sum(2)/math.sqrt(128))
        alt=same_reduce.exp().sum(1); check('linear_biased_gate',alt/(alt+V.sum(1)),g)
        # Separate audit of the rounded worst-error receipt: use the worker's
        # exact operations, including separate bias addition after matmul.
        W=self.W; x=self.net.embed[X]
        from daughter import rms_norm
        for lnum in range(2):
            h0=rms_norm(x); msg=0
            for hnum in range(2):
                tag=f'layers.{lnum}.heads.{hnum}'
                msg=msg+cache[tag]@(h0@W[tag+'.v'].T)@W[tag+'.o'].T
            x=x+msg+cache[f'layers.{lnum}.mlp']@W[f'layers.{lnum}.second'].T
        x=rms_norm(x); check('observed vs replayed hidden',x,self.final)
        p=x[:,-1] @ W['pointer.q'].T; k=x @ W['pointer.k'].T
        key=t.cat([fn.pad(k[:,:-1,:64],(0,0,1,0)),k[:,:,64:]],-1)
        slots=((p[:,None]*key).sum(-1)/math.sqrt(128)+pos).exp().sum(1)
        vocab=(x[:,-1] @ self.net.unembed.T+W['bias'][l-1]).exp().sum(1)
        check('stock_gate',slots/(slots+vocab),g)
        sh=lambda z:z.reshape(len(rows),len(indices),*z.shape[1:])
        if len(indices)==4:
            # Cross by separately contracting the two halves, then shift the
            # first score by one slot (rather than rearranging keys).
            score=sh(Q)[:,:,None,:,None]; left,right=sh(K).chunk(2,-1)
            a=(left[:,None]@score[:,:,:,:64,:]).squeeze(-1)
            b=(right[:,None]@score[:,:,:,64:,:]).squeeze(-1)
            total=b.clone(); total[:,:,:,1:]+=a[:,:,:,:-1]
            crossed=(pos+total/math.sqrt(128)).exp()
            check('diagonal vs stock bids',t.stack([crossed[:,j,j] for j in range(4)],1),sh(S),True)
            return sh(S),sh(V),sh(g),crossed
        return sh(S),sh(V),sh(g)

def plan(s,v,g,slots):
    # For each role, collect the mixed page carrying A, and its complement.
    B=len(s); ind=t.arange(B); table=t.empty(B,4,2); untouched=s.mean(1).clone()
    for j in range(4):
        for k,x in enumerate('AB'):
            donor=next(h for h,w in enumerate(roles[2:]) if w[j]==x)
            table[:,j,k]=s[ind,donor,slots[:,j]]
        untouched[ind,slots[:,j]]=0
    bg=untouched.sum(-1); vbar=v.sum(2).mean(1); m=s.sum(2).mean(1); T=m+vbar
    # Compute all forecasts from center +/- half the raw advantage of each swap.
    # This does not construct each hypothetical score vector as the worker did.
    dif=table[...,0]-table[...,1]; edges=[]
    for a,b,c,d in itertools.permutations(range(4)):
        edges.append(t.stack([dif[:,a]-dif[:,c],dif[:,b]-dif[:,d]],1))
    E=t.stack(edges,1);h,l=E.unbind(-1)
    u=(h+l)/2; z=(l-h)/2; offset=t.stack((u,-u,z,-z),2)
    bids=m[:,None,None]+offset; gate=1-vbar[:,None,None]/(bids+vbar[:,None,None])
    check('unchanged center',bg+table.sum(1).mean(1),m,True)
    check('no pooled forecast',bids[:,:,:2].sum(2),bids[:,:,2:].sum(2),True)
    # Identity checked directly by summing all four columns for every layout.
    direct=t.stack([bg+sum(table[:,j,int(x=='B')] for j,x in enumerate(pattern)) for pattern in roles],1)
    check('primary center form',bids[:,0],direct,True)
    d=100*(gate[:,:,:2]-gate[:,:,2:]); held=100*(gate[:,:,:2]-g[:,None])
    check('analytic d',d.mean(2),-100*(vbar*T)[:,None]*h*l/((T[:,None]**2-u**2)*(T[:,None]**2-z**2)))
    assert t.equal(d.mean(2)<0,h*l>0)
    return dict(mixg=g,bg=bg,Vbar=vbar,Tbar=T,table=table,edge=E[:,0],sfix=bids[:,0],gfix=gate[:,0],d=d,held=held)

def measured(s,v,g,F,slots,fore,rows):
    B,_,L=s.shape; ind=t.arange(B); S=s.sum(-1); V=v.sum(-1)
    y=(g[:,:2]-g[:,2:])*100; d=fore['d'][:,0]; held=fore['held'][:,0]
    su,sm=S[:,:2].sum(-1),S[:,2:].sum(-1); vu,vm=V[:,:2].sum(-1),V[:,2:].sum(-1)
    pooled=100*(su/(su+vu)-sm/(sm+vm))
    boosted=t.sigmoid(t.log(S[:,:2]/V[:,:2])+.10)
    assert (boosted>g[:,:2]).all();check('positive log odds',t.logit(boosted)-t.logit(g[:,:2]),.10)
    out=dict(g=g,S=S,V=V,y=y,e=y-d,held_e=y-held,pooled=pooled,positive=(boosted-g[:,:2])*100)
    T0=fore['Tbar']; sh=fore['sfix'][:,:2]; vh=fore['Vbar'][:,None]
    norm=(S+V)[:,:2]*(sh+vh)
    # Build an explicit contrast vector over donors for each held-out page
    # and position. At unedited slots subtract half of each mixed source.
    c=t.zeros((B,2,4,L)); c[:,0,0]=1; c[:,1,1]=1; c[:,:,2:]=-.5
    for j in range(4):
        for w in (0,1):
            for k in (2,3):c[ind,w,k,slots[:,j]]=-float(roles[w][j]==roles[k][j])
    check('donor weights sum',c.sum(2),0.)
    check('all slots and winners balanced',c.sum(1),t.tensor([1.,1.,-1.,-1.])[None,:,None])
    contrast=lambda x:(c*x[:,None]).sum(2)
    # Equivalent to changing query while integrating out a uniform random
    # key, and vice versa. Remainder is the centered interaction contrast.
    r=contrast(s); q=contrast(F.sum(2)/4); k=contrast(F.sum(1)/4); inter=r-q-k
    check('balanced raw',r.sum(2).mean(1)/T0,(su-sm)/2/T0)
    check('same-label reconstruction',S[:,:2]-r.sum(2),sh,True)
    # Also get interaction by applying the centering matrix directly.
    M=t.eye(4)-.25
    H=M@F.permute(0,3,1,2)@M
    check('independent QxK',inter/T0[:,None,None],contrast(H.diagonal(dim1=-2,dim2=-1).mT)/T0[:,None,None])
    for label,raw in {'Q':q,'K':k,'QxK':inter,'all':r}.items():
        total=raw.sum(2); conv=100*total/T0[:,None]
        out['raw_'+label]=total; out['pct_'+label]=conv; out['gate_'+label]=100*total*vh/norm
        role=raw.gather(2,slots[:,None].expand(-1,2,-1))*100/T0[:,None,None]
        for name,block in zip(['early','late','spares','other'],[role[:,:,0],role[:,:,1],role[:,:,2:].sum(2),conv-role.sum(2)]):
            out['pct_'+label+'_'+name]=block
    avg=F.sum(1)/4
    for j,name in enumerate(('early','late')):
        for w in range(2):
            same=2 if roles[2][j]==roles[w][j] else 3
            a=avg[ind,w,slots[:,j]]; b=avg[ind,same,slots[:,j]]
            if name=='early':
                gap=[z for z,u in enumerate(rows) if u[1]!='main']
                if gap:assert t.equal(a[gap],b[gap])
            key='local_K_'+name
            if key not in out:out[key]=t.empty((B,2))
            out[key][:,w]=200*(a-b)/(a+b)
    out['raw_V']=V[:,:2]-vh; out['pct_V']=out['raw_V']*100/T0[:,None]
    out['gate_V']=-100*sh*out['raw_V']/norm
    out['gate_baseline']=held-d
    reco=sum(out['gate_'+a] for a in ('Q','K','QxK','V'))
    check('held gate explained',reco,out['held_e']);check('primary gate explained',reco+out['gate_baseline'],out['e'])
    return out

def group(cases):
    lengths=defaultdict(list)
    for i,row in enumerate(cases): lengths[len(row[2])].append(i)
    for indices in lengths.values():
        for a in range(0,len(indices),12):
            loc=indices[a:a+12]; batch=[cases[b] for b in loc]
            slots=t.tensor([[r[3]+1,r[4]+1,r[5],r[6]] for r in batch])
            yield loc,batch,slots

def check_file(name,cases,results):
    with (src/name).open(newline='') as f:
        reader=csv.reader(f,delimiter='\t'); head=next(reader); lines=list(reader)
    assert head[:8]==['seed','panel','base_json','p','q','i','j','AB']
    assert len(lines)==len(cases) and len(set(head))==len(head)
    for row,r in zip(lines,cases):
        assert [int(row[0]),row[1],json.loads(row[2]),*map(int,row[3:7]),row[7]]==r[:-1]
    ref=t.tensor([[float(x) for x in row[8:]] for row in lines]); assert t.isfinite(ref).all()
    columns={}
    for k,v in results.items():
        if v.ndim==1:columns[k]=v
        else:
            for j,col in enumerate(v.reshape(len(cases),-1).mT):columns[f'{k}_{j}']=col
    assert set(columns)==set(head[8:]); rebuilt=t.stack([columns[c] for c in head[8:]],1)
    check(name,rebuilt,ref,True)
    log(name,'all metadata, layouts and numerical values pass:',len(cases),'rows x',len(head),'columns;',ref.numel(),'numeric cells; max absolute',float(abs(rebuilt-ref).max()),'max scaled',maxdiff[name])
    return ref.numel()

def main():
    assert digest('templates.json')=='43dc75257f9f3223befb0639d4436745c07709ec2dfcbc3e5d6515012984fc2e'
    log('Rescore code sha256',digest(__file__))
    cases=json.loads(Path('templates.json').read_text()); stock=Stock()
    def merged(phase):
        buf={}
        for loc,b,slots in group(cases):
            if phase=='mixed':got=plan(*stock.ask(b,[2,3]),slots)
            else:got=measured(*stock.ask(b,[0,1,2,3]),slots,{k:v[loc] for k,v in f.items()},b)
            for k,v in got.items():
                if k not in buf:buf[k]=t.full((len(cases),*v.shape[1:]),float('nan'))
                buf[k][loc]=v
        assert all(t.isfinite(a).all() for a in buf.values())
        return buf
    f=merged('mixed'); n1=check_file('forecast.tsv',cases,f)
    log('Mixed-only recomputation completed before unanimous rescoring. Example fixed d_A d_B',*[f'{x:+.6f}' for x in f['d'][0,0]])
    r=merged('all'); n2=check_file('outcomes.tsv',cases,r)
    log('Independent numerical cells',n1+n2,'; example actual d_A d_B',*[f'{x:+.6f}' for x in r['y'][0]])
    for text in cases[0][-1]:assert json.dumps(text,ensure_ascii=False) in logtext
    for key,z in maxdiff.items():log('Max residual',key,f'{z:.3e}')
    assert 'stock_gate' in logtext and f"{maxdiff['stock_gate']:.3e}" in logtext
    log('PASS 4 x 4 donor crosses, all bid terms, exact early K null on both gap arms, +0.10 nat boost to each U, 24 shuffles, all identities')
    # Only estimates, no model parameters or activations stored.
    t.save((f,r),'replay.pt');log('Local estimates sha256',digest('replay.pt'))
    assert digest(weights)==expected; log('Weights after scoring',digest(weights))
if __name__=='__main__':main()
