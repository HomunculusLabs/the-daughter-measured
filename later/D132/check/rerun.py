"""Independent D132-v paired policy, Shapley, intervention and held-out replay."""
import sys
sys.dont_write_bytecode=True
from itertools import permutations
import time
from inputs import *
from reader import *
start=time.monotonic()
def status(*xs):print('elapsed %.1fs'%(time.monotonic()-start),*xs,flush=True)
class Ledger:
    def __init__(self,name,rows):
        self.name=name
        original=readrows(name)
        assert [int(z['seed']) for z in original]==[z[0] for z in rows]
        self.names=list(original[0])[1:];self.frozen=t.tensor([[float(z[h]) for h in self.names] for z in original]);self.offset=0
    def accept(self,computed):
        assert set(computed)==set(self.names),(self.name,set(computed)^set(self.names))
        values=t.stack([computed[k] for k in self.names],1);n=len(values)
        ref=self.frozen[self.offset:self.offset+n]
        error=(values-ref).abs()
        if error.max()>1e-7:
            i,j=(error>1e-7).nonzero()[0];print(self.name,self.offset+i,self.names[j],ref[i,j],values[i,j])
        close(self.name+' ledger',values,ref);self.offset+=n
    def finish(self):
        assert self.offset==len(self.frozen)
        status(self.name,len(self.names),'columns x',self.offset,'seeds independently matched')

def fields(table,key,x,n=3,begin=0):
    # shape page x horizon x feature, already averaged over paths
    for j in range(begin,x.size(1)):
        for d,label in enumerate(features[:n]):table[f'{j}:{key}.{label}']=x[:,j,d]

def scored(paths,ret,uniform):
    probs=wordlaw(ret.lp[...,:-1,:]);p=probs.gather(-1,paths[:,None,:,:,None].expand(-1,2,-1,-1,-1)).squeeze(-1)
    # Equal mixture of two policies for the opener, fresh 50/50 mixture of subsequent path laws.
    a=p[...,0:1];b=t.cat([t.ones_like(a),p[...,1:].cumprod(-1)],-1)
    lag=t.cat([t.ones_like(a),b[...,:-1]],-1)
    proposal=((lag/lag.sum(1,keepdim=True)).unsqueeze(-1)*probs).sum(1)
    target=t.searchsorted(proposal.cumsum(-1),uniform.unsqueeze(-1).contiguous()).squeeze(-1)
    close('replay sampled tokens',target,paths,.5)
    q=proposal.gather(-1,paths.unsqueeze(-1)).squeeze(-1).cumprod(-1)
    close('proposal product',q,a.mean(1)*b.mean(1),1.e-10)
    # Build all four joint density ratios explicitly, T/T, T/N, N/T and N/N.
    wt={(u,v):(a[:,u]*b[:,v]/q).unsqueeze(-1) for u in [0,1] for v in [0,1]}
    ft,fn=wt[0,0],wt[1,1]
    y,z=ret.y.unbind(1); gap=y-z;av=(y[:,:,1:]+z[:,:,1:])/2
    via_first=(wt[0,0]-wt[1,0]+wt[0,1]-wt[1,1])/2*av
    via_rest=(wt[0,0]-wt[0,1]+wt[1,0]-wt[1,1])/2*av
    own=ft*y[:,:,1:]-fn*z[:,:,1:]
    w=t.cat([t.ones_like(ft[:,:,:1]),(ft+fn)/2],-2)
    close('decomposition all',own,w[:,:,1:]*gap[:,:,1:]+via_first+via_rest)
    d={}
    def terms(name,x,n=3):fields(d,name,(w*x).mean(1),n)
    def put(name,x):fields(d,name,t.nn.functional.pad(x.mean(1),(0,0,1,0)),3,1)
    for name,v in [('matched',gap),('T',y),('N',z)]: terms(name,v,9)
    v=outcome(ret.v);terms('off',v[:,0]-v[:,1],4)
    cross=ret.bank_flip[:,0]-ret.bank_flip[:,1]
    terms('vocabBank',(gap+cross)*.5);terms('copyBank',(gap-cross)*.5)
    put('first',via_first);put('later',via_rest);put('mediated',via_first+via_rest);put('own',own)
    put('forceT',gap[:,:,1:]*ft);put('forceN',gap[:,:,1:]*fn)
    for label,x in [('meanWeightT',ft),('meanWeightN',fn),('historyTVproxy',(ft-fn).abs()/2)]:
        for j in range(4):d[f'{j+1}:{label}']=x[:,:,j,0].mean(1)
    for label,mask in [('image',images),('person',people),('other',other)]:
        weight=w[:,:,1:]*mask[paths[:,:,0]][:,:,None,None]
        put(label,weight*gap[:,:,1:]);
        for j in range(4):d[f'{j+1}:{label}.p']=weight[:,:,j,0].mean(1)
    return d,w

def routes(tbl,w,endpoint,mixed):
    # The delayed key and pointer key independently come from the twin or the real sign.
    game={}
    for flip,g in enumerate((endpoint,mixed)):
        for pflip,vals in enumerate((g.y,g.ptr_flip)):
            for s in [0,1]:
                key=(1-s,(1-s)^flip,(1-s)^pflip)
                game[key]=vals[:,s,:,1:,:4]
    inc=[t.zeros_like(game[0,0,0]) for j in range(3)]
    for order in permutations(range(3)):
        here=[0,0,0]
        for j in order:
            last=game[tuple(here)];here[j]=1
            inc[j]+=(game[tuple(here)]-last)/6
    gap=game[1,1,1]-game[0,0,0];close('Shapley sum',sum(inc),gap)
    for name,a,n in zip(('literal','delayed','directPtr','literalMinusHalf'),inc+[inc[0]-gap/2],(4,4,4,3)):
        fields(tbl,name,t.nn.functional.pad((w[:,:,1:]*a).mean(1),(0,0,1,0)),n,1)
    for label in 'matched.Y matched.I matched.P own.Y mediated.Y literal.Y delayed.Y directPtr.Y off.Y vocabBank.Y copyBank.Y first.Y later.Y'.split():
        tbl['5:'+label]=t.stack([tbl[f'{j}:'+label] for j in [2,3,4]]).mean(0)

def patchcheck(ctx,paths,ret,check):
    short=paths[:,:,:1];baseline=ret.y[:,:,:,:2]
    census={'L0H0':{'H00':slice(None)},'L0n86':{'M0':[86]},'L1n113':{'M1':[113]},'L1n4':{'M1':[4]},'eight':{'M0':[33,61,86,108,122],'M1':[4,100,113]}}
    out={}
    for name,units in census.items():
        for j,where in enumerate(('sign','word')):
            if check:
                # sham: flip donor beforehand, neutralizing the sign reversal
                donor={k:v.flip(1) for k,v in ret.states.items() if k in units}
                close('same-source patches',ctx.run(short,patch=(j,units,donor)).y,baseline)
            swapped=ctx.run(short,patch=(j,units,ret.states)).y
            loss,rescue=(baseline-swapped).mean(2).unbind(1);rescue=-rescue
            for label,val in [('loss',loss),('rescue',rescue),('score',(loss+rescue)/2)]:fields(out,f'{name}.{where}.{label}',val,2,j)
            if name not in ('L0H0','eight'):
                a,ix=next(iter(units.items()))
                for i,s in enumerate('TN'):out[f'{j}:{name}.{s}.activation']=ret.states[a][:,i,:,j,ix[0]].mean(1)
    return out

def primary(rows,smoke):
    primary=Ledger('primary',rows);patch=Ledger('patch',rows[:384]);g=rng(13202)
    paths=[]
    for i,line in enumerate(txt('paths.tsv').splitlines()[1:]):
        seed,*paths_i=line.split('\t');assert int(seed)==rows[i][0] and len(paths_i)==12
        paths.append([m.encode(s) for s in paths_i])
    paths=t.tensor(paths);assert paths.shape==(len(rows),12,4) and words[paths].all()
    samples=[]
    for j in range(0,len(rows),24):
        ctx=TwinRead([s for _,s,_ in rows[j:j+24]])
        u=t.rand((4,24,12),generator=g).permute(1,2,0)
        u[:,:,0]=(u[:,:,0]+t.arange(12))/12
        p=paths[j:j+24];real=ctx.run(p,copy_swap=True)
        if not j:
            ctx.stock_check(real,range(24))
            sham=ctx.run(p,read='\n\n')
            close('nonword label sham',wordlaw(sham.lp[:,0]),wordlaw(real.lp[:,1]),1e-10)
            close('identical sign twin',sham.lp[:,1],real.lp[:,1])
        tbl,w=scored(p,real,u);routes(tbl,w,real,ctx.run(p,delay_swap=True,copy_swap=True))
        if j<384:patch.accept(patchcheck(ctx,p,real,j==0))
        primary.accept(tbl)
        samples.append(t.stack([tbl['1:matched.Y'],tbl['5:matched.Y'],tbl['1:literalMinusHalf.Y']],1))
        if j%384==0:status('primary from page',j)
        if smoke:return
    primary.finish();patch.finish()
    x=t.cat(samples);idx=t.randint(len(x),(2000,len(x)),generator=rng(13203))
    for i,label in enumerate(['survival','sustained','literal minus half']):
        a=x[:,i];se=float(a.std()/len(a)**.5);qt=.0125 if i<2 else .025
        means=a[idx].mean(1);l,h=t.quantile(means,t.tensor([qt,1-qt])).tolist();mu=float(a.mean())
        answer='SUPPORTED' if l>(1 if i<2 else 0) else 'REFUTED' if h<1 else 'UNRESOLVED'
        print('independent decision',label,'%+.4f [%+.4f, %+.4f]'%(mu,l,h),'SE %.4f 80%% shift %.4f'%(se,se*(2.24+.84)),answer)
        assert answer==['SUPPORTED','REFUTED','SUPPORTED'][i]
        assert '%+.4f [%+.4f, %+.4f]'%(mu,l,h) in txt('output.txt')

def diagnostic(x):
    tval,nval=x.y.unbind(1);d=tval-nval
    off=outcome(x.v)
    return t.stack([d[...,0],d[...,1],d[...,2],d[...,4]-d[...,5],d[...,4],d[...,5],tval[...,6],nval[...,6],off[:,0,...,0]-off[:,1,...,0]],-1)
def summ(z):return ' '.join(f'{k} {float(v):+.4f}' for k,v in zip('Y I P uncondY uncondI uncondP Tword Nword offY'.split(),z))

def controls(saved,smoke):
    natural=[];letters=[];swapped=[]
    for label in ['four','naturalT','naturalN']:
        rows=saved[label];table=Ledger(label,rows);obs=[]
        for j in range(0,len(rows),32):
            part=rows[j:j+32];n=len(part);out={};p=t.tensor([m.encode(text) for _,_,text in part])[:,None]
            ctx=TwinRead([s for _,s,_ in part]);syms='~\n。？！' if label=='four' else '~\n';ans=ctx.run(p,syms)
            if not j:ctx.stock_check(ans,range(4))
            for ix,sym in enumerate(syms[1:]):
                key='。~vs。'+('⏎' if sym=='\n' else sym);fields(out,key,ans.y[:,0,0]-ans.y[:,ix+1,0],4)
            if label=='four':
                for h in ['？','！']:
                    tx=TwinRead([s[:-1]+h for _,s,_ in part]).run(p)
                    fields(out,h+'~vs'+h+'⏎',tx.y[:,0,0]-tx.y[:,1,0],4)
                fix='月花我你的愛';f=t.tensor(m.encode(fix)).reshape(1,-1,1).expand(n,-1,1)
                tx=ctx.run(f);delta=tx.y[:,0]-tx.y[:,1]
                for idx,opener in enumerate(fix):fields(out,'force'+opener,delta[:,idx],4,1)
                choices=p[:,:,:3].expand(n,3,-1).clone();choices[:,1:,2]=t.tensor(m.encode('。，'))
                swapped.append(diagnostic(ctx.run(choices))[:,:,3])
            else:
                obs.append(diagnostic(ans)[:,0,2:]);letters.append(p[:,0,1:])
            table.accept(out)
            if smoke:break
        if not smoke:table.finish()
        if obs:natural.append(t.cat(obs))
    if smoke:return
    obs=t.cat(natural);letters=t.cat(letters);non=~words[letters];dot=letters==m.id['。']
    for name,mask in [('pooled',t.ones_like(non)),('at any nonword',non),('at 。',dot),('unbroken',~non.cumsum(1).bool())]:
        values=obs[mask];print(name,len(values),'contribution %+.4f'%(values[:,0].sum()/mask.numel()),summ(values.mean(0)))
        assert summ(values.mean(0)) in txt('output.txt')
    for desc,value in zip(('word','。','，'),t.cat(swapped).mean(0)):
        print('third',desc,summ(value));assert summ(value) in txt('output.txt')

def exact(rows,smoke):
    allowed=words.nonzero().flatten();parts=[];test=readrows('primary')
    for j in range(0,256,4):
        part=rows[j:j+4];ctx=TwinRead([s for _,s,_ in part]);all_ids=allowed[None,:,None].expand(len(part),-1,-1)
        x=ctx.run(all_ids);p=wordlaw(x.lp[:,:,0,0])[:,:,words];y=x.y[:,:,:,1,:3]
        weighted=(y[:,0]-y[:,1])*p.mean(1).unsqueeze(-1)
        own=(p[:,0]*y[:,0,:,0]-p[:,1]*y[:,1,:,0]).sum(1)
        parts.append(t.cat([weighted.sum(1),own[:,None]],1))
        if smoke:return
    exact=t.cat(parts);mc=t.tensor([float(z['1:matched.Y']) for z in test[:len(exact)]])
    d=exact[:,0]-mc
    res='exact %+.4f MC %+.4f exact-MC %+.4f SE_diff %.4f'%(exact[:,0].mean(),mc.mean(),d.mean(),d.std()/len(d)**.5)
    print('opener enumeration',len(exact),'x',len(allowed),res,'components + own',*[f'{k:+.4f}' for k in exact.mean(0)[1:]])
    assert res in txt('output.txt')

def run():
    weightcheck();saved=sites();smoke='smoke' in sys.argv
    print('stock m.load threads',t.get_num_threads(),'CPU',m.embed.device,'dtype',m.embed.dtype)
    primary(saved['main'],smoke);controls(saved,smoke);exact(saved['main'],smoke)
    receipt();weightcheck();status('SMOKE OK' if smoke else 'MODEL CHECK COMPLETE')
if __name__=='__main__':run()
