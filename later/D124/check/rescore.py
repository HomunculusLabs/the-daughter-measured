"""D124-v: terminal state from a stock forward hook. Re-score via separate unnormalized
slot/vocab bids, reallocate to characters and reconstruct all factorial contrasts.
No D124 computation imported."""
import sys
sys.dont_write_bytecode=True
from stock import torch as th,src,digest,expected,weights,load,ROOT,Path
from rebuild import prepare
from collections import Counter,defaultdict
import math, runpy, os, csv

panels=('main','sham','observed')
raw_source=src.with_name('20261225-burn-D76')
fit=runpy.run_path(str(raw_source/'predict.py'))['estimate']
class Tape:
    def __init__(self,m):self.m=m
    def __getattr__(self,k):return getattr(self.m,k)
    def _scores(self,h,name,num):
        z=self.m._scores(h,name,num)
        if name=='pointer':self.hidden=h;self.stock=z[:,-1]
        return z
    def run(self,texts):
        self.ids=th.tensor([self.m.encode(x) for x in texts])
        cache={}
        self.ref=type(self.m).forward(self,self.ids,cache)[:,-1].exp()
        self.copy=cache['copy'][:,-1]
        return self

def H(p):return (p*p).sum(-1)
def TV(a,b):return (a-b).abs().sum(-1)*.5
def normsum(y):return th.log(y.exp().sum(-1))
def check(err,key,a,b):
    x=float((a-b).abs().max());err[key]=max(err[key],x)
    assert x<1e-9,(key,x)

def rescore(m,texts,pairs,main,err,counts):
    tape=Tape(m).run(texts)
    ids=tape.ids; nr,L=ids.shape
    # Map unshifted K to a single slot-indexed matrix first; include the current slot.
    h=tape.hidden;W=m.W
    q=th.nn.functional.linear(h[:,-1],W['pointer.q'])
    k=th.nn.functional.linear(h,W['pointer.k'])
    k[:,:,:64]=k[:,:,:64].roll(1,1);k[:,0,:64]=0
    spot=W['position.2'][L-1,:L]
    def dot(a,b):return th.einsum('ni,nli->nl',a,b)/math.sqrt(128)
    s=dot(q[:,:64],k[:,:,:64]);t=dot(q[:,64:],k[:,:,64:]);z=s+t+spot
    v=th.nn.functional.linear(h[:,-1],m.unembed,W['bias'][L-1])
    check(err,'pointer_scores',z,tape.stock)
    slot,voc=z.exp(),v.exp()
    Zc,Zv=slot.sum(1),voc.sum(1);Z=Zc+Zv;g=Zc/Z
    C=Zc.log();V=Zv.log();cp=slot/Z[:,None];vp=voc/Z[:,None]
    check(err,'g_via_raw_sums',g,tape.copy.sum(1))
    check(err,'slot_vs_stock',cp,tape.copy)
    # Companion roundoff check only: same summation order as the worker.
    u=(q[:,None,:64]*k[:,:,:64]).sum(-1)/math.sqrt(128)
    w=(q[:,None,64:]*k[:,:,64:]).sum(-1)/math.sqrt(128)
    vv=h[:,-1]@m.unembed.T+W['bias'][L-1]
    worker_g=((u+w+spot).logsumexp(-1)-vv.logsumexp(-1)).sigmoid()
    check(err,'worker_order_gate_stock',worker_g,tape.copy.sum(1))
    # For the null, use post-score labels only, summing slots per character with bincount.
    mate=th.arange(nr).view(-1,2).flip(1).flatten()
    def deliver(keys):
        b=th.stack([th.bincount(row,weights=paid,minlength=len(m.vocab)) for row,paid in zip(keys,cp)])
        gate=cp.sum(1)
        check(err,'label_cash',b.sum(1),gate)
        return b+vp,b/gate[:,None],gate
    prob,chars,raw=deliver(ids);other,_,null=deliver(ids[mate])
    assert th.equal(raw,null)
    counts['label_null']+=nr;counts['main_exact']+=nr*main
    check(err,'merged_vs_stock',prob,tape.ref)
    check(err,'swapped_sum',other.sum(-1),1.)
    check(err,'logit',th.log(g/(1-g)),C-V)
    ga=(z+0.10).exp().sum(1); boosted=ga/(ga+Zv)
    assert (boosted>g).all()
    check(err,'positive',th.log(boosted/(1-boosted))-(C-V),0.10)
    # Each paired row's first two indices are its X-followers, even in the Y sham.
    places=th.tensor(pairs); rows=th.arange(nr)
    foc=places[:,0:2]
    hh={}
    def pairavg(x):return x.view(-1,2).mean(1)
    def register(name,x):
        a,b=x.view(-1,2).unbind(1)
        hh[name+'_a']=a;hh[name+'_v']=b;hh['d'+name]=a-b
    register('g',g);register('C',C);register('V',V);register('L',C-V)
    hh.update(minus_dV=-hh['dV'],abs_dg=hh['dg'].abs(),frac_up=(hh['dg']>0).double(),
              frac_abs_gt01=(hh['dg'].abs()>.01).double(),ctrl_g=pairavg(boosted-g))
    register('H',H(prob));register('peak',prob.max(1).values)
    register('copyH',H(chars));register('slotH',H(slot/Zc[:,None]));register('entropy',-(prob*prob.log()).sum(1))
    check(err,'H_mass_swap',TV(prob,other),(cp[rows,places[:,0]]-cp[rows,places[:,2]]).abs())
    hh['HL_at_v']=(H(other)-H(prob))[1::2]
    hh['HL_at_a']=(H(prob)-H(other))[0::2]
    hh['HL']=(hh['HL_at_v']+hh['HL_at_a'])/2
    hh['HS']=hh['dH']-hh['HL']
    hh.update(TV_labels=pairavg(TV(prob,other)),TV_full=TV(prob[::2],prob[1::2]),TV_scores=pairavg(TV(prob,other[mate])))
    register('recentP',prob[rows,ids[rows,foc[:,1]]])
    register('match_share',slot.gather(1,foc).sum(1)/Zc)
    if main:register('fit',th.tensor([fit(x) for x in texts]))
    # Patch multiplicatively in unnormalized bids, not by a fresh network pass.
    def gate(zc,zv):return zc/(zc+zv)
    for half,r in [('S',s),('T',t)]:
        new=slot*(r[mate]-r).exp(); newtot=new.sum(1)
        d=newtot.log()-C; gp=gate(newtot,Zv)-g
        narrow=slot.clone();narrow[rows[:,None],foc]=new[rows[:,None],foc]
        nt=narrow.sum(1);cost=nt.log()-C
        hh['C_'+half]=d[1::2];hh['C_rev_'+half]=d[::2]
        hh['g_'+half]=gp[1::2];hh['g_rev_'+half]=gp[::2]
        hh['C_abs_'+half]=d[1::2].abs();hh['C_sym_'+half]=(d[1::2]-d[::2])/2
        hh['Cm_'+half]=cost[1::2];hh['Cm_abs_'+half]=cost[1::2].abs();hh['gm_'+half]=(gate(nt,Zv)-g)[1::2]
    hh['C_interaction']=hh['dC']-(hh['C_S']+hh['C_T'])
    hh['T_abs_minus_S_abs']=hh['C_abs_T']-hh['C_abs_S']
    hh['g_both']=gate(Zc[::2],Zv[1::2])-g[1::2];hh['g_V_after']=hh['dg']-hh['g_both']
    for part,aa,bb in [('Q',q[mate],k),('K',q,k[mate])]:
        diff=normsum(dot(aa,bb)+spot)-C
        hh['C_sym_'+part]=(diff[1::2]-diff[::2])/2
    check(err,'query_key_sum',hh['C_sym_Q']+hh['C_sym_K'],hh['dC'])
    check(err,'half_sum',hh['C_sym_S']+hh['C_sym_T'],hh['dC'])
    # Sum over winners within template and arm before normalizing.
    a,b=[money.reshape(-1,2,2).sum(1) for money in (Zc,Zv)]
    for metric,cmb in [('C',a.log()),('g',a/(a+b))]:
        pool=(cmb[:,0]-cmb[:,1]).repeat_interleave(2)
        hh[metric+'_pool']=pool;hh[metric+'_curve']=hh['d'+metric]-pool
    return hh

def evaluate():
    th.set_default_dtype(th.float64);th.set_grad_enabled(False)
    print('D124-v weights pre',digest(weights),'torch',th.__version__,'nice',os.nice(0))
    assert digest(weights)==expected
    m=load(threads=1)
    assert th.get_num_threads()==1 and m.embed.dtype==th.float64 and m.embed.device.type=='cpu'
    print('CPU threads',th.get_num_threads(),'dtype',m.embed.dtype)
    chosen,inputs,table,counts=prepare()
    error=defaultdict(float);trace_err=defaultdict(float);results=[None]*len(table);bylen=defaultdict(list)
    for i,e in enumerate(chosen):bylen[len(e[1])].append(i)
    for L,ix in sorted(bylen.items()):
        for b in range(0,len(ix),8):
            keys=ix[b:b+8]
            original=Tape(m).run([chosen[j][1] for j in keys]).copy.sum(1).tolist()
            loc=[chosen[j][2] for j in keys for _ in range(4)]
            for r,panel in enumerate(panels):
                texts=[v for n in keys for v in inputs[n][panel]]
                vals=rescore(m,texts,loc,panel=='main',error,counts)
                values={key:x.tolist() for key,x in vals.items()}
                for k,n in enumerate(keys):
                    for side in (0,1):
                        at=n*6+r*2+side;tr=table[at]
                        d={col:a[k*2+side] for col,a in values.items()}
                        d['g_original']=original[k]
                        assert set(d)=={a for a in tuple(tr)[11:] if tr[a]!=''}
                        for col,x in d.items():
                            delta=abs(x-float(tr[col]));assert delta<1e-9,(col,x,tr[col],at)
                            trace_err[col]=max(trace_err[col],delta)
                        results[at]=d
    print('Stock/gates max abs residuals (limit 1e-9):',', '.join(k+'=%.3e'%v for k,v in error.items()))
    print('Label-only g bitwise identical: main',counts['main_exact'],'all',counts['label_null'])
    print('Trace matched in every row',len(results),'numeric outcome fields',len(trace_err),'nonblank values',sum(map(len,results)),'max abs error',max(trace_err.values()),max(trace_err,key=trace_err.get))
    assert counts['main_exact']==2048 and counts['label_null']==6144
    print('D124-v weights after evaluation',digest(weights)); assert digest(weights)==expected
    return chosen,inputs,results
