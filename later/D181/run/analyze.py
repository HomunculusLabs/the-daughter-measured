"""D181. Run as dispatcher/dpy analyze.py
from this run directory. All comparisons use the same intact cold next-draw law.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import hashlib, traceback, json, gzip, math, time, os
from datetime import datetime
from collections import defaultdict
import torch
import torch.nn.functional as F
HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd()
sys.path.insert(0, str(HERE.parents[1]/'tools'))
from common import load, WDIR, Daughter
from daughter import rms_norm

N,T,V,WB,SB = 1024,80,384,64,8
NB=N//WB
FIRST=181115001
TEMPS=(.85,.50)
ARMS=('off','native','bag','pos','lock','cue')
CUTS=('base','D','C','S')
WEIGHTS=Path(WDIR)/'model.safetensors'
SHA='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
PLAN='c1469d9b06eb658f6182758a452cad958a4a73f0394af344a46f503386610e42'
DT=torch.float64
EPS=1e-9
KMAX=T*V*(T+1)
B=3000
OUT=open('output.txt','w',buffering=1,encoding='utf8')
now=lambda:datetime.now().astimezone().isoformat(timespec='seconds')
start=time.monotonic()
elapsed=lambda:f'{time.monotonic()-start:.1f}s'
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
errs=defaultdict(float)

def log(*a,live=False):
    print(*a,file=OUT)
    if live: print(*a,flush=True)

def require(test,what):
    if not test: raise RuntimeError(what)

def check(name,diff,tol=EPS):
    delta=float(torch.as_tensor(diff).abs().max())
    require(math.isfinite(delta) and delta<tol,(name,delta,tol))
    errs[name]=max(errs[name],delta)

def signature(label):
    w,p,code=[sha(f) for f in (WEIGHTS,'PREREG.md',__file__)]
    log(label,now(),'weights sha256',w,'PREREG',p,'analyze',code,live=True)
    require(w==SHA and p==PLAN,'integrity')
    return code

def models(m):
    out={'base':m}
    for n,ks in [('D',('descriptors',)),('C',('bias',)),('S',('input.word','output.word'))]:
        w={k:v.clone() for k,v in m.W.items()}
        for k in ks: w[k].zero_()
        obj=Daughter(w,{'config':m.c,'vocab':m.vocab})
        require({k for k,t in m.W.items() if not torch.equal(t,obj.W[k])}==set(ks),'edit set')
        require(all(obj.W[k].data_ptr()!=v.data_ptr() for k,v in m.W.items()),'alias')
        require(all(not obj.W[k].count_nonzero() for k in ks),'zero')
        log('in-memory cut',n,*ks); out[n]=obj
    return out

# Cached writer, adapted from D115: the first half-key moves to the NEXT slot.
# RNG state is per seed, reset across temperatures. Save raw lp before the mask.
def write(m,temp,first):
    W=m.W; d=m.c['width']; half=d//2
    ids=torch.zeros(WB,T+1,dtype=torch.long)
    logs=torch.empty(WB,T,V,dtype=DT)
    rng=[torch.Generator().manual_seed(s) for s in range(first,first+WB)]
    K={}; values={}
    def read(u,key,pos,t):
        if t==0:
            K[key]=torch.zeros(WB,T+1,d,dtype=DT)
            if pos!=2: values[key]=torch.empty(WB,T,d,dtype=DT)
        k=F.linear(u,W[key+'.k']); q=F.linear(u,W[key+'.q'])
        K[key][:,t,half:]=k[:,half:]; K[key][:,t+1,:half]=k[:,:half]
        att=torch.bmm(q.unsqueeze(1),K[key][:,:t+1].transpose(1,2)).squeeze(1)/math.sqrt(d)
        att=att+W['position.'+str(pos)][t,:t+1]
        if pos==2: return att
        v=values[key]; v[:,t]=F.linear(u,W[key+'.v'])
        return F.linear(torch.bmm(att.softmax(-1)[:,None,:],v[:,:t+1]).squeeze(1),W[key+'.o'])
    for t in range(T):
        x=m.embed[ids[:,t]]
        for l in range(2):
            n=f'layers.{l}.'; u=rms_norm(x)
            x=x+(read(u,n+'heads.0',0,t)+read(u,n+'heads.1',1,t))
            x=x+F.linear(F.linear(rms_norm(x),W[n+'first']).relu(),W[n+'second'])
        u=rms_norm(x); logits=F.linear(u,m.unembed,W['bias'][t])
        both=torch.cat((logits,read(u,'pointer',2,t)),1).softmax(-1)
        p=both[:,:V].clone(); p.scatter_add_(1,ids[:,:t+1],both[:,V:])
        logs[:,t]=p.log(); p[:,1]=0
        q=(p.log()/temp).softmax(1)
        ids[:,t+1]=torch.cat([torch.multinomial(v,1,generator=g) for v,g in zip(q.unbind(),rng)])
    require(not (ids==1).any() and not ids[:,0].any(),'writer mask or prompt')
    return ids,logs

def cold(lp):
    t=lp/.50; t[...,1]=-torch.inf
    return t.softmax(-1)

def repeat_keys(x):
    counts=torch.zeros((*x.shape,V),dtype=torch.int32).scatter_(2,x[...,None],1).cumsum(1,dtype=torch.int32)
    idx=counts.flatten().nonzero().flatten()
    code=(idx%(T*V))*(T+1)+counts.flatten()[idx]
    return idx,code,counts

# Build the match BEFORE scoring deletions. Code = (zero-based step * V + id)*(T+1) + k.
# Half/pooled weights are common_min / own_mass; normalize only after accumulation.
def generate(m):
    panel={}; totals=torch.zeros(2,2,2,KMAX,dtype=DT) # half, temp, q/q^2, code
    for h,temp in enumerate(TEMPS):
        texts=[]
        for b in range(NB):
            first=FIRST+b*WB
            ids,lp=write(m,temp,first)
            if b==0:
                for i in range(2):
                    require(m.generate('~',T,temp,first+i)==m.decode(ids[i].tolist()),'generation replay')
                log(f'generate exact 2/2 h={temp:.2f} first={first}',live=True)
            panel[h,b]=(ids,lp)
            idx,key,_=repeat_keys(ids[:,:-1]); w=cold(lp).flatten()[idx]
            t=totals[2*b//NB,h]
            t[0].index_add_(0,key,w); t[1].index_add_(0,key,w.square())
            texts.extend([first+j,m.decode(row)] for j,row in enumerate(ids.tolist()))
        payload=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in texts).encode()
        dst=Path(('warm','cold')[h]+'.jsonl.gz'); dst.write_bytes(gzip.compress(payload,mtime=0))
        log('stored',dst,'rows',len(texts),'uncompressed sha256',hashlib.sha256(payload).hexdigest(),elapsed(),live=True)
    active=(totals[:,:,0].sum((0,1))>0).nonzero().flatten()
    compact=torch.full((KMAX,),-1,dtype=torch.long); compact[active]=torch.arange(len(active))
    tab=totals[:,:,:,active]; del totals
    return panel,tab,active,compact

def matching(m,tab,active):
    strata={}; factor={}; mass={}
    han=torch.tensor([len(c)==1 and '\u4e00'<=c<='\u9fff' for c in m.vocab])
    han_key=han[(active//(T+1))%V]
    log('MATCH (step,id,k>0) nonempty union',len(active),'Han mask ids',int(han.sum()))
    for name,bank,n in [('pool',tab.sum(0),N),('halfA',tab[0],N//2),('halfB',tab[1],N//2),('ess5',tab.sum(0),N),('han',tab.sum(0),N)]:
        q,qq=bank.unbind(1); target=q.amin(0)
        if name=='ess5': target[(q.square()/qq.clamp_min(1e-300)<5-1e-10).any(0)]=0
        if name=='han': target[~han_key]=0
        z=target.sum(); require(z>0,'no overlap '+name)
        factor[name]=target/q.clamp_min(1e-300); mass[name]=z
        check('matched_cell_mass',(factor[name]*q-target)/z)
        ov=float(z/(n*T)); strata[name]=(ov,int((target>0).sum()))
        log('MATCH',name,'pairs',n,'cells',strata[name][1],f'overlap={ov:.6f} overlap%={100*ov:.4f}',f'mean_k={float(target@(active%(T+1)).double()/z):.4f}',f'mean_step={float(target@(active//((T+1)*V)+1).double()/z):.4f}')
        if name in ('pool','halfA','halfB'): require(ov>=.10,'overlap below gate')
    return factor,mass,strata

# Independent check of all arms via production Daughter.forward: override only pointer
# logits, in log space, not by our main reader's direct operations on masses.
class Reference(Daughter):
    def _scores(self,x,name,index):
        a=super()._scores(x,name,index)
        if name!='pointer' or self.arm=='native': return a
        if self.arm=='off': return torch.full_like(a,-torch.inf)
        valid=a.isfinite(); total=a.logsumexp(-1,keepdim=True)
        if self.arm=='bag': score=torch.zeros_like(a)
        if self.arm=='pos': score=self.W['position.2'][:T,:T].expand_as(a)
        if self.arm=='lock': score=self.original.log()
        if self.arm=='cue':
            match=torch.zeros_like(valid)
            for t in range(1,T):
                match[:,t,1:t+1]=self.ids[:,t:t+1]==self.ids[:,:t]
            z=torch.full_like(a,-torch.inf)
            for group in [valid&match,valid&~match]:
                lse=a.masked_fill(~group,-torch.inf).logsumexp(-1,keepdim=True)
                z=torch.where(group,lse-group.double().sum(-1,keepdim=True).clamp_min(1).log(),z)
            return z
        return total+score.masked_fill(~valid,-torch.inf).log_softmax(-1)

def parts(m,x):
    W=m.W; z=m.embed[x]
    for l in range(m.c['layers']):
        pre=f'layers.{l}.'; u=rms_norm(z); add=0
        for j in range(m.c['heads']):
            n=pre+'heads.'+str(j)
            att=m._scores(u,n,j).softmax(-1)
            add=add+F.linear(att@F.linear(u,W[n+'.v']),W[n+'.o'])
        z=z+add
        z=z+F.linear(F.linear(rms_norm(z),W[pre+'first']).relu(),W[pre+'second'])
    u=rms_norm(z); vocab=(F.linear(u,m.unembed)+W['bias'][:T]).exp()
    slot=m._scores(u,'pointer',2).exp()
    return vocab,slot

def allocate(arm,raw,A,base_map,uniform,position,hit,other):
    if arm=='native': return raw
    if arm=='bag': return A*uniform
    if arm=='lock': return A*base_map
    if arm=='pos': return A*position
    if arm=='cue':
        def group(mask): return mask*((raw*mask).sum(-1,True)/mask.sum(-1,True).clamp_min(1))
        return group(hit)+group(other)
    raise ValueError(arm)

def winners(costs):
    m=[]; w=[]
    for i,u in enumerate(costs):
        competitor=torch.maximum(costs[(i+1)%3],costs[(i+2)%3])
        m.append(u-competitor.clamp_min(0))
        w.append((u>0)&(u-competitor>EPS))
    return w,m

KEYS='mass hD hC hS mD mC mS wD wC wS none tie CD DC CtoNativeD nativeCtoD target norm R frac copied gate hit'.split()
MATCHES=('pool','halfA','halfB','ess5','han','hit','miss')
# Additional columns: frac = intact conditional slot mass on this candidate;
# copied = intact joint copy probability of candidate, gate = any copy;
# hit = any earlier occurrence of the current cue followed by that candidate.

def score(models,x,lp,h,b,idslot,wt,verify):
    B0=len(x); valid=torch.ones(T,T,dtype=torch.bool).tril()
    uniform=valid.double()/torch.arange(1,T+1,dtype=DT)[:,None]
    position=models['base'].W['position.2'][:T,:T].masked_fill(~valid,-torch.inf).softmax(-1)
    prior=F.pad(x[:,:-1],(1,0),value=-1)
    hit=(x[:,:,None]==prior[:,None,:])&valid; other=valid&~hit
    label=x[:,None,:].expand(-1,T,-1)
    def collapse(a): return a.new_zeros(B0,T,V).scatter_add_(2,label,a)
    exact=collapse(hit.int())>0
    q=cold(lp); check('q_mass',q.sum(-1)-1); require(not q[...,1].any(),'mask')
    idx,counts=idslot
    p={k:parts(m,x) for k,m in models.items()}
    require(torch.equal(p['base'][1],p['C'][1]),'bias changed raw scores')
    vm={k:z[0].sum(-1,True) for k,z in p.items()}; amt={k:z[1].sum(-1,True) for k,z in p.items()}
    base_map=p['base'][1]/amt['base']
    penalty={k:(amt[k]/vm[k]).log1p() for k in CUTS}
    if verify:
        cache={}; models['base'].forward(x,cache)
        # Reverse slots within each id, independently per causal row.
        key=label.masked_fill(~valid,V)
        left=key.argsort(dim=-1,stable=True); right=T-1-key.flip(-1).argsort(dim=-1,stable=True)
        perm=torch.empty_like(left).scatter_(2,left,right)
        require(torch.equal(key,key.gather(2,perm)),'id permutation')
        moved=0
        for k,(_,a) in p.items():
            reordered=a.gather(2,perm)
            moved+=int((reordered!=a).sum())
            check('same_id_permuted', (collapse(reordered)-collapse(a))/amt[k])
        require(moved>0,'no swap')
        log('equal-id reversed, changed raw slots across readers',moved,'history',h,'sample pages',B0)
    qflat=q.flatten()
    wt[:,B0+5]=wt[:,B0]*exact.flatten()[idx]
    wt[:,B0+6]=wt[:,B0]-wt[:,B0+5]
    # Unnormalised weighted rows; normalize at aggregation, never per step within a subset.
    sum_seed=[]; sum_match=[]; prompts=[]
    for arm in ARMS:
        logs={}; extra={}; den={}
        for k,(v,a) in p.items():
            if arm=='off':
                logs[k]=v.log()-vm[k].log(); extra[k]=torch.zeros_like(v); den[k]=torch.zeros_like(vm[k])
                if k=='base': frac=joint=torch.zeros_like(v); gate=torch.zeros_like(vm[k])
            else:
                slots=allocate(arm,a,amt[k],base_map,uniform,position,hit,other)
                A=slots.sum(-1,True); c=collapse(slots)
                check('slot_total_relative',A/amt[k]-1)
                check('copy_gate',A/(vm[k]+A)-amt[k]/(vm[k]+amt[k]))
                check('forbidden_slot',slots.triu(1))
                require(torch.equal(c>0,counts>0),'copy support')
                if arm=='bag': check('bag_share',c/A-counts/torch.arange(1,T+1,dtype=DT)[None,:,None])
                if arm=='cue': check('kept_cue_mass',((slots-a)*hit).sum(-1,True)/amt[k])
                logs[k]=(v+c).log()-(vm[k]+A).log()
                extra[k]=(c/v).log1p(); den[k]=(A/vm[k]).log1p()
                if k=='base': frac=c/A; joint=c/(vm[k]+A); gate=A/(vm[k]+A)
            check('raw_mass',logs[k].exp().sum(-1)-1)
            if verify:
                m=models[k]; r=Reference(m.W,{'config':m.c,'vocab':m.vocab})
                r.ids=x; r.arm=arm; r.original=cache['copy']
                ref=m.forward(x) if arm=='native' else r.forward(x)
                check('reference_'+arm+'_'+k,logs[k]-ref)
        costs=[logs['base']-logs[k] for k in 'DCS']
        w,margin=winners(costs); D,C,S=w
        if arm=='off': off=costs; offD,offC=D,C
        if arm=='native':
            check('writer_raw_native',lp-logs['base']); check('q_native',cold(logs['base'])-q)
            nativeC,nativeD,native_hC=C,D,costs[1]
        if arm=='lock': check('lock_C',costs[1]-native_hC)
        target=extra['base']-extra['C']; norm=den['C']-den['base']
        R=off[1]-costs[1]
        check('C_target_plus_norm',target+norm+R)
        check('first_target',target*(counts==0))
        if arm!='off':
            check('C_norm_invariant',norm-penalty['C']+penalty['base'])
            if arm=='native': first_h=[u*(counts==0) for u in costs]
            else:
                for c0,c1 in zip(first_h,costs): check('first_all_costs_unchanged',c0-c1*(counts==0))

        none=(costs[0]<=0)&(costs[1]<=0)&(costs[2]<=0); tie=~(D|C|S|none)
        # Off's direct-to-native columns equal native CD,DC (filled after loop).
        aCD,bCD=(C&nativeD,nativeC&D) if arm!='off' else (tie&none,tie&none)
        fields=[torch.ones_like(q),*costs,*margin,*w,none,tie,offC&D,offD&C,aCD,bCD,target,norm.expand_as(q),R,frac,joint,gate.expand_as(q),exact]
        require(len(fields)==len(KEYS),'field count')
        vals=torch.stack(fields).flatten(1)
        weighted=vals*qflat
        full=weighted.reshape(len(KEYS),B0,-1).sum(-1).T
        prompts.append(weighted.reshape(len(KEYS),B0,T,V)[:,:,0].sum(-1).T)
        rep=weighted.index_select(1,idx)
        sums=rep@wt
        sum_seed.append(full); sum_match.append(sums)
        del vals,weighted,rep,fields
    allrows=torch.stack(sum_seed,dim=1); otherrows=torch.stack(sum_match)
    for a in (allrows.transpose(0,1),otherrows.transpose(1,2)):
        a[0,:,KEYS.index('CtoNativeD')]=a[1,:,KEYS.index('CD')]
        a[0,:,KEYS.index('nativeCtoD')]=a[1,:,KEYS.index('DC')]
    return allrows,otherrows,torch.stack(prompts,1)

def collect(ms,panel,tab,active,compact):
    factor,mass,strata=matching(ms['base'],tab,active)
    whole=torch.zeros(2,N,len(ARMS),len(KEYS),dtype=DT); repeats=torch.zeros_like(whole)
    matched={k:torch.zeros_like(whole[:,0]) for k in MATCHES}
    blocks=torch.zeros_like(whole[:,:NB]); rec=torch.zeros_like(tab[:,:,0])
    firststep=None; ov=[]
    for b in range(NB):
        half=2*b//NB
        # Independent re-match in this block (not a confidence interval for pooled matching).
        block=torch.zeros(2,len(active),dtype=DT)
        for h in (0,1):
            ids,lp=panel[h,b]; ix,code,_=repeat_keys(ids[:,:-1]); ci=compact[code]
            require(int(ci.min())>=0,'compact key')
            block[h].index_add_(0,ci,cold(lp).flatten()[ix])
        common=block.amin(0); amount=common.sum(); blockfactor=common/block.clamp_min(1e-300)
        require(amount>0,'empty match')
        ov.append(float(amount/(T*WB)))
        check('block_cell_match',(blockfactor*block-common)/amount)
        for h in (0,1):
            pages,lp=panel.pop((h,b))
            for j in range(0,WB,SB):
                x=pages[j:j+SB,:-1]; raw=lp[j:j+SB]; loc=slice(b*WB+j,b*WB+j+SB)
                idx,key,counts=repeat_keys(x); cols=compact[key]
                require(torch.equal(active[cols],key),'bad code')
                wt=torch.zeros(len(idx),SB+len(MATCHES)+1,dtype=DT)
                wt[:,:SB]=F.one_hot(idx//(T*V),num_classes=SB)
                for z,n in enumerate(MATCHES[:5]):
                    if (n=='halfA' and half==1) or (n=='halfB' and half==0): continue
                    wt[:,SB+z]=factor[n][h,cols]
                wt[:,-1]=blockfactor[h,cols]
                rec[half,h].index_add_(0,cols,cold(raw).flatten()[idx])
                a,s,prompts=score(ms,x,raw,h,b,(idx,counts),wt,b==j==0)
                if firststep is None: firststep=prompts[0].clone()
                check('identical_prompt',prompts-firststep)
                whole[h,loc]=a/T; repeats[h,loc]=s[:,:,:SB].permute(2,0,1)/T
                for z,n in enumerate(MATCHES):
                    matched[n][h]+=s[:,:,SB+z]/mass[n if n in mass else 'pool']
                blocks[h,b]+=s[:,:,-1]/amount
        log('block',b+1,'of',NB,'overlap',f'{ov[-1]:.6f}',elapsed(),live=True)
    check('cell_reconstruction',(rec-tab[:,:,0])/(N*T))
    check('repeat_reconstruction',repeats.mean(1)[:,:,0]-tab[:,:,0].sum((0,2))[:,None]/(N*T))
    check('hit_miss_reconstruction',matched['hit']+matched['miss']-matched['pool'])
    log('BLOCK overlap mean min max',*(f'{v:.6f}' for v in (sum(ov)/NB,min(ov),max(ov))))
    for n,z in [('full',whole),('block',blocks),('repeats',repeats),('firsts',whole-repeats),*matched.items()]:
        require(z.isfinite().all(),'finite '+n)
        if n not in ('hit','miss','repeats','firsts'): check('unit_aggregate_mass',z[...,0]-1)
        check('decision_partition',z[...,7:12].sum(-1)-z[...,0])
        check('rescue_against_off',z[...,0:1,2]-z[...,2]-z[...,KEYS.index('R')])
        check('aggregate_split',z[...,KEYS.index('R')]+z[...,KEYS.index('norm')]+z[...,KEYS.index('target')])
    return dict(full=whole,repeat=repeats,block=blocks,matched=matched,strata=strata,block_overlap=ov)

PERCENT=set('wD wC wS none tie CD DC CtoNativeD nativeCtoD'.split())

def bootstrap(z,seed):
    n=z.size(1); gen=torch.Generator().manual_seed(seed)
    idx=torch.randint(n,(B,n),generator=gen)+torch.arange(B)[:,None]*n
    w=torch.bincount(idx.flatten(),minlength=B*n).reshape(B,n).double()/n
    z1=z.transpose(0,1)
    out=(w@z1.reshape(n,-1)).reshape(B,*z1.shape[1:]).transpose(0,1)
    return torch.cat((z.mean(1,keepdim=True),out),dim=1)

def metrics(z):
    # shape [history,sample,arm,metric]. Participants in hit/miss are contributions.
    d={}
    for i,a in enumerate(ARMS):
        x={k:z[:,:,i,j]*(100 if k in PERCENT else 1) for j,k in enumerate(KEYS)}
        x['hDC']=x['hD']-x['hC']; x['hDS']=x['hD']-x['hS']
        x['wDC']=x['wD']-x['wC']; x['dC']=-x['R']
        for k in ('hD','hS','wD','wC','wS','mD','mC','mS'):
            x['d'+k]=x[k]-z[:,:,0,KEYS.index(k)]*(100 if k in PERCENT else 1)
        d[a]={k:torch.cat((v,(v[1]-v[0])[None,:]),0) for k,v in x.items()}
    return d

def conf(v):
    if len(v)==1: return (float(v[0]),)*3
    require(len(v)==B+1 and v.isfinite().all(),'bootstrap')
    q=torch.quantile(v[1:],v.new_tensor([.025,.975]))
    return float(v[0]),float(q[0]),float(q[1])

def ci(v):
    x,lo,hi=conf(v)
    return f'{x:+.4f} [{lo:+.4f}, {hi:+.4f}]' if len(v)>1 else f'{x:+.4f}'

def fmt_fields(obj,which,keys):
    return ' '.join(f'{k}={float(obj[k][which,0]):+.4f}' for k in keys.split())

def contrast(d):
    e={a:d[a]['R'][2] for a in ARMS}; n=e['native']; g=e['bag']; q=e['cue']
    z={'E_native':n,'E_bag':g,'E_pos':e['pos'],'E_cue':q,'native_minus_0.10':n-.1,
       'native_minus_bag':n-g,'native_minus_pos':n-e['pos'],'half_native_minus_bag':n/2-g,
       'half_native_minus_pos':n/2-e['pos'],'cue_minus_bag':q-g,'native_minus_cue':n-q,
       'cue_minus_midpoint':q-(n+g)/2}
    for i,label in enumerate(('warm','cold','H')):
        for a in ('bag','pos','lock','cue'):
            for k in ('R','CD','wD','hD','hS','mD','mC','mS'):
                z[f'{label}_{k}_native_minus_{a}']=d['native'][k][i]-d[a][k][i]
    return z

def report_table(name,d,detail=False):
    log('\nPANEL',name)
    for a in ARMS:
        for i,row in enumerate(('warm','cold','H')):
            x=d[a]
            log(name,a,row,fmt_fields(x,i,'mass hD hC hS mD mC mS wD wC wS none tie hDC hDS wDC CD DC CtoNativeD nativeCtoD target norm dC R frac copied gate hit'))
            if detail: log('vs_off',name,a,row,fmt_fields(x,i,'dhD dC dhS dmD dmC dmS dwD dwC dwS'))
        if detail and d[a]['R'].size(1)>1:
            log('CI',name,a,'H',' '.join(f'{k}={ci(x[k][2])}' for k in 'R dC target norm CD DC dwD hD hC hS mD mC mS'.split()))
            log('CI',name,a,'levels',' '.join(f'{row}_{k}={ci(x[k][i])}' for i,row in enumerate(('warm','cold')) for k in ('R','CD')))
    r=contrast(d)
    arc=list(r) if detail else list(r)[:12]+['cold_CD_native_minus_lock']
    for j in range(0,len(arc),4): log('CONTRAST',name,' '.join(f'{k}={ci(r[k])}' for k in arc[j:j+4]))
    n=conf(r['E_native'])[0]; adv=conf(r['native_minus_bag'])[0]
    if name not in ('hit','miss','first'):
        if n>.10:
            log('E retention %',name,' '.join(f'{a}={100*float(d[a]["R"][2,0])/n:.2f}' for a in ARMS[2:]))
        else: log('E retention withheld, native <=0.10',name)
        if adv>.05: log('cue share of native-bag E gap %',name,f'{100*float(r["cue_minus_bag"][0])/adv:.2f}')

def report(data):
    log('\nAll outcomes expected under intact native cold q; NO reweighting after deletion or retargeting.')
    log('H=cold-warm, dC=hC(arm)-hC(off)=target+norm; R=-dC, E=H(R). h=mean raw cost in nats, m=signed margin vs strongest rival or zero. hDC=D-C. w,none,tie,CD,DC,CtoNativeD,nativeCtoD in % or pp, gross not net; CD/DC compare off to arm; last two compare arm C to native D and native C to arm D.')
    log('frac=intact conditional share of slots on candidate, copied=intact joint copy mass on candidate, gate=intact total copy probability; hit=target follows earlier same cue. hit/miss panels ADD to pool, not conditional means.')
    log('Full and block marginal 95% percentile intervals;',B,'resamples, paired across histories, arms and metrics. Full unit seed; block unit',WB,'matched pairs of seeds,',NB,'blocks. Pooled match and other cuts are descriptive.')
    log('Design SD 0.60 nat / 20 pp, 80% power two-sided MDE',f'{(1.96+.84)*.60/math.sqrt(N):.4f}','nat',f'{(1.96+.84)*20/math.sqrt(N):.4f}','pp')
    for panel in ('full','block'):
        d=metrics(data[panel]); r=contrast(d)
        for k in ('E_native','native_minus_bag','native_minus_pos','half_native_minus_bag','half_native_minus_pos','cue_minus_midpoint','cold_CD_native_minus_lock'):
            z=r[k]; sd=float(z.std()); log('precision',panel,k,f'paired_SD={sd:.4f} SE={sd/math.sqrt(len(z)):.4f}')
    rep=data['repeat'].mean(1,keepdim=True); new=(data['full']-data['repeat']).mean(1,keepdim=True)
    log('Repeat q fraction warm cold',*(f'{float(t):.6f}' for t in rep[:,0,0,0]),'percent',*(f'{100*float(t):.4f}' for t in rep[:,0,0,0]))
    cases={'full':bootstrap(data['full'],18127),'pool':data['matched']['pool'][:,None],'block':bootstrap(data['block'],18128),
           'repeat':rep/rep[:,:,:,:1],'first':new/new[:,:,:,:1]}
    cases.update({n:v[:,None] for n,v in data['matched'].items() if n!='pool'})
    results={k:metrics(v) for k,v in cases.items()}
    for key,d in results.items(): report_table(key,d,key in ('full','pool','block'))
    for i,label in enumerate(('warm','cold','H')):
        gap=lambda name:results[name]['native']['R'][i,0]-results[name]['bag']['R'][i,0]
        check('cue_contributions',gap('hit')+gap('miss')-gap('pool'))
        log('NATIVE minus BAG rescue contributions',label,' '.join(f'{k}={float(gap(k)):+.4f}' for k in ('hit','miss','pool')))
    for name in ('full','pool','block'):
        d=results[name]
        for a in ARMS[1:]:
            log('KEY',name,a,' '.join(f'{k}(warm,cold,H)='+','.join(f'{v:.4f}' for v in d[a][k][:,0].tolist()) for k in ('R','dC','target','norm','CD','DC','wD','hDC')))
    f=results['full']['native']; c=contrast(results['full']); matches=('pool','halfA','halfB')
    p1=abs(float(f['dC'][2,0])+.3899)<=.08 and abs(float(f['target'][2,0])+.5008)<=.08 and conf(f['dC'][2])[2]<-.20
    log('\nP1 anchor','H(dC)',ci(f['dC'][2]),'H(target)',ci(f['target'][2]),'H(norm)',ci(f['norm'][2]),'within 0.08 and upper < -0.20:',p1)
    p2=[]; p4=[]; p5=[]; p3={}
    for name in matches:
        d=results[name]; g=contrast(d)
        p2.append(bool((d['bag']['R'][:2,0]>.10).all()))
        p4.append(float(g['native_minus_bag'][0])>.05 and float(g['cue_minus_midpoint'][0])>0)
        p5.append(float(g['cold_CD_native_minus_lock'][0])>3)
        log('VOTE',name,'P2 bag R warm cold',ci(d['bag']['R'][0]),ci(d['bag']['R'][1]),'>0.10',p2[-1],'P4 native-bag',ci(g['native_minus_bag']),'>0.05 cue-midpoint',ci(g['cue_minus_midpoint']),'>0',p4[-1],'P5 cold F native-lock',ci(g['cold_CD_native_minus_lock']),'>3',p5[-1])
    for a in ('bag','pos'):
        key='half_native_minus_'+a
        def decide(mat,under,over):
            if not mat: return 'native small or unresolved'
            return 'under half' if under else ('over half' if over else 'mixed')
        full=decide(conf(c['native_minus_0.10'])[1]>0,conf(c[key])[1]>0,conf(c[key])[2]<0)
        values=[contrast(results[m]) for m in matches]
        matched=decide(all(float(v['native_minus_0.10'][0])>0 for v in values),all(float(v[key][0])>0 for v in values),all(float(v[key][0])<0 for v in values))
        p3[a]=full==matched=='under half'
        log('P3',a,'full native E-0.10',ci(c['native_minus_0.10']),key,ci(c[key]),full,'; matched pool and halves',*(ci(v[key]) for v in values),matched,p3[a])
    votes=[p1,all(p2),all(p3.values()),all(p4),all(p5)]
    label='SUPPORTED' if all(votes) else ('PARTIALLY SUPPORTED' if any(votes) else 'REFUTED')
    log('VERDICT',label,f'{sum(votes)}/{len(votes)}',*(f'P{i+1}={v}' for i,v in enumerate(votes)),live=True)

@torch.inference_mode()
def main():
    code=signature('start')
    log('D181 | D115 follow-up | daughter-eim1 | N',N,'paired seeds',FIRST,'through',FIRST+N-1,'warm 0.85 cold 0.50; ~ plus',T,'draws; total prefixes',2*N*T,'; q=0.50 native mask id 1; vocabulary',V,'; tie tolerance 1e-9')
    ref=HERE.parent/'20261227-burn-D115'/'output.txt'
    if ref.exists():
        line=next(r for r in ref.read_text().splitlines() if r.startswith('G1 READER effect on H '))
        require('dhC=-0.3899' in line and 'Cnum=-0.5008' in line and 'Cnorm=+0.1109' in line,'prior target mismatch')
        log('PRIOR ONLY D115 sha256',sha(ref),line)
    log('source sha256',sha(Path(WDIR).parents[1]/'daughter.py'),'common.py',sha(HERE.parents[1]/'tools/common.py'),'config',sha(Path(WDIR)/'config.json'))
    m=load(threads=1)
    log('Torch',torch.__version__,'device',m.embed.device,'dtype',m.embed.dtype,'threads',torch.get_num_threads(),'nice',os.nice(0))
    require(torch.get_num_threads()==1 and os.nice(0)>=15 and m.embed.device.type=='cpu' and m.embed.dtype==DT,'job settings')
    require(len(m.vocab)==V and m.id['~']==0 and m.id['＊']==1 and m.c['period']>=T,'config')
    ms=models(m)
    panel,tab,active,compact=generate(m)
    data=collect(ms,panel,tab,active,compact)
    torch.save(dict(data=data,keys=KEYS,arms=ARMS,seed=FIRST,T=T,N=N,block=WB,temps=TEMPS,code=code,plan=PLAN),'panel.pt')
    log('panel.pt sha256',sha('panel.pt'),'fields',' '.join(KEYS),'arms',*ARMS)
    report(data)
    poem=m.generate('~',T,.85,20261227); Path('poem.txt').write_text(poem+'\n',encoding='utf8')
    log('separate ritual poem seed 20261227 stock',json.dumps(poem,ensure_ascii=False))
    fresh=load(threads=1); require(all(torch.equal(t,fresh.W[k]) for k,t in m.W.items()),'stock tensors changed')
    log('unchanged in memory vs reload',len(m.W),'tensors')
    for k,e in sorted(errs.items()): log('CHECK max error',k,f'{e:.8g}')
    log('reference max abs log error across arms and readers',f'{max(v for k,v in errs.items() if k.startswith("reference_")):.8g}')
    require(signature('end')==code,'code changed')
    log('ALL GATES PASS',elapsed(),live=True)

if __name__=='__main__':
    try: main()
    except BaseException:
        traceback.print_exc(file=OUT); log('STOPPED',now(),'weights',sha(WEIGHTS),'prereg',sha('PREREG.md'),live=True); raise
