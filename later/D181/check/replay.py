"""Fresh D181 assessment from saved text. Run from D181-v using the campaign dpy.
No imports or execution of the D181 worker. Save aggregates only, not model parameters.
"""
import sys
sys.dont_write_bytecode=True
import os, gzip, hashlib, json, math, time
from pathlib import Path
from collections import defaultdict
import torch as t
cwd=Path.cwd()
assert cwd==Path(__file__).resolve().parent and cwd.name=='20261227-burn-D181-v'
sys.path.insert(0,str(cwd.parents[1]/'tools'))
from common import load, WDIR, Daughter
parent=cwd.with_name('20261227-burn-D181')
start=time.monotonic()
out=open('output.txt','w',encoding='utf8',buffering=1)
def say(*args):
    print(*args,file=out)
    print(*args,flush=True)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
weight=Path(WDIR)/'model.safetensors'
prec=t.float64
N,L,V,chunk,block,startseed=1024,80,384,16,64,181115001
nb=N//block
arm_names=('off','native','bag','pos','lock','cue')
fields='mass hD hC hS mD mC mS wD wC wS none tie CD DC CtoNativeD nativeCtoD target norm R frac copied gate hit'.split()
temperatures=(0.85,0.50)
stat=defaultdict(float)

def close(what,a,b=0.,tol=1e-10):
    mx=(a-b).abs().max().item()
    assert math.isfinite(mx) and mx < tol,(what,mx)
    stat[what]=max(mx,stat[what])

def ledger():
    return {p.name:sha(p) for p in sorted(parent.iterdir()) if p.is_file()}

def chronology():
    dig=ledger()
    txt=(parent/'output.txt').read_text().splitlines()
    mine=sha(cwd/'PREREG.md')
    assert mine=='5b7f3959f921107dece35058fadb1d4889dd456223e2368f392914c7c936256e'
    say('D181-v',mine,'replay',sha(cwd/'replay.py'))
    assert sha(weight)==expected and txt[-1].startswith('ALL GATES PASS')
    say('Before: weights SHA256',expected)
    for f,h in dig.items(): say('Original',f,h,'mtime_ns',(parent/f).stat().st_mtime_ns)
    assert (parent/'PREREG.md').stat().st_mtime_ns < (parent/'analyze.py').stat().st_mtime_ns < (parent/'output.txt').stat().st_mtime_ns < (parent/'brief.md').stat().st_mtime_ns
    for row in (txt[0],txt[-2]):
        assert all(q in row for q in (dig['PREREG.md'],dig['analyze.py'],expected))
        say('Signed original record:',row)
    for fn in (Path(WDIR).parents[1]/'daughter.py', Path(WDIR)/'config.json', cwd.parents[1]/'tools/common.py'):
        assert sha(fn) in txt[3]; say('Source',fn.name,sha(fn))
    prior=cwd.with_name('20261227-burn-D115')/'output.txt'
    head,*rest=prior.read_text().splitlines()
    reference,=[v for v in rest if v.startswith('G1 READER effect on H ')]
    assert txt[2].endswith(reference) and sha(prior) in txt[2]
    assert 'dhC=-0.3899' in reference and 'Cnum=-0.5008' in reference and 'Cnorm=+0.1109' in reference
    say('D115 anchor line and digest exact:',head,txt[2]); return dig

class Trace(Daughter):
    # Use production's actual forward graph. Intercept its final projection input,
    # NOT its activations in hidden layers. Conditional slot probabilities and
    # normalized vocab are combined using the joint copy probabilities from cache.
    def _scores(self,x,name,index):
        raw=super()._scores(x,name,index)
        if name=='pointer':
            self.slots=raw
            self.vlog=x@self.unembed.T + self.W['bias'][:x.shape[1]]
        return raw

def readers(m):
    # Implement cuts at the effective embedding / unembedding level.
    res=[]
    for mode in ['intact','D','C','S']:
        model=Trace({k:w.clone() for k,w in m.W.items()},{'config':m.c,'vocab':m.vocab})
        if mode=='C': model.W['bias']=t.zeros_like(m.W['bias'])
        if mode in ('D','S'):
            def table(side):
                return (m.W[side+'.word'] if mode=='D' else (m.W[side+'.meaning']@m.W['descriptors'])).T
            model.embed=table('input'); model.unembed=table('output')
        res.append(model)
    for k in ('embed','unembed'):
        close(k+'_additive',getattr(res[1],k)+getattr(res[3],k),getattr(m,k))
    return res

def qlaw(lp,temperature):
    z=lp/temperature; z[...,1]=-t.inf
    return t.softmax(z,-1)

def sample(m):
    pages=[]
    for temp,name in zip(temperatures,('warm','cold')):
        raw=gzip.decompress((parent/(name+'.jsonl.gz')).read_bytes())
        digest=hashlib.sha256(raw).hexdigest()
        assert digest in (parent/'output.txt').read_text()
        rows=[json.loads(s) for s in raw.splitlines()]
        assert len(rows)==N
        ids=[]
        for i,(seed,line) in enumerate(rows):
            tokens=[m.id[ch] for ch in line]
            assert seed==startseed+i and tokens[0]==0 and 1 not in tokens and len(tokens)==L+1
            if i in (0,1,N//2,N-1): assert m.generate('~',L,temp,seed)==line
            ids.append(tokens)
        pages.append(t.tensor(ids))
        say(name,f'{temp:.2f}',N,'pages',startseed,'through',startseed+N-1,'stock generate exact at offsets',0,1,N//2,N-1,'uncompressed sha256',digest)
    ritual=m.generate('~',L,.85,20261227)
    assert ritual+'\n'==(parent/'poem.txt').read_text() and json.dumps(ritual,ensure_ascii=False) in (parent/'output.txt').read_text()
    say('Ritual poem 20261227 reproduced',json.dumps(ritual,ensure_ascii=False))
    return t.stack(pages)

step=t.arange(L)
causal=(step[None,:]<=step[:,None])
def repeat_info(x):
    # code order: character, exact count minus one, time. Count via causal incidence matrix.
    encoded=t.nn.functional.one_hot(x,V).double()
    count=causal.double()@encoded
    pg,tm,y=t.where(count>0)
    cell=((y*L+count[pg,tm,y].long()-1)*L+tm)
    return (pg,tm,y),cell,count,encoded

def firstpass(m,pages):
    # Each prefix gets the native masked cold law. Check every draw at its actual
    # writing temperature, not only the text checksum or a top-choice replay.
    seen={}; union=t.zeros(V*L*L,dtype=t.bool); draws=0
    for h,temp in enumerate(temperatures):
        for i in range(0,N,chunk):
            ids=pages[h,i:i+chunk]; x=ids[:,:-1]; logp=m.forward(x)
            p=qlaw(logp,temp)
            for offset,dist in enumerate(p):
                g=t.Generator().manual_seed(startseed+i+offset)
                char_ids=t.cat([t.multinomial(row,1,generator=g) for row in dist])
                assert t.equal(char_ids,ids[offset,1:]),('replay',h,i+offset)
                draws+=len(char_ids)
            idx,key,_,_=repeat_info(x)
            union[key]=True
            seen[h,i]=key,qlaw(logp,.50)[idx].clone()
        say('Forward + per-seed RNG replay cumulative',draws,'elapsed',round(time.monotonic()-start,2))
    active=t.where(union)[0]; compact=union.long().cumsum(0)-1
    hist=t.zeros((2,nb,len(active)),dtype=prec); sumsq=t.zeros((2,len(active)),dtype=prec)
    for (h,i),(key,prob) in seen.items():
        j=compact[key]
        hist[h,i//block]+=t.bincount(j,prob,minlength=len(active))
        sumsq[h]+=t.bincount(j,prob*prob,minlength=len(active))
    del seen
    assert draws==N*L*len(temperatures)
    say('PASS replay',draws,'draws, union cells',len(active),'fixed q=0.50 mask id 1, 80 steps')
    total=hist.sum(1); ess=(total**2)/sumsq.masked_fill(sumsq==0,1.)
    han=t.tensor([len(ch)==1 and 0x4e00<=ord(ch)<=0x9fff for ch in m.vocab])
    isHan=han[active//(L*L)]
    keep=(ess>=5-1e-10).all(0)
    say('Kish boundary cells within 1e-10 of 5 included (minimum of two)',int(((ess.amin(0)-5).abs()<=1e-10).sum()),'Han IDs',int(han.sum()))
    w={}; strata={}; overlap=[]
    def add(key,mass,n,include=True):
        # assign each observation q * w, with common MATCH weights summing to 1
        shared=t.minimum(mass[0],mass[1])*include
        frac=shared.sum()/(n*L); common=shared/shared.sum()
        w[key]=common/mass.masked_fill(mass==0,1.)
        close('mass_per_cell',mass*w[key],common)
        if isinstance(key,int): overlap.append(float(frac))
        else:
            strata[key]=float(frac),int((shared>0).sum())
            say('MATCH',key,'pairs',n,'cells',strata[key][1],f'overlap%={frac*100:.4f}',f'mean_step={(common@(active%L+1).double()):.4f}',f'mean_k={(common@((active//L)%L+1).double()):.4f}')
            if key in ['pool','halfA','halfB']: assert frac>=.10
    add('pool',total,N); add('ess5',total,N,keep); add('han',total,N,isHan)
    add('halfA',hist[:,:nb//2].sum(1),N//2); add('halfB',hist[:,nb//2:].sum(1),N//2)
    for b in range(nb): add(b,hist[:,b],block)
    return compact,w,strata,overlap

def distributions(ms,x,encoded,count):
    # Compute each raw reader through production; use a mixture of normalized
    # vocab-only and pointer-only probabilities, not raw mass addition.
    B=len(x)
    same=t.zeros((B,L,L),dtype=t.bool)
    same[:,:,1:]=x.unsqueeze(2).eq(x[:,:-1].unsqueeze(1))
    same &= causal
    has=(same.double()@encoded)>0
    other=(~same)&causal
    def uniform(mask):
        return mask.double()/mask.sum(-1,keepdim=True).clamp(min=1)
    bag=count/(step[None,:,None]+1)
    pos=ms[0].W['position.2'][:L,:L].masked_fill(~causal,-t.inf).softmax(-1)@encoded
    stripe=uniform(same)@encoded; rest=uniform(other)@encoded
    raw=[]; gates=[]; conditional=[]; vlist=[]; native=[]; grouped=[]
    for j,reader in enumerate(ms):
        cache={}; native.append(reader.forward(x,cache))
        assert t.equal(reader.slots.isfinite(),causal.expand(B,-1,-1))
        cond=reader.slots.softmax(-1); gate=cache['copy'].sum(-1,keepdim=True)
        close('stock_slot_mass',gate*cond,cache['copy'])
        gates.append(gate); conditional.append(cond@encoded)
        share=(cond*same).sum(-1,keepdim=True)
        grouped.append(share*stripe+(1-share)*rest)
        vlist.append(reader.vlog.softmax(-1))
        raw.append(reader.slots)
    assert t.equal(raw[0],raw[2])
    g=t.stack(gates); v=t.stack(vlist); orig=t.stack(conditional)
    close('group_preserved_cue',t.stack(grouped).sum(-1),1.)
    q=qlaw(native[0],.50); assert not q[...,1].any(); close('q',q.sum(-1),1.)
    # Check equal-label permutations independently with a stable ID sort, once per history subset outside this function.
    def one(arm):
        z={'native':orig,'pos':pos,'bag':bag,'lock':orig[0:1],'cue':t.stack(grouped)}.get(arm)
        if z is None:
            return v.log(),t.zeros_like(q),t.zeros_like(q),t.zeros_like(q),t.zeros_like(q),t.zeros_like(q)
        assert t.equal(z.expand_as(v)>0,(count>0).expand_as(v))
        copy=g*z
        close('conserved_gate_'+arm,copy.sum(-1,True),g)
        lp=((1-g)*v+copy).log()
        if arm=='native': close('mixture_native_versus_stock',lp,t.stack(native))
        close('mixture_mass_'+arm,lp.exp().sum(-1),1.)
        logboost=lambda i: t.log1p(copy[i]/((1-g[i])*v[i]))
        tar=logboost(0)-logboost(2)
        close('first_target_'+arm,tar[count==0],0.)
        adjusted=1-copy.sum(-1,True)
        denom=(adjusted[0]/adjusted[2]).log()
        close('norm_'+arm,denom,t.log1p(-g[0])-t.log1p(-g[2]))
        return lp,tar,denom.expand_as(q),copy[0]/g[0],copy[0],g[0].expand_as(q)
    return one,q,has

def permutation(ms,x,encoded):
    # Reverse order of causal occurrences inside each label by Python grouping.
    import itertools
    index=[]; changed=0
    for line in x.tolist():
        order=[]
        for u in range(L):
            perm=list(range(L))
            for ch in set(line[:u+1]):
                group=[j for j in range(u+1) if line[j]==ch]
                for a,b in zip(group,reversed(group)): perm[a]=b
            order.append(perm)
        index.append(order)
    perm=t.tensor(index)
    for reader in ms:
        raw=reader.slots.exp(); moved=raw.gather(-1,perm)
        changed+=int((moved!=raw).sum())
        close('reverse_per_id',(raw@encoded-moved@encoded)/raw.sum(-1,True))
    say('Reversed equal-id slots on',len(x),'pages; nonidentical masses moved across readers',changed)
    assert changed>0

@t.inference_mode()
def run():
    dig=chronology(); m=load(threads=1)
    assert t.get_num_threads()==1 and os.nice(0)>=15 and m.embed.device.type=='cpu' and m.embed.dtype==prec
    say('CPU',t.__version__,'threads',t.get_num_threads(),'nice',os.nice(0),prec)
    pages=sample(m); ms=readers(m)
    compact,w,strata,ov=firstpass(m,pages)
    full=t.zeros(2,N,len(arm_names),len(fields),dtype=prec)
    repeat=t.zeros_like(full); blockmeans=t.zeros_like(full[:,:nb])
    matched={k:t.zeros_like(full[:,0]) for k in ('pool','ess5','han','halfA','halfB','hit','miss')}
    prompt={}; n_ties=0
    for h in (0,1):
        for i in range(0,N,chunk):
            x=pages[h,i:i+chunk,:L]; idx,key,count,encoded=repeat_info(x)
            func,q,hit=distributions(ms,x,encoded,count)
            if i==0: permutation(ms,x,encoded)
            half='halfA' if i<N//2 else 'halfB'
            panels=('pool','ess5','han',half,i//block,'hit','miss')
            row=compact[key]
            pool=w['pool'][h,row]
            weights=t.stack([w[k][h,row] for k in panels[:5]]+[pool*hit[idx],pool*~hit[idx]])
            for a,name in enumerate(arm_names):
                lp,tar,norm,frac,copied,gate=func(name)
                if name not in prompt: prompt[name]=lp[:,0,0].clone()
                close('prompt',lp[:,:,0],prompt[name][:,None,:])
                costs=lp[0]-lp[1:]; D,C,S=costs.unbind()
                top,win=costs.max(0); nextval=t.maximum(t.minimum(D,C),t.minimum(t.maximum(D,C),S))
                tie=(top>0)&((top-nextval)<=1e-9); none=top<=0
                win[none|tie]=-1; n_ties+=int(tie.sum())
                margins=[z-t.maximum(o,p).relu() for z,o,p in ((D,C,S),(C,D,S),(S,C,D))]
                if name=='off': offwin=win; offC=C; continue_data=(lp,tar,norm,frac,copied,gate,costs,margins,win,none,tie)
                if name=='native': nativewin=win; nativeC=C; first=costs[:,count==0]; close('C_bias_independence',ms[0].vlog-ms[2].vlog,m.W['bias'][:L])
                if name=='lock': close('locked_C',C,nativeC)
                if name!='off': close('absent_id_cost',costs[:,count==0],first)
                # Off direct switches need the native winner; compute after native, using saved off values.
                def reduce_row(a,lp,tar,norm,frac,copied,gate,costs,margins,win,none,tie):
                    rescue=offC-costs[1]
                    close('dC_split',rescue+tar+norm)
                    vals=[t.ones_like(q),*costs,*margins,win==0,win==1,win==2,none,tie,
                        (offwin==1)&(win==0),(offwin==0)&(win==1),(win==1)&(nativewin==0),(win==0)&(nativewin==1),
                        tar,norm,rescue,frac,copied,gate,hit]
                    vals=t.stack(vals)*q
                    full[h,i:i+chunk,a]=vals.sum((-1,-2)).T/L
                    rep=vals[:,idx[0],idx[1],idx[2]]
                    repeat[h,i:i+chunk,a].index_add_(0,idx[0],rep.T/L)
                    merged=weights@rep.T
                    for k,vec in zip(panels,merged):
                        if isinstance(k,int): blockmeans[h,k,a]+=vec
                        else: matched[k][h,a]+=vec
                if a==1: reduce_row(0,*continue_data); del continue_data
                if a>0: reduce_row(a,lp,tar,norm,frac,copied,gate,costs,margins,win,none,tie)
            del func
            if (i+chunk)%(4*block)==0: say('Scored',h,i+chunk,'elapsed',round(time.monotonic()-start,2))
    data={'full':full,'repeat':repeat,'block':blockmeans,'matched':matched,'strata':strata,'block_overlap':ov}
    say('Tie candidates (including zero-weight cases)',n_ties)
    close('normalized_full',full[...,0],1.)
    close('normalized_block',blockmeans[...,0],1.)
    close('pooled_hit_miss',matched['hit']+matched['miss'],matched['pool'])
    for k,z in matched.items():
        if k not in ('hit','miss'): close('normalized_'+k,z[...,0],1.)
    # Compare only after rebuilding the results.
    stored=t.load(parent/'panel.pt',map_location='cpu',weights_only=True)
    for k,v in {'N':N,'T':L,'seed':startseed,'block':block,'temps':temperatures,'arms':arm_names,'keys':fields,'code':dig['analyze.py'],'plan':dig['PREREG.md']}.items():
        assert stored[k]==v,k
    assert set(stored['data'])==set(data) and set(matched)==set(stored['data']['matched'])
    nel=0
    for k,z in {**matched,**{k:data[k] for k in ('full','repeat','block')}}.items():
        ref=stored['data']['matched'][k] if k in matched else stored['data'][k]
        assert z.shape==ref.shape
        close('panel_'+k,z,ref); nel+=z.numel()
    for k in strata:
        assert strata[k][1]==stored['data']['strata'][k][1]
        close('overlap_'+k,t.tensor(strata[k][0],dtype=prec),stored['data']['strata'][k][0])
    close('block_overlap',t.tensor(ov,dtype=prec),t.tensor(stored['data']['block_overlap'],dtype=prec))
    say('All panel.pt metadata, strata, block overlaps and',nel,'aggregate entries compared; maximum absolute error',max(v for k,v in stat.items() if k.startswith('panel_')))
    for k in sorted(stat): say('Max error',k,stat[k])
    assert dig==ledger() and sha(weight)==expected
    assert all(t.equal(m.W[k],v) for k,v in load(threads=1).W.items())
    say('After: original files unchanged and weights SHA256',sha(weight),'stock reload identical')
    t.save(data,cwd/'checked.pt')
    say('Independent replay PASS; verified aggregate sha256',sha(cwd/'checked.pt'))
if __name__=='__main__': run()
