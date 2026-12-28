"""D173. In the run directory invoke the dispatched dpy on sample.py then analyze.py.

Stock pages only; interventions are on unshifted pointer keys, not model parameters.
Donor indices in match files are zero-based offsets into the indicated jsonl file.
"""
import sys
sys.dont_write_bytecode=True
import copy, csv, gzip, math, time, random, json, os
from collections import Counter,defaultdict
from pathlib import Path
import torch
from torch.nn.functional import linear
from sample import T,S,V,N,BANKS,WFILE,sha,now,setup,say,progress,norm,CLOCK

BATCH=32
D=torch.float64
SQ=math.sqrt(S)
ERR=defaultdict(float)
CHECKS=Counter()

def check(tag,delta):
    CHECKS[tag]+=delta.numel()
    if not delta.numel(): return
    v=float(delta.abs().max())
    assert math.isfinite(v) and v<=1e-9,(tag,v)
    ERR[tag]=max(ERR[tag],v)

def pagefile(name):
    rows=[]
    with open(name+'.jsonl') as f:
        for idx,line in enumerate(f):
            seed,row=json.loads(line)
            assert seed==BANKS[name]+idx and len(row)==T+1 and row[0]==0 and 1 not in row
            rows.append(row)
    assert len(rows)==N
    return rows

def show(m,c): return {'\n':'⏎',' ':'␠'}.get(m.vocab[int(c)],m.vocab[int(c)])

def pairing(name,rows,donors,han):
    # j=t cannot be changed. j=79 can never be historical at a recorded t.
    def cell(row,j):
        ctx=-2 if j==1 else (-1 if han[row[j-2]] else row[j-2])
        return j,row[j],han[row[j-1]],ctx
    pool=defaultdict(list)
    for d,row in enumerate(donors):
        for j in range(1,T-1): pool[cell(row,j)].append((row[j-1],d))
    rng=random.Random(17301 if name=='A' else 17302)
    pairs=torch.full((N,T,2),-1,dtype=torch.long)
    nums=torch.zeros((N,T,2),dtype=torch.long)
    counts=defaultdict(Counter)
    reuse=[Counter(),Counter()]
    pairlist=[]; numlist=[]
    with gzip.open(name+'-matches.tsv.gz','wt',compresslevel=2) as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(['recipient','slot','same_pool','different_pool','same_donor','different_donor'])
        for r,row in enumerate(rows):
            pp=[[-1,-1]]; nn=[[0,0]]
            for j in range(1,T-1):
                prev=row[j-1]; k=cell(row,j)
                eq=[]; ne=[]
                for p,d in pool.get(k,()): (eq if p==prev else ne).append(d)
                if eq and ne:
                    a=rng.choice(eq); b=rng.choice(ne)
                    assert a!=b and cell(donors[a],j)==cell(donors[b],j)==k
                    assert donors[a][j-1]==prev!=donors[b][j-1]
                    reuse[0][a,j]+=1; reuse[1][b,j]+=1
                else: a=b=-1
                for label in ['all',('Han' if han[prev] else 'sign')+'->'+('Han' if han[row[j]] else 'sign')]:
                    cnt=counts[label]; cnt['slots']+=1; cnt['same']+=bool(eq); cnt['diff']+=bool(ne); cnt['both']+=(a>=0)
                pp.append([a,b]); nn.append([len(eq),len(ne)])
                w.writerow([r,j,len(eq),len(ne),a,b])
            pairlist.append(pp+[[-1,-1]]); numlist.append(nn+[[0,0]])
    pairs[:]=torch.tensor(pairlist); nums[:]=torch.tensor(numlist)
    assert torch.equal((pairs>=0).all(-1),(nums>0).all(-1)) and (pairs[:,:,0]>=0).equal(pairs[:,:,1]>=0)
    for label,c in counts.items():
        say(name,'unique recipient slots',label,'possible',c['slots'],'any_same',c['same'],'any_diff',c['diff'],'both',c['both'],'fraction %.6f'%(c['both']/c['slots']))
    for kind,u in zip(['same','different'],reuse):
        say(name,kind,'matched donor slots unique',len(u),'of assignments',sum(u.values()),'max reuse',max(u.values()),'unique donor poems',len(set(d for d,j in u)))
    return pairs,nums

def mlp(w,l,x):
    a=linear(norm(x),w[f'layers.{l}.first']).relu()
    return x+linear(a,w[f'layers.{l}.second']),a

def donor_v1(m,dx):
    # Only the layer-1 value at the predecessor needs a contextual donor state.
    # L0 values are a deterministic function of its id.
    bank=m.embed.new_empty((N,T,S))
    for start in range(0,N,BATCH):
        ids=dx[start:start+BATCH]
        x=m.embed[ids]; h=norm(x); z=[]
        for head in range(2):
            k='layers.0.heads.'+str(head)
            a=m._scores(h,k,head).softmax(-1)
            z.append(linear(a@linear(h,m.W[k+'.v']),m.W[k+'.o']))
        x,act=mlp(m.W,0,x+(z[0]+z[1]))
        bank[start:start+len(ids)]=linear(norm(x),m.W['layers.1.heads.0.v'])
        if start==0:
            cache={}; m.forward(ids,cache=cache)
            check('donor_L0',act-cache['layers.0.mlp'])
    return bank

def unshifted(m,ids,dx,v0,v1,pair,full,verify):
    """Return base pointer terms and alternative local own-key terms, independently per target."""
    w=m.W; cache={}; lp=m.forward(ids,cache=cache)
    x0=m.embed[ids]; x=x0; layer=[]
    for l in range(2):
        h=norm(x); writes=[]
        for head in range(2):
            k=f'layers.{l}.heads.{head}'
            a=cache[k]; v=linear(h,w[k+'.v'])
            writes.append(linear(a@v,w[k+'.o']))
            if head==0:
                layer.append((a,v,w[k+'.o'],writes))
                if l==0: check('L0_value_lookup',v0[ids]-v)
        x,act=mlp(w,l,x+(writes[0]+writes[1])); check('recipient_mlp',act-cache[f'layers.{l}.mlp'])
    z=norm(x); q=linear(z,w['pointer.q']); k=linear(z,w['pointer.k'])
    prev=torch.zeros_like(k[...,:64]); prev[:,1:]=k[:,:-1,:64]
    direct=(q[...,:64]@prev.transpose(-2,-1))/SQ
    own=(q[...,64:]@k[...,64:].transpose(-2,-1))/SQ
    pos=w['position.2'][:T,:T]; off=own+pos; on=off+direct
    future=torch.ones(T,T,dtype=torch.bool).triu(1)
    vocab=linear(z,m.unembed,w['bias'][:T])
    def oracle(s,ref,rc,key):
        joint=torch.cat([vocab,s.masked_fill(future,-torch.inf)],2).softmax(-1)
        cp=joint[:,:,V:]; text=joint[:,:,:V].scatter_add(2,ids[:,None,:].expand_as(cp),cp)
        check(key+'_cache_copy',cp-rc); check(key+'_log_probs',text.log()-ref)
        assert (s.masked_fill(future,-torch.inf).argmax(-1)==rc.argmax(-1)).all()
    oracle(on,lp,cache['copy'],'stock')
    if verify:
        alt=copy.copy(m); alt.W=dict(w); alt.W['pointer.k']=w['pointer.k'].clone(); alt.W['pointer.k'][:64]=0.
        cut={}; clp=alt.forward(ids,cache=cut); oracle(off,clp,cut['copy'],'direct_off')
        for head in [f'layers.{l}.heads.{h}' for l in range(2) for h in range(2)]: check('off_same_routes',cut[head]-cache[head])
    covered=pair[:,:,0]>=0
    r,j=covered.nonzero(as_tuple=True)
    assert ((j>0)&(j<T-1)).all()
    def rebuild(deltas):
        y=x0
        for l in range(2):
            writes=layer[l][-1]
            y=mlp(w,l,y+((writes[0]+deltas[l])+writes[1]))[0]
        return linear(norm(y),w['pointer.k'][64:])
    check('identity_key',rebuild([0,0])-k[...,64:])
    outputs={}
    for dn,kind in enumerate(['same','diff']):
        d=pair[r,j,dn]; assert (d>=0).all()
        assert (dx[d,j]==ids[r,j]).all() and ((dx[d,j-1]==ids[r,j-1])==(dn==0)).all()
        deltas=[]
        for l in range(2):
            a,v,wo,writes=layer[l]
            new=v0[dx[d,j-1]] if l==0 else v1[d,j-1]
            delta=torch.zeros_like(v)
            delta[r,j]=linear(new-v[r,j-1],wo)*a[r,j,j-1,None]
            if l==0 and dn==0: check('L0_same_delta',delta)
            deltas.append(delta)
            if verify:
                # Different arithmetic: overwrite the indicated recipient value BEFORE mixing.
                # Identities elsewhere include the other lag-1 targets at their stock values.
                for ix in range(0,len(r),128):
                    ri=r[ix:ix+128]; ji=j[ix:ix+128]; vv=v[ri].clone()
                    vv[torch.arange(len(ri)),ji-1]=new[ix:ix+128]
                    direct_mix=linear((a[ri,ji,None,:]@vv).squeeze(1),wo)
                    check('explicit_value_mix',direct_mix-(writes[0][ri,ji]+delta[ri,ji]))
        for typ,delta in [('joint',deltas)]+([('L0',[deltas[0],0]),('L1',[0,deltas[1]])] if full else []):
            key=rebuild(delta)
            check('uncovered_keys',key[~covered]-k[...,64:][~covered])
            if typ=='L0' and dn==0: check('same_L0_identity_key',key-k[...,64:])
            alt_own=(q[...,64:]@key.transpose(-2,-1))/SQ
            outputs[typ,kind]=alt_own-own
    return off,direct,outputs,vocab,lp

def accumulate(out, prefix, data):
    for key,v in data.items(): out[prefix+key].append(v.clone())

def evaluate(m,rows,donors,pair,nums,name,han):
    """Evaluate all positions with repeated cues. Retain scalar rows, no weights or activation files."""
    full=name=='A'
    X=torch.tensor(rows); dx=torch.tensor(donors)[:,:T]
    v0=linear(norm(m.embed),m.W['layers.0.heads.0.v']); v1=donor_v1(m,dx)
    out=defaultdict(list); eg=None
    J=torch.arange(T)[None,:]; histcue=torch.tensor(han,dtype=torch.bool)
    for start in range(0,N,BATCH):
        sl=slice(start,start+BATCH)
        page=X[sl]; ids=page[:,:T]; pa=pair[sl]
        off,direct,deltas,vocab,lp=unshifted(m,ids,dx,v0,v1,pa,full,start==0)
        # i is an earlier cue and j=i+1. For consecutive repeats the current slot is eligible but frozen.
        prev=torch.full_like(ids,-1); prev[:,1:]=ids[:,:-1]
        match=(ids[:,:,None]==prev[:,None,:])&(J<=torch.arange(T)[:,None])
        b,t=(match.any(-1)&(torch.arange(T)>=20)).nonzero(as_tuple=True)
        ri=b+start; idx=torch.arange(len(t)); slots=ids[b]; cue=ids[b,t]; y=page[b,t+1]
        match=match[b,t]; hist=match&(J<t[:,None]); covered=pa[b,:,0]>=0
        matched=hist&covered; filled=(J<t[:,None])&covered
        sg=histcue[slots]; hc=histcue[cue]
        def pool(mask): return torch.zeros((len(t),V),dtype=torch.long).scatter_add_(1,slots,mask.long())>0
        followers=pool(hist); raceids=pool(matched&sg)
        R=hc&(raceids.sum(1)>=2)
        H=hc&matched.any(1); sig=(~hc)&matched.any(1)
        meta=dict(r=ri,t=t,cue=cue,y=y,match=match.sum(1),hist=hist.sum(1),followers=followers.sum(1),
            covered=matched.sum(1),coveredHan=raceids.sum(1),anySign=(hist&~sg).any(1),
            anySame=(hist&(nums[ri,:,0]>0)).sum(1),anyDiff=(hist&(nums[ri,:,1]>0)).sum(1),
            uniform=match.sum(1).double()/(t+1),han=hc,H=H,S=sig,R=R,self=match[idx,t])
        accumulate(out,'',meta)
        vv=vocab[b,t]; baseoff=off[b,t]; di=direct[b,t]; hidden=J>t[:,None]
        ref=lp[b,t].clone()/.85; ref[:,1]=-torch.inf; ref=ref.log_softmax(-1)
        refprob=ref.exp(); ref[:,1]=0
        def score(s):
            joint=torch.cat([vv,s.masked_fill(hidden,-torch.inf)],-1).softmax(-1)
            cp=joint[:,V:]; p=joint[:,:V]
            gate=cp.sum(1); pooled=torch.zeros_like(p).scatter_add_(1,slots,cp)
            raw=p+pooled; cond=pooled/gate[:,None]
            check('joint_mass',raw.sum(1)-1); check('conditional_mass',cond.sum(1)-1)
            check('no_future_copy',cp[hidden])
            slp=raw.log()/.85; slp[:,1]=-torch.inf; slp=slp.log_softmax(1); slp[:,1]=0
            kl=(refprob*(ref-slp)).sum(1); assert kl.min()>=-1e-9
            win=pooled.argmax(1); sw=cp.argmax(1)
            pset=(pooled*followers).sum(1); top=raw.clone(); top[:,1]=0
            vals=dict(hit=match[idx,sw],slot=sw,slotid=slots[idx,sw],win=win,winHit=followers[idx,win],
                     winRace=raceids[idx,win],gate=gate,mass=pset/gate,jmass=pset,
                     next=cond[idx,y],jnext=pooled[idx,y],raw=-raw[idx,y].log(),loss=-slp[idx,y],kl=kl,
                     final=top.argmax(1),winSign=~histcue[win],slotVsPool=(slots[idx,sw]!=win))
            return vals,cond
        for arm in ['on','off']:
            pre=arm+'.'; stock=baseoff+di if arm=='on' else baseoff
            base,cond=score(stock)
            if arm=='on':
                check('scored_raw',base['raw']+lp[b,t,y]); check('stock_sampler_kl',base['kl'])
            accumulate(out,pre+'base.',base)
            for ptype in (['joint','all','L0','L1'] if full else ['joint']):
                modes={}; cs={}
                for kind in ['same','diff']:
                    change=deltas['joint' if ptype=='all' else ptype,kind][b,t]
                    mask=filled if ptype=='all' else matched
                    change=change.masked_fill(~mask,0.)
                    check('self_frozen',change[idx,t])
                    if ptype!='all': check('other_scores_frozen',change[~hist])
                    new=stock+change
                    if arm=='on': check('constant_shift',(new-(baseoff+change))-di)
                    vals,co=score(new)
                    vals['flip']=vals['win']!=base['win']
                    vals['raceFlip']=vals['flip']&base['winRace']&vals['winRace']
                    vals['slotFlip']=vals['slot']!=base['slot']
                    vals['idFlip']=vals['slotid']!=base['slotid']
                    vals['finalFlip']=vals['final']!=base['final']
                    vals['tv']=.5*(cond-co).abs().sum(1)
                    vals['winMass']=co[idx,base['win']]
                    if ptype=='L0' and kind=='same':
                        assert not vals['flip'].any(); check('same_L0_sampler_loss',vals['loss']-base['loss'])
                    modes[kind]=vals; cs[kind]=co
                    accumulate(out,pre+ptype+'.'+kind+'.',vals)
                sa=modes['same']; df=modes['diff']; cmp=sa['win']!=df['win']
                both=sa['winRace']&df['winRace']&cmp
                swapped=both&~sa['flip']
                accumulate(out,pre+ptype+'.',dict(sdFlip=cmp,sdTV=.5*(cs['same']-cs['diff']).abs().sum(1),
                    sdFinal=sa['final']!=df['final'],sdRace=both,witness=swapped))
                if full and arm=='on' and ptype=='joint' and eg is None and (R&swapped).any():
                    i=int((R&swapped).nonzero()[0]); u=int(t[i]); row=rows[int(ri[i])]
                    a=int(base['win'][i]); z=int(df['win'][i]); pset=[j for j in range(1,u) if matched[i,j]]
                    eg=[f'First R witness (A, ON) seed {int(ri[i])+BANKS["recipient"]} t={u} cue={show(m,cue[i])} next={show(m,y[i])}',
                        'prefix '+' '.join([''.join(show(m,c) for c in row[:u+1])]),
                        'paired historical matches (j,follower,same seed,different seed,substitute predecessor) '+str([(j,show(m,row[j]),BANKS[name]+int(pair[ri[i],j,0]),BANKS[name]+int(pair[ri[i],j,1]),show(m,dx[pair[ri[i],j,1],j-1])) for j in pset])]
                    for label,vals,c in [('base',base,cond),('same',sa,cs['same']),('diff',df,cs['diff'])]:
                        eg.append(f'{label} top slot {int(vals["slot"][i])} pooled winner {show(m,vals["win"][i])} conditional P({show(m,a)})={c[i,a]:.6f} P({show(m,z)})={c[i,z]:.6f} gate={vals["gate"][i]:.6f} final winner={show(m,vals["final"][i])}')
        if (start+BATCH)%512==0: progress(name,'scored',start+BATCH)
    if full:
        for msg in (eg or ['No strict witness in A.']): say(msg)
    return {k:torch.cat(v) for k,v in out.items()}

def save(name,data):
    cols=['r','t','cue','y','match','hist','followers','covered','coveredHan','anySign','anySame','anyDiff','han','R']
    for arm in ['on','off']:
        for mode in ['base','joint.same','joint.diff']:
            cols.extend(arm+'.'+mode+'.'+key for key in ['slot','slotid','hit','win','winRace','final','gate','mass','next','raw','loss','kl'])
    with gzip.open(name+'-queries.tsv.gz','wt',compresslevel=2) as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n'); w.writerow(cols)
        for start in range(0,len(data['r']),2048):
            lists=[data[k][start:start+2048].tolist() for k in cols]
            w.writerows(zip(*lists))

@torch.inference_mode()
def main():
    from summary import summaries,verdict,bootstrap
    provenance=Path('sampling.txt').read_text(); assert 'PASS sample' in provenance
    Path('output.txt').write_text(provenance)
    say(now(),'D173 fixed page analysis. PREREG (sampling prefix), sample and corpus checked against sample-run digests.')
    say('2026-12-27 13:04 EST correction: base winRace is bank-dependent coverage of the stock winner. Check it directly and compare all other base columns exactly. Same saved poems and analytical decisions.')
    files=[WFILE,WFILE.with_name('config.json')]+[Path(f) for f in ['PREREG.md','sample.py','recipient.jsonl','A.jsonl','B.jsonl','poem.txt','analyze.py','summary.py','sampling.txt']]
    pins={p:sha(p) for p in files}
    for p,d in pins.items():
        if p.name=='PREREG.md' and d not in provenance:
            import hashlib
            initial=p.read_bytes().split(b'\n### 2026-12-27 13:04 EST')[0]
            digest=hashlib.sha256(initial).hexdigest(); assert digest in provenance
            say('Verified PREREG sampling prefix',digest)
        elif p.name not in ['analyze.py','summary.py','sampling.txt']: assert d in provenance
        say('before analysis',p.name,d)
    m=setup(); rows=pagefile('recipient'); han=['\u4e00'<=c<='\u9fff' for c in m.vocab]
    signs=[i for i,h in enumerate(han) if not h and i!=1]
    say('Han via U+4E00..U+9FFF; generated non-Han definition',[(i,show(m,i)) for i in signs])
    say('Donors by exact j and follower, predecessor Han/sign flag, and exact sign at j-2 or both Han. Both donors required; same precedes diff in random choice. Slots 1..78 historical candidates only.')
    say('Frozen original attention, local L0H0 / L1H0 previous value replacement only, other writes clamped. Recompute local MLPs and norms. Alternate own key [64:128] only; OFF omits shifted [0:64] for every slot. sqrt(128), position.2 unchanged.')
    say('Scored 0..t including current slot; hits use j=i+1 for any i<t with x_i=x_t; historical sets and edits require j<t.')
    boot=bootstrap(); results={}; anchor=None
    for name in ['A','B']:
        donors=pagefile(name); assert len(set(map(tuple,rows)).intersection(map(tuple,donors)))==0
        pair,nums=pairing(name,rows,donors,han)
        data=evaluate(m,rows,donors,pair,nums,name,han)
        for arm in ('on','off'):
            win=data[arm+'.base.win']; flag=data[arm+'.base.winRace']
            for lo in range(0,len(win),4096):
                ix=slice(lo,lo+4096); rr=data['r'][ix]; tt=data['t'][ix]
                x=torch.tensor(rows)[rr,:T]
                test=((x[:,1:]==win[ix,None])&(x[:,:-1]==data['cue'][ix,None])&(pair[rr,1:,0]>=0)&(torch.arange(1,T)<tt[:,None])).any(-1)
                assert (test&torch.tensor(han)[win[ix]]).equal(flag[ix])
        if anchor is None: anchor={k:data[k] for k in data if '.base.' in k or k in ('r','t','cue','y','match','hist','followers')}
        else:
            mismatch={k:int((data[k]!=x).sum()) for k,x in anchor.items() if not data[k].equal(x)}
            say('Cross-bank base fields differing (winRace checked directly per bank):',mismatch)
            assert set(mismatch)<={'on.base.winRace','off.base.winRace'},mismatch
        save(name,data)
        results[name]=summaries(name,m,data,boot)
        if name=='A' and Path('attempt1.txt').exists():
            def arows(p): return [s for s in Path(p).read_text().splitlines() if s.startswith(('COV A ','FLIP A ','LEV A ','CI A ','POINT A '))]
            old=arows('attempt1.txt'); assert old==arows('output.txt') and old
            say('A results reproduced exactly after check correction, lines',len(old),'attempt1.txt',sha('attempt1.txt'))
        for typ in ('queries','matches','clusters'):
            f=name+'-'+typ+'.tsv.gz'; say('saved',f,sha(f))
        del data,donors,pair,nums
    say('Numerical checks: tolerance 1e-9, scalars checked and max absolute error; precision float64')
    for label in sorted(ERR): say(label,CHECKS[label],'%.10g'%ERR[label])
    say('Stock oracle recipient positions',N*T,'per bank; same queries, ids and unedited predictions equal across banks. OFF oracle first',BATCH,'pages. Donor and recipient page overlaps 0.')
    verdict(results)
    for p,d in pins.items():
        after=sha(p); say('after analysis',p.name,after); assert after==d
    say('PASS gates on numerics and provenance; see prediction tests above.',now(),'analysis elapsed %.2fs'%(time.monotonic()-CLOCK))

if __name__=='__main__': main()
