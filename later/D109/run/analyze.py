"""D109 — where does probability move after the first 疼?
Run locally: campaign dpy prepare.py (once), then campaign dpy analyze.py.
No training. New computations use stock forward on table edits; see PREREG.md.
"""
import sys
sys.dont_write_bytecode=True
import csv, copy, gzip, json, traceback
from pathlib import Path
from itertools import combinations
from prepare import START, N, BATCH, PERSON, TAGS, HURT, pins, load, edit, sha
CUTS=[s for k in range(4) for s in combinations(TAGS,k)]
HC=[s for s in CUTS if set(s)<=set(HURT)]
BS,SEED=5000,1091227

def label(c): return ','.join(map(str,c)) or 'none'
def glyph(c): return {'\n':'⏎',' ':'␣','\t':'TAB'}.get(c,c)
def put_table(path,headers,rows):
    with open(path,'w',encoding='utf8',newline='') as fp:
        wr=csv.writer(fp,delimiter='\t',lineterminator='\n')
        wr.writerow(headers); wr.writerows(rows)
    log(path,'sha256',sha(path))

def data(m,meta):
    assert meta['digest']==sha('new.jsonl.gz') and meta['script']==sha('prepare.py')
    assert meta['prereg']==sha('PREREG.md')
    n=meta['count']; assert n<=N and n%BATCH==0
    hits=[]
    with gzip.open('new.jsonl.gz','rt',encoding='utf8') as f:
        for i,line in enumerate(f):
            key,s=json.loads(line)
            assert key==START+i and s[0]=='~' and len(s)==81 and 1 not in m.encode(s)
            k=s.find('疼')
            if k!=-1: hits.append((key,k,s[:k+1]))
    assert i+1==n
    assert len({key for key,k,s in hits})==len(hits) and all(s.count('疼')==1 for _,_,s in hits)
    ids=t.zeros((len(hits),81),dtype=t.long)
    for i,(_,k,s) in enumerate(hits): ids[i,:k+1]=t.tensor(m.encode(s))
    pos=t.tensor([k for _,k,_ in hits]); keep=pos<80
    log('FRESH D109','COMPLETE' if n==N else 'PARTIAL',n,'stock poems; first hits',len(hits),'first at 1',int((pos==1).sum()),'first at 80',int((pos==80).sum()),'positions 1..79 analysis n',int(keep.sum()),'distinct retained prefixes',len({s for _,k,s in hits if k<80}))
    log('T=1 fixed raw NEXT distribution (unmasked, including ＊); ON=with copying OFF=vocabulary renormalized; same first sites per edit and mode. pp=percentage points. D is edit minus stock in that mode.')
    put_table('prefixes.tsv',['seed','position','primary','prefix_JSON'],[(key,k,int(k<80),json.dumps(s,ensure_ascii=False)) for key,k,s in hits])
    return hits,ids,pos,keep

def suppress(mod):
    v=copy.copy(mod); score=mod._scores
    def nocopy(x,name,index):
        a=score(x,name,index)
        return t.full_like(a,-t.inf) if name=='pointer' else a
    v._scores=nocopy
    return v

def evaluate(m,ids,pos):
    """No custom model. Gather final stock forward() and scatter copy back out.
    For each cut also check against direct pointer suppression on short and long pages.
    """
    n,width=ids.shape; V=len(m.vocab); idx=m.id['疼']
    assert (ids[t.arange(n),pos]==idx).all() and ((ids==idx).sum(1)==1).all()
    assert len(CUTS)==42 and len(HC)==8
    order=pos.argsort(stable=True); check=order[t.linspace(0,n-1,9).round().long().unique()]
    models={'ON':{},'OFF':{}}; joint={}; changed_norm={}
    maxerr=offerr=masserr=0.
    original=m.embed.clone()
    for cut in CUTS:
        mod=edit(m,cut)
        assert mod.unembed is m.unembed and mod.W is m.W
        diff=(mod.embed-original).norm(dim=1); delta=float(diff[idx]); diff[idx]=0
        assert not diff.any()
        if cut: assert delta>0
        else: assert delta<1e-12
        changed_norm[cut]=delta
        on=t.empty(n,V,dtype=t.float64); slots=t.zeros(n,width,dtype=t.float64)
        for part in order.split(36):
            l=int(pos[part].max())+1; k=(t.arange(len(part)),pos[part]); cache={}
            inp=ids[part,:l]
            on[part]=mod.forward(inp,cache)[k].exp()
            slots[part,:l]=cache['copy'][k]
            if not cut: maxerr=max(maxerr,float((m.forward(inp)[k].exp()-on[part]).abs().max()))
        active=t.arange(width)[None,:]<=pos[:,None]
        assert (slots[~active]==0).all() and (slots[active]>0).all()
        own=on-t.zeros_like(on).scatter_add_(1,ids,slots)
        assert (own>0).all()
        off=own/own.sum(1,keepdim=True)
        direct=suppress(mod).forward(ids[check])[t.arange(len(check)),pos[check]].exp()
        offerr=max(offerr,float((direct-off[check]).abs().max()))
        if cut in HC: joint[cut]=t.cat([own,slots],dim=1)
        for key,result in [('ON',on),('OFF',off)]:
            masserr=max(masserr,float((result.sum(1)-1).abs().max()))
            models[key][cut]=result
    log('GATES stock forward empty reconstruction max abs',f'{maxerr:.4g}','; explicit -inf pointer vs renormalized vocab',len(check)*len(CUTS),'queries max abs',f'{offerr:.4g}','; all probability sums max error',f'{masserr:.4g}')
    assert t.equal(m.embed,original) and max(maxerr,offerr,masserr)<1e-10
    log('GATES PASS. Unchanged earlier inputs, token ids, W, outputs. Empty plus all removals through size 3:',len(CUTS),'per mode; hurt subset count',len(HC))
    return models,joint,changed_norm

def half(x): return x.abs().sum(1)*.5

def parts(d,p):
    """All inputs in percentage points. Minimal necessary between-set flow."""
    a=d[:,p]; b=d[:,~p]
    gain=a.clamp_min(0).sum(1); loss=(-a).clamp_min(0).sum(1)
    gp=b.clamp_min(0).sum(1); lm=(-b).clamp_min(0).sum(1)
    wp=t.minimum(gain,loss); wc=t.minimum(gp,lm); net=a.sum(1); tv=half(d)
    bound=net.abs(); low=(gain+loss-tv).clamp_min(0)
    assert (low<=wp+1e-9).all()
    return dict(TV=tv,P=wp,C=wc,B=bound,D=net,intoP=net.clamp_min(0),outP=(-net).clamp_min(0),Pmin=low)

def controls():
    p=t.tensor([True,True,False,False]); delta=t.tensor([[4,-4,0,0],[0,0,1,-1],[3,0,-3,0],[-3,0,3,0],[1,-1,1,-1]],dtype=t.float64)
    a=parts(delta,p)
    assert a['P'].tolist()==[4,0,0,0,1] and a['C'].tolist()==[0,1,0,0,1]
    assert a['B'].tolist()==[0,0,3,3,0] and a['Pmin'].tolist()==[4,0,0,0,0]
    assert a['D'].sum()==0 and a['B'].sum()==6
    log('Known-answer checks PASS: person-only, complement-only, opposite boundary, simultaneous internal (lower bound 0)')

def summarize(a):
    s={k:float(x.mean()) for k,x in a.items()}
    s['absD']=abs(s['D']); s['cancel']=s['B']-s['absD']
    for k in ('P','C','B','absD','cancel','Pmin'): s[k+'%']=100*s[k]/s['TV'] if s['TV'] else 0.
    s['canB%']=100*s['cancel']/s['B'] if s['B'] else 0.
    return s

def masked(a,mask): return {k:v[mask] for k,v in a.items()}

def boot_matrix(n):
    ix=t.randint(n,(BS,n),generator=t.Generator().manual_seed(SEED))
    w=t.zeros(BS,n,dtype=t.float64).scatter_add_(1,ix,t.ones_like(ix,dtype=t.float64))/n
    assert (w.sum(1)-1).abs().max()<1e-12
    return w

def mean(x): return t.cat([x.mean().view(1),W@x])
def qi(x,level=.95):
    tail=(1-level)*.5
    return tuple(t.quantile(x[1:],t.tensor([tail,1-tail],dtype=t.float64)).tolist())
def show(x,level=.95,sign=False):
    lo,hi=qi(x,level); fmt='+.3f' if sign else '.3f'
    return format(float(x[0]),fmt)+' ['+format(lo,fmt)+', '+format(hi,fmt)+']'

def boot_parts(a):
    b={k:mean(x) for k,x in a.items()}
    b['absD']=b['D'].abs(); b['cancel']=b['B']-b['absD']
    for k in ('P','C','B','absD','cancel','Pmin'): b[k+'%']=100*b[k]/b['TV']
    b['canB%']=100*b['cancel']/b['B']; b['P-B']=b['P']-b['B']
    return b

def print_panels(m,models,hits,keep,p,change):
    keys=['TV','P','C','B','D','intoP','outP','absD','cancel','P%','C%','B%','absD%','cancel%','canB%','Pmin','Pmin%']
    log('TABLE pp except %: P,C=within PERSON/complement, B=gross boundary, D=net into PERSON, absD=absolute mean D; cancel=B-absD. Percentages are ratios of means to TV except canB%=cancel/B. Pmin=lower bound over minimal transports.')
    log('mode rows_removed PERSON% delta_你 delta_我',' '.join(keys),'input_shift_L2')
    seen=[]; allrows=[]; target={}; worst=0.; per_mode={}
    for mode,probs in models.items():
        base=probs[()]; scores={}
        for cut in CUTS:
            d=100*(probs[cut]-base); a=parts(d,p)
            residuals=[a['P']+a['C']+a['B']-a['TV'],a['D']+d[:,~p].sum(1),a['P']-a['C']-a['Pmin']+(-a['P']+a['C']).clamp_min(0)]
            worst=max(worst,max(float(x.abs().max()) for x in residuals))
            s=summarize(masked(a,keep)); scores[cut]=s
            assert abs(s['cancel']-2*min(s['intoP'],s['outP']))<1e-9
            person=100*float(probs[cut][keep][:,p].sum(1).mean())
            row=[mode,label(cut),person,*[float(d[keep,m.id[c]].mean()) for c in '你我'],*[s[k] for k in keys],change[cut]]
            log(*row[:2],*[f'{v:.4f}' for v in row[2:]])
            allrows.append(row)
            ext=t.stack([*a.values(),d[:,m.id['你']],d[:,m.id['我']],100*probs[cut][:,p].sum(1)],1).tolist()
            seen.extend([mode,label(cut),seed,k,int(k<80),*u] for (seed,k,_),u in zip(hits,ext))
            if cut==HURT: target[mode]=a
        per_mode[mode]=scores
    assert worst<1e-9
    log('ALL-SITE CHECK PASS mode x cuts x sites incl. sensitivity',len(seen),'max decomposition error pp',f'{worst:.4g}')
    put_table('subsets.tsv',['mode','cut','PERSON%','d你','d我',*keys,'norm'],allrows)
    put_table('sites.tsv',['mode','cut','seed','pos','primary',*target['ON'].keys(),'d你','d我','PERSON%'],seen)
    log('RANK 1=most (except absD: smallest), out of all same-size cuts; medians exclude tested cut, no significance interpretation.')
    for mode,scores in per_mode.items():
        for cut in HC[1:]:
            ref=[q for q in CUTS if len(q)==len(cut) and q!=cut]
            ranks=[]
            for metric in ('TV','absD','P%','B','cancel','canB%'):
                vals=t.tensor([scores[q][metric] for q in ref],dtype=t.float64); v=scores[cut][metric]
                rank=1+int(((vals<v) if metric=='absD' else (vals>v)).sum())
                ranks.append(f'{metric}={v:.3f} rank {rank}/{len(ref)+1} others median {float(vals.quantile(.5)):.3f}')
            log('RANK',mode,label(cut),'; '.join(ranks))
        others=[q for q in CUTS if len(q)==3 and q!=HURT]
        for metric in ('TV','absD','P%','B','cancel','canB%'):
            low,high=[f(others,key=lambda q:scores[q][metric]) for f in (min,max)]
            log('OTHER TRIPLES',mode,metric,'range',f'{scores[low][metric]:.3f}',label(low),'to',f'{scores[high][metric]:.3f}',label(high))
        log('OTHER TRIPLES',mode,'P majority by point estimate',sum(scores[q]['P%']>50 for q in others),'of',len(others),'abs net below 2 pp',sum(scores[q]['absD']<2 for q in others))
    return target

def majority(x):
    lo,hi=qi(x)
    if W.shape[1]<120: return 'INCONCLUSIVE (size)'
    return 'SUPPORTED' if lo>50 else ('REFUTED' if hi<50 else 'INCONCLUSIVE')

def triple(mode,a,pos,keep):
    b=boot_parts(masked(a,keep))
    log('TRIPLE',mode,'pp unless %; Pmin is forced internal P mass; interval estimates pointwise')
    for k,u in b.items(): log('HURT',mode,k,show(u,sign=k in ['D','P-B']))
    log('HURT',mode,'D 90%',show(b['D'],level=.9,sign=True),'inside (-2,+2) pp',qi(b['D'],.9)[0]>-2 and qi(b['D'],.9)[1]<2)
    log('HURT',mode,'positive net sites',int((a['D'][keep]>0).sum()),'negative',int((a['D'][keep]<0).sum()),'P>TV/2 sites',int((a['P'][keep]>a['TV'][keep]*.5).sum()),'of',int(keep.sum()))
    log('HURT',mode,'majority P by minimum boundary',majority(b['P%']),'majority even when minimizing P',majority(b['Pmin%']),'majority of B cancels',majority(b['canB%']))
    for name,mask in [('1..80',pos<=80),('2..79',(pos>=2)&keep)]:
        s=summarize(masked(a,mask)); log('SENSITIVITY',mode,name,'n',int(mask.sum()),*[f'{k}={s[k]:.3f}' for k in ('TV','P','C','B','D','cancel','P%')])
    return b

def interactions(mode,probs,joint,ids,keep,p):
    def pers(x): return x[:,p].sum(1)
    base=probs[()][keep]; d={cut:100*(probs[cut][keep]-base) for cut in HC}
    effects={}; worst=0.
    for cut in HC[1:]:
        lo=sum((x for small,x in effects.items() if set(small)<set(cut)),t.zeros_like(base))
        effects[cut]=d[cut]-lo
        restored=sum(x for small,x in effects.items() if set(small)<=set(cut))
        worst=max(worst,float((restored-d[cut]).abs().max()))
    assert worst<1e-9
    log('INTERACTION',mode,'vector inclusion-exclusion check PASS max error pp',f'{worst:.4g}')
    log('subset | direct net D | signed interaction D (main effect for singletons) | E|interaction D| | E half-L1 vector interaction')
    for cut,a in effects.items():
        log('factor',mode,label(cut),'direct',show(mean(pers(d[cut])),sign=True),'term',show(mean(pers(a)),sign=True),'abs',show(mean(pers(a).abs())),'norm',show(mean(half(a))))
    singles=[(r,) for r in HURT]; net=[pers(d[r]) for r in singles]; adds=sum(d[r] for r in singles)
    residual=d[HURT]-adds; total=pers(d[HURT]); add=pers(adds); v=sum(u.abs() for u in net)
    assert (total-add-pers(residual)).abs().max()<1e-9
    pooled=sum(mean(u).abs() for u in net); opposed=pooled-mean(add).abs()
    both=t.stack(net); mixed=(both.min(0).values<0)&(both.max(0).values>0)
    log('OPPOSITION',mode,'sum |mean single D|',show(pooled),'cancel among means',show(opposed),'percent',show(100*opposed/pooled))
    log('OPPOSITION',mode,'same prefix sum abs',show(mean(v)),'E|sum|',show(mean(add.abs())),'opposition',show(mean(v-add.abs())),'percent',show(100*mean(v-add.abs())/mean(v)),'opposite signs sites',int(mixed.sum()),'of',len(add))
    log('OPPOSITION',mode,'singles sign prediction (+,-,+) pointwise 95%',qi(mean(net[0]))[0]>0 and qi(mean(net[1]))[1]<0 and qi(mean(net[2]))[0]>0)
    for r in HURT:
        rest=tuple(s for s in HURT if r!=s)
        for k in range(len(rest)+1):
            for prior in combinations(rest,k):
                combo=tuple(sorted((*prior,r))); change=pers(d[combo]-d[prior]); log('marginal',mode,r,'after',label(prior),'D',show(mean(change),sign=True))
    pairtotal=sum(vv for k,vv in effects.items() if len(k)==2)
    log('ADDITIVE',mode,'sum D',show(mean(add),sign=True),'actual D',show(mean(total),sign=True),'sum pair terms',show(mean(pers(pairtotal)),sign=True),'three-way',show(mean(pers(effects[HURT])),sign=True))
    log('NONADDITIVE',mode,'actual - sum D',show(mean(pers(residual)),sign=True),'positive',qi(mean(pers(residual)))[0]>0,'mean absolute D error',show(mean(pers(residual).abs())))
    log('NONADDITIVE',mode,'E half-L1 of sum',show(mean(half(adds))),'of residual',show(mean(half(residual))),'actual TV',show(mean(half(d[HURT]))),'sum is a signed predictor, not normalized probabilities')
    # Joint probability ratios cancel the unknown per-site log normalizer.
    # Mask only zero-probability future slots in every cut, never log(0).
    src=joint if mode=='ON' else probs
    v0=src[()][keep]; active=v0>0
    def lq(k):
        q=src[k][keep]; assert t.equal(q>0,active)
        return q.masked_fill(~active,1.).log()
    logbase=lq(())
    def predict(cut):
        z=logbase+sum(lq((r,))-logbase for r in cut)
        pred=z.masked_fill(~active,-t.inf).softmax(1)
        if mode=='ON': pred=pred[:,:base.size(1)].scatter_add(1,ids[keep],pred[:,base.size(1):])
        return 100*(pred-base)
    check=max(float((predict(k)-d[k]).abs().max()) for k in singles); assert check<1e-9
    pred=predict(HURT); norm=pred-adds; upstream=d[HURT]-pred
    assert (residual-norm-upstream).abs().max()<1e-9
    log('LOG-ADD',mode,'single max error pp',f'{check:.4g}','predicted D',show(mean(pers(pred)),sign=True),'minus additive D (final normalization)',show(mean(pers(norm)),sign=True),'actual minus predicted D (upstream)',show(mean(pers(upstream)),sign=True),'TV to actual',show(mean(half(upstream))))
    return mean(pers(residual))

def character_report(mode,m,probs,p,keep,a):
    stock=100*probs[()][keep]; cut=100*probs[HURT][keep]; d=cut-stock
    gain=d.clamp_min(0).mean(0); loss=(-d).clamp_min(0).mean(0); delta=d.mean(0)
    u=d[:,m.id['你']]; i=d[:,m.id['我']]
    to_u=t.minimum(u.clamp_min(0),(-i).clamp_min(0)); to_i=t.minimum(i.clamp_min(0),(-u).clamp_min(0)); link=to_u+to_i
    assert (link<=a['P'][keep]+1e-10).all()
    log('MATCH',mode,'possible 你/我 opposite',show(mean(link)),'我 to 你',show(mean(to_u)),'你 to 我',show(mean(to_i)),'% of P',show(100*mean(link)/mean(a['P'][keep])),'% of TV',show(100*mean(link)/mean(a['TV'][keep])))
    log('MATCH',mode,'你/我 opposite signs',int(((u*i)<0).sum()),'of',len(i))
    for c in '你我':
        j=m.id[c]; log('TOKEN',mode,c,'stock %',f'{stock[:,j].mean():.3f}','cut %',f'{cut[:,j].mean():.3f}','D',show(mean(d[:,j]),sign=True),'gains',f'{gain[j]:.3f}','losses',f'{loss[j]:.3f}')
    for mask,name in [(p,'PERSON'),(~p,'complement')]:
        for y,title in [(gain,'gain'),(loss,'loss')]:
            order=y.masked_fill(~mask,-1).argsort(descending=True)[:8].tolist()
            log('TOKENS',mode,name,'mean gross',title,'pp',*[f'{glyph(m.vocab[j])}:{float(y[j]):.4f}' for j in order])
    return [[mode,glyph(c),int(p[j]),float(stock[:,j].mean()),float(cut[:,j].mean()),float(delta[j]),float(gain[j]),float(loss[j])] for j,c in enumerate(m.vocab)]

def main(meta):
    global t,W
    pins(log,'START analysis'); log('analyze.py sha256',sha('analyze.py'),'ADDENDUM.md',sha('ADDENDUM.md'))
    log('Implementation note: first attempt stopped on earlier sampler module cwd assertion before new generation. Identical local sampler copy; gates rerun. No design change.')
    m=load(log); import torch as t
    with t.inference_mode():
        controls(); hits,ids,pos,keep=data(m,meta); p=t.zeros(len(m.vocab),dtype=t.bool); p[m.encode(PERSON)]=True
        models,joint,change=evaluate(m,ids,pos)
        target=print_panels(m,models,hits,keep,p,change)
        W=boot_matrix(int(keep.sum())); log('Paired whole-site bootstrap',BS,'draws, seed',SEED,'n',W.shape[1],'pointwise 95% percentile unless 90% specified; shares in % of mean TV')
        b={}; ri={}; chars=[]
        for mode,probs in models.items():
            b[mode]=triple(mode,target[mode],pos,keep)
            ri[mode]=interactions(mode,probs,joint,ids,keep,p)
            chars.extend(character_report(mode,m,probs,p,keep,target[mode]))
        put_table('characters.tsv',['mode','char','in_P','base_pct','triple_pct','net_pp','gross_gain_pp','gross_loss_pp'],chars)
        for k in ('TV','P','C','B','D','P%','cancel','canB%'):
            log('PAIRED OFF minus ON',k,show(b['OFF'][k]-b['ON'][k],sign=True))
        log('PAIRED OFF minus ON residual D',show(ri['OFF']-ri['ON'],sign=True))
        log('PRIMARY D109',majority(b['ON']['P%']),'majority bar 50%: ON within PERSON %',show(b['ON']['P%']),'OFF',show(b['OFF']['P%']))
    pins(log,'END analysis'); log('CHECKS PASS')

if __name__=='__main__':
    meta=json.loads(Path('ready.json').read_text(encoding='utf8'))
    assert meta['log']==sha('preparation.txt')
    with open('output.txt','w',encoding='utf8',buffering=1) as fp:
        fp.write(Path('preparation.txt').read_text(encoding='utf8'))
        def log(*a):
            print(*a,file=fp)
            if a and a[0] in ('FRESH D109','GATES PASS.','PRIMARY D109','CHECKS PASS','END analysis'): print(*a,flush=True)
        try: main(meta)
        except Exception:
            log(traceback.format_exc()); pins(log,'analysis exception'); raise
