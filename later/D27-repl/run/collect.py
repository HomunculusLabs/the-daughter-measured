"""Construct seed-level sufficient statistics; no pooling across seeds or interval estimation here."""
import sys
sys.dont_write_bytecode=True
import re
from support import *

PERIOD_BANDS={'late':(41,79),'early':(1,5),'6..10':(6,10),'11..20':(11,20),'21..40':(21,40),'all':(1,79)}
PAIR_BANDS=((1,2),(3,5),(6,10),(11,20),(21,40),(41,80))

def by_poem(who,v=None):
    return torch.bincount(who,weights=v.double() if v is not None else None,minlength=M)

def clocks(m,data,arm,s):
    # Sum first, average later: no equal weighting of short and long pages.
    page=data['ids']; x=page[:,:-1]; y=page[:,1:]
    mark,stop,you,love,_,_=targets(m)
    d=depth(x)
    hit=(x==love)&(y==you)
    s[arm+'hits']=hit.sum(1)
    s[arm+'tilde']=(y==mark).sum(1)
    s[arm+'first40']=(y[:,:40]==mark).any(1)
    # Hit distance is that of the FIRST token; the slot for a ~ belongs to its ending stanza.
    starts=torch.nn.functional.pad(hit[:,1:],(0,1))
    assert (starts.sum(1)==hit.sum(1)).all()
    for a,b in PAIR_BANDS:
        slots=(d+1>=a)&(d+1<=b)
        s[arm+'slots'+str(a)]=slots.sum(1)
        s[arm+'starts'+str(a)]=(slots&starts).sum(1)
    for label,(a,b) in PERIOD_BANDS.items():
        at=(x==stop)&(d>=a)&(d<=b)
        key=arm+label
        s[key+'n']=at.sum(1)
        s[key+'obs']=(at&(y==mark)).sum(1)
        if 'pred' in data:
            for r in range(2):
                s[key+str(r)]=(data['pred'][:,:,r,0]*at).sum(1)
    if 'pred' not in data: return
    read=data['pred']
    for label,mask in [('period',x==stop),('love',x==love)]:
        s[arm+label+'n']=mask.sum(1)
        for ci in range(3):
            s[arm+label+str(ci)]=((read[:,:,0,ci]-read[:,:,1,ci])*mask).sum(1)
    for r in range(2):
        s[arm+'entry'+str(r)]=read[:,:-1,r,3].sum(1)
        s[arm+'exit'+str(r)]=(read[:,:,r,2]*(x==love)).sum(1)

def swaps(m,data,seed,s):
    # Regex on the decoded running stanza handles empty, single and repeated separators alike.
    x=data['ids'][:,:K]
    elig=(depth(x)>=41)&(x==m.id['。'])
    stream=gen(seed)
    selected=[]; edits=[[],[]]; omit=[0,0,0]
    for j,mask in enumerate(elig.tolist()):
        positions=[t for t,valid in enumerate(mask) if valid]
        if not positions:
            omit[0]+=1; continue
        t=positions[torch.randint(len(positions),(),generator=stream).item()]
        text=m.decode(x[j,:t+1].tolist())
        left,sep,right=text.rpartition('~')
        assert sep=='~' and right.endswith('。')
        if '。' not in right[:-1]:
            omit[1]+=1;continue
        if re.search('。[ \\n]*。',right):
            omit[2]+=1;continue
        selected.append(j)
        for k,symbol in enumerate(('~','\n')):
            new=left+sep+re.sub('。[ \\n]*','。'+symbol,right[:-1])+'。'
            edits[k].append(torch.tensor(m.encode(new)))
        assert len(edits[0][-1])==len(edits[1][-1])<=128
    idx=torch.tensor(selected)
    s['sw_n']=by_poem(idx)
    say('swap selection seed',seed,'used',len(selected),'omitted no late/no prior/adjacent',*omit)
    for pages,tag in zip(edits,['tilde','newline']):
        delta=[]
        for lo in range(0,len(pages),48):
            ps=pages[lo:lo+48]
            # Right padding; evaluate ONLY the last actual token of each prefix.
            batch=torch.nn.utils.rnn.pad_sequence(ps,batch_first=True)
            last=torch.tensor([len(p)-1 for p in ps]); row=torch.arange(len(ps))
            cache={}
            raw=m.forward(batch,cache)[row,last].exp()
            unp=raw.scatter_add(1,batch,-cache['copy'][row,last])
            assert unp.min()>0
            diff=cool(raw)-cool(unp)
            delta.append(diff[:,[0,m.id['\n']]])
        for col,what in enumerate(('close','line')):
            s[tag+what]=by_poem(idx,torch.cat(delta)[:,col])

def pointer(m,data,s,fresh):
    x=data['ids'][:,:-1]
    stop=m.id['。']
    rows,times=torch.where(x==stop)
    cp=data['pointers']
    assert cp.shape==(len(rows),K)
    ix=torch.arange(K)
    z=x[rows]
    valid=ix<=times[:,None]
    after=torch.nn.functional.pad(z[:,:-1]==stop,(1,0))&valid
    onmark=(z==0)&valid
    n=after.sum(1); nt=(onmark&after).sum(1)
    both=(nt>0)&(n>nt)
    pos=m.W['position.2'][times,:K].exp()
    s['mixed']=by_poem(rows[both])
    for label,mass in [('score',cp),('geom',pos)]:
        den=(mass*after).sum(1)
        num=(mass*(after&onmark)).sum(1)
        s[label]=by_poem(rows[both],num[both]/den[both])
    ages=depth(x)[rows,times]
    ptilde=data['tildecopy']; budget=data['budget']
    s['everycopy']=budget.sum(1);s['everytilde']=ptilde.sum(1)
    for label,(a,b) in PERIOD_BANDS.items():
        use=(ages>=a)&(ages<=b)
        who=rows[use]; ok=use&(n>0)
        s[label+'cand']=by_poem(rows[ok])
        s[label+'matchmark']=by_poem(rows[ok],nt[ok]/n[ok].double())
        s[label+'total']=by_poem(who,budget[rows[use],times[use]])
        s[label+'mark']=by_poem(who,ptilde[rows[use],times[use]])
    # For every late period, recombine surviving COPY MASS with unmodified vocabulary mass.
    late=ages>=41
    row=rows[late]; clock=times[late]; ids=z[late]; copy=cp[late]
    v=data['base']; a=data['pred'][row,clock,0,0]; b=data['pred'][row,clock,1,0]
    def score(c): return cool(v.scatter_add(1,ids,c))[:,0]
    err=max(float((score(copy)-a).abs().max()),float((score(copy*0)-b).abs().max()))
    assert err<1e-9
    dest=(~onmark[late])&after[late]
    pool=valid[late]&(~onmark[late])&(~after[late])
    unfilled=(dest.sum(1)-pool.sum(1)).clamp_min(0)
    # Stable ties go to the earliest available position.
    order=torch.argsort(torch.where(pool,-copy,torch.inf),stable=True,dim=1)
    remove=pool&(order.argsort(dim=1)<dest.sum(1,keepdim=True))
    assert torch.equal(remove.sum(1)+unfilled,dest.sum(1))
    say('deletion check: max recomposition error',f'{err:.3e}','short controls',int((unfilled>0).sum()),'missing slots',int(unfilled.sum()))
    for label,mask in [('delete',dest),('heavy',remove)]:
        s[label]=by_poem(row,score(torch.where(mask,0.,copy)))
        s[label+'budget']=by_poem(row,(copy*(~mask)).sum(1)/(v.sum(1)+(copy*(~mask)).sum(1)))
    s['short']=by_poem(row,(unfilled>0))
    if fresh:
        from rotate import disrupt
        cols=disrupt(v,copy,ids,clock,after[late],data['cues'])
        for label,val in cols.items(): s[label]=by_poem(row,val)

def collect(m,prefix,fresh):
    s={'one':torch.ones(M,dtype=DT)}
    for arm in ARMS:
        path=prefix+'-'+arm+'.pt'
        say('reading',path,'sha256',digest(path))
        data=take(path)
        clocks(m,data,arm,s)
        if arm=='on':
            pointer(m,data,s,fresh)
            swaps(m,data,322792011 if fresh else 20261226,s)
        del data
    return s
