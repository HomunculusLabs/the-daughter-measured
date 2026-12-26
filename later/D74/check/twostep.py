import sys
sys.dont_write_bytecode=True
from basis import *
from contextlib import redirect_stdout
# A row j is a prefix through j-1 with 愛 at j, replacing the diagonal of
# the original attention matrix and keeping all earlier columns. Ignore j=0.
i=t.arange(T); future=i[None,:]>i[:,None]

def force_scores(old,alt,head,index):
    query=mat(alt,head,'q')/math.sqrt(w)
    # For each source only its current half differs AT the changed diagonal;
    # the predecessor contribution is exactly the old page's previous column.
    prv,own=mat(old,head,'k').chunk(2,-1)
    s=query[:,:,half:]@own.transpose(1,2)
    s[:,i,i]=(query[:,:,half:]*mat(alt,head,'k')[:,:,half:]).sum(2)
    s[:,:,1:]+=query[:,:,:half]@prv[:,:-1].transpose(1,2)
    return (s+W['position.'+str(index)][:T,:T]).masked_fill(future,-t.inf)

def write(old,alt,head,index):
    a=force_scores(old,alt,head,index).softmax(2)
    planted=a[:,i,i,None]*ov(alt,head); a[:,i,i]=0.
    return a@ov(old,head)+planted

def read_pair(seq):
    old=m.embed[seq]; alt=m.embed[A].expand_as(old); h=norm(old); g=norm(alt)
    m1=bottom(seq)[0]
    p1=block(alt+write(h,g,H00,0)+write(h,g,H01,1),0)
    h,g=norm(m1),norm(p1)
    def both(head,index):
        return m._scores(h,head,index).softmax(2)@ov(h,head),write(h,g,head,index)
    x,xp=both(H10,0); y,yp=both(H11,1)
    select=[]; finish=[]; worst=0.
    for off in (False,True):
        a=norm(block(m1+y+(0 if off else x),1)); b=norm(block(p1+yp+(0 if off else xp),1))
        unforced=draw(mix(project(a),m._scores(a,'pointer',2),seq).log()); select.append(unforced[:,:-1,A])
        ptr=force_scores(a,b,'pointer',2).exp(); vocab=project(b).exp()
        vocab[:,:,A]+=ptr[:,i,i]; ptr[:,i,i]=0
        vocab.scatter_add_(2,seq[:,None,:].expand_as(ptr),ptr)
        forced=draw(vocab.log()); finish.append(forced[:,1:,Y]); naturally=seq==A
        if naturally.any(): worst=max(worst,(forced[naturally]-unforced[naturally]).abs().max().item())
        if check:
            model=load(threads=1)
            if off: model.W[H10+'.o'].zero_()
            for at in [1,8,45,61,79]:
                prefix=seq[:5,:at+1].clone(); prefix[:,-1]=A
                control=draw(model.forward(prefix)[:,-1,:]); worst=max(worst,(forced[:5,at]-control).abs().max().item())
    return t.stack([(select[j%2]*finish[j//2]).sum(1) for j in range(4)],1),worst

def verify():
    global check
    worst=0.; scores=t.empty(N,8)
    for num,name in enumerate(['stock','cut']):
        vals=[]
        for n,seq in enumerate(ids(texts(name))[:,:T].split(24)):
            check=(n==0); estimates,err=read_pair(seq); worst=max(worst,err); assert worst<1e-8
            vals.append(estimates)
            if n%24==0: print(name,'block',n,'max discrepancy',worst,clock())
        scores[:,num::2]=t.cat(vals)
    c=coef(3); marginal=scores@c
    assert (scores[:,7]-scores[:,0]-marginal.sum(1)).abs().max()<1e-10
    print('79 possible starts per poem,',N*(T-1),'per arm; forced vs exact stock, in-memory cut & natural controls',worst)
    for j,r in enumerate(avg(scores).T): print('mixed expected',f'{j:03b}',ci(r))
    print('expected change',ci(avg(scores[:,7]-scores[:,0])))
    for name,r in zip(['page','choose 愛','complete 你'],avg(marginal).T): print(name,ci(r))
with open('twostep.log','w',buffering=1) as f,redirect_stdout(f):
    from sensitivity import robustness
    report_start(); robustness(); verify(); report_end(); print('TWOSTEP COMPLETE')
print('TWOSTEP COMPLETE',clock())
