"""Independent numerical check of the two cut1 premises, not a rerun of D27."""
import sys
sys.dont_write_bytecode=True
from lab import init,end,Path,log,sha,torch,boot,age,ref,show,pos,T,TEMP,BOOT

m=init('1 | prior check')
prior=Path('../20261225-burn-D27-repl.cut1')
text=(prior/'output.txt').read_text(encoding='utf8'); path=prior/'fresh-on.pt'
log('D27-repl.cut1',prior,'fresh-on.pt sha256',sha(path),'output.txt sha256',sha(prior/'output.txt'))
assert 'fresh on ledger sha256 '+sha(path) in text
z=torch.load(path,map_location='cpu',weights_only=True)
ids=z['poems']; n=len(ids)
assert ids.shape==(5000,T+1) and (ids[:,0]==0).all() and (ids!=1).all()
for i in [0,1,100,1342,2999,4999]:
    assert m.encode(m.generate('~',T,temperature=TEMP,seed=627270001+i))==ids[i].tolist()
log('stock generate path checks 6/6 with original seed offsets, not a full draw audit')
x=ids[:,:-1]; mask=(age(x)>=41)&(x==m.id['。']); row,col=mask.nonzero(as_tuple=True)
# Causal teacher forcing on every archived poem with at least one eligible prefix.
# Each eligible t is weighted equally. The saved forecasts serve only as checks.
prob=[]; maxerr=0.
for batch in torch.unique(row).split(32):
    s,d,o,g,cp,_=ref(m,x[batch]); h=mask[batch]
    assert (cp.triu(1)==0).all()
    prob.append(torch.stack([a[:,:,0][h] for a in (s,d,o)],1))
    for val,truth in [(s[:,:,0],z['p'][batch,:,0]),(o[:,:,0],z['q'][batch,:,0]),(g,z['budget'][batch])]:
        maxerr=max(maxerr,float((val[h]-truth[h]).abs().max()))
log('same prefixes n=',len(row),'in poems',len(torch.unique(row)),'of',n,'S,O forecast and budget max abs error vs archive',f'{maxerr:.3e}')
assert maxerr<1e-9
w=boot(n,627276001)
log('paired bootstrap seed 627276001 n_boot',BOOT,'95% marginal percentile intervals')
def agg(r,fields):
    u=torch.zeros(n,fields.shape[1]+1)
    u.index_add_(0,r,torch.cat((fields,torch.ones(len(fields),1)),1))
    out=w@u
    return (out[:,:-1]/out[:,-1:]).T
S,D,O=agg(row,torch.cat(prob))
hold=(O-D)/(O-S)
log('old stock late 。 mean P(~) percent S D O',*(show(a*100,2) for a in (S,D,O)),'retained',show(hold,3))
# Independent version of the punctuation edit, operate directly on tokens.
gen=torch.Generator().manual_seed(627276002); edits=[]; who=[]; excluded=[0,0,0]
lf=m.id['\n']; dot=m.id['。']; space=m.id[' ']
for i,h in enumerate(mask):
    ts=h.nonzero().flatten()
    if not len(ts): excluded[0]+=1; continue
    t=int(ts[torch.randint(len(ts),(),generator=gen)])
    a=ids[i,:t+1].tolist(); last=t-a[::-1].index(0)
    stops=[k for k in range(last+1,t) if a[k]==dot]
    if not stops: excluded[1]+=1; continue
    b=[]; j=0; valid=True
    for k in stops:
        b+=a[j:k+1]+[-1]; j=k+1
        while a[j] in (lf,space): j+=1
        if a[j]==dot: valid=False; break
    if not valid: excluded[2]+=1; continue
    b+=a[j:]
    assert len(b)<=m.c['period'] and b[-1]==dot
    who.append(i)
    edits.extend([[v if v!=-1 else repl for v in b] for repl in (0,lf)])
log('edited pairs',len(who),'seed 627276002; excluded no-late/no-prior/adjacent',*excluded)
# Causal padding is strictly to the right of the scored endpoint.
values=[]
for j in range(0,len(edits),32):
    seq=edits[j:j+32]; b=len(seq); final=torch.tensor(list(map(len,seq)))-1
    width=int(final.max())+1; inp=torch.tensor([a+[0]*(width-len(a)) for a in seq])
    s,d,o,*_=ref(m,inp)
    def last_read(z): return z[torch.arange(b),final][:,[0,lf]]
    values.append(torch.stack([last_read(s)-last_read(o),last_read(d)-last_read(o)],1))
effects=agg(torch.tensor(who),torch.cat(values).view(len(who),8)).view(2,2,2,-1)*100
flips=[]; stronger=[]
for i,reader in enumerate(('S','D')):
    ((at,al),(bt,bl))=effects[:,i]
    flip=pos(at) and pos(-bt); both=flip and pos(bl) and pos(bl-al)
    log(reader,'minus O (pp) on ~ / LF edits: closure',show(at,2),show(bt,2),'LF',show(al,2),show(bl,2),'LF contrast',show(bl-al,2),'flip',flip,'stronger',both)
    flips.append(flip); stronger.append(both)
match=[show(hold,3) in text, f'used poems {len(who)} ' in text,
       *(show(v,2) in text for v in effects[:,1].reshape(-1,BOOT+1)),
       *(show(v,1) in text for v in effects[:,0].reshape(-1,BOOT+1))]
log('original precision value+interval or count matches',sum(match),'/',len(match),match)
passed=all(match) and flips==[True,False] and stronger==flips and f'{hold[0]:.3f}'=='0.925'
log('D27-repl.cut1 two premises', 'REPRODUCED' if passed else 'DISCREPANCY')
end(); log('ANCHOR COMPLETE')
