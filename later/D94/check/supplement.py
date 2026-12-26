"""D94-v auxiliary KL and post-replication specificity check. dpy supplement.py"""
import sys,hashlib
from pathlib import Path
sys.dont_write_bytecode=True
base=Path('independent.py').read_bytes()
assert hashlib.sha256(base).hexdigest()=='be64d6fe7841ea37778151bae95cd552b3f7217a7b0c6b6bf3e2c28e581adb26'
# Use only this verifier's independent function definitions, redirecting their log.
src=base.decode().replace("log=Path('independent.txt')", "log=Path('supplement.txt')").split("if __name__=='__main__':")[0]
exec(compile(src,'<verifier-lib>','exec'))
say('D94-v supplementary audit, 2026-12-25; before',digest(weights)); assert digest(weights)==expected
try: net=load(threads=1)
except Exception as exc: say('blocked:',repr(exc));raise
assert torch.get_num_threads()==1 and net.embed.device.type=='cpu'
A,B,T,flags=acquire(net);del B
ma=A.x.double().mean(0).float(); xt=T.x-ma; x=(A.x-ma).double()
e,U=torch.linalg.eigh((x.T@x)/N)
for family,seed in [('iso-0',9470),('cov-0',9480)]:
    g=torch.randn(M,D,dtype=double,generator=rng(seed))
    if family=='cov-0':g=(g*e.sqrt())@U.T
    d=unit(g.float()); pred=ma+pursue(xt,d)@d
    total=0.
    for rows,rec,lp in zip(T.rows.split(16),pred.view(P,L,D).split(16),T.lp):
        comp=torch.cat([T.prompt.expand(len(rows),1,D),rec.double()],dim=1)
        y=readout(net,rows,comp)[:,1:]
        total+=float((lp.exp()*(lp-y)).sum())
    say(f'Supplement {family} KL={total/N:.6f}')
# No state information: represent each of the most frequent 256 fit ids as one indicator.
# Pearson for two indicators via the four-cell counts, no activation observations needed.
counts=[s.ids.bincount(minlength=V) for s in (A,T)]
train=counts[0]; hot=train.argsort(descending=True,stable=True)[:256]
labels=flags.T.bool(); positives=labels.double()@train.double()
valid=(positives>=.005*N)&(positives<=.995*N)&((labels[:,train>=20].sum(1))>=3)
labels=labels[valid].double()
def onehot_r(cards,c):
    ptag=(cards@c.double())[:,None]/N; pid=(c[hot].double()/N)[None,:]
    joint=cards[:,hot]*pid
    return ((joint-ptag*pid)/(ptag*(1.-ptag)*pid*(1.-pid)).sqrt()).nan_to_num()
def macro(cards):
    chosen=onehot_r(cards,counts[0]).argmax(1,keepdim=True)
    return onehot_r(cards,counts[1]).gather(1,chosen).mean()
observed=macro(labels)
from collections import defaultdict
sizes=defaultdict(list)
for j,n in enumerate(train.tolist()): sizes[n.bit_length()].append(j)
groups=[torch.tensor(sizes[bitlen]) for bitlen in sorted(sizes)]
stream=rng(9490); dist=[]
for repeat in range(199):
    ids=torch.arange(V)
    for g in groups: ids[g]=g[torch.randperm(len(g),generator=stream)]
    dist.append(macro(labels[:,ids]))
dist=torch.stack(dist)
say(f'Post-replication specificity, 256 one-hot: real={observed:.5f} shuffle mean={dist.mean():.5f} shuffle 95th={dist.quantile(.95):.5f} >=real={int((dist>=observed).sum())}/199 clears own shuffle bar={bool(observed>dist.quantile(.95))}')
say('After supplement',digest(weights)); assert digest(weights)==expected
log.close()
