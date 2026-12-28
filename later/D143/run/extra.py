"""Post-verdict fixed-page checks. dpy extra.py after analyze.py. No new model paths."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib, json
import analyze as A
from analyze import G,t,sha

log=Path('output.txt'); marker=b'EXPLORATORY D143 (extra.py)'
base=log.read_bytes().split(b'\n'+marker)[0]
assert base.endswith(b'DONE D143 REFUTED\n') and G.prereg()==G.REG
orig='835551f79e25c052889bd0b356f8bba5d5bc0ace9a822cbe14f519cff3ed3233'
hash1=hashlib.sha256(base).hexdigest()
assert sha(G.WEIGHT)==G.SHA
meta=json.loads(Path('sampling.json').read_text()); assert meta['n']==128
cfg=Path(G.WDIR)/'config.json'; assert sha(cfg)==meta['config']
voc=json.loads(cfg.read_text())['vocab']; target=t.tensor([voc.index(u) for u in '花聲'])
rows={'shared':[],'free':[]}
for f,check in meta['parts'].items():
    assert sha(f)==check and check.encode() in base
    for k,v in t.load(f,map_location='cpu',weights_only=True).items(): rows[k].append(v)
x,h,_=(t.cat(x,1) for x in zip(*rows['shared']))
f=t.cat([u[1] for u in rows['free']],1)
wt=A.weights(64,True); wfree=A.weights(128,False)
info=[marker.decode()+': same-page relative odds and influence, no verdict weight.',
      'Original run sha256 '+orig+'; current primary sha256 '+hash1+' (original='+str(orig==hash1)+').',
      'sha256 extra.py '+sha(__file__)+' amended PREREG.md '+sha('PREREG.md')]
def show(s): info.append(s)
def eff(u): return u[...,0]-u[...,1:].mean(-1)
def interval(z,scale=100):
    pt,lo,hi=float(z[0])*scale,*A.ci(z*scale)
    return f'{pt:+.5f} [{lo:+.5f}, {hi:+.5f}]'
show('At step 41 on shared ON donor pages with neither word previously present, log ratio log(P(花)/P(聲)) under 春 minus mean log ratio under 夏秋冬. Retain the eligible fraction when bootstrapping (4000 original-block draws).')
for a,arm in enumerate('BFN'):
    pages=x[:,:,:,a,:,:40]; assert (pages==pages[:,:,:1,:1]).all()
    keep=~t.isin(pages[:,:,0,0],target).any(-1); n=int(keep.sum()); idx=keep.flatten().double()
    lp=h[:,:,:,a,:,40,:].log()
    lr=lp[...,0]-lp[...,1]
    mx=float((lr[:,:,0]-lr[:,:,1]).abs()[keep].max()); assert mx<1e-9
    on=eff(lr[:,:,0]); plus=int((on[keep]>0).sum())
    def calc(u):
        v=u.flatten()*idx
        return t.cat([(v.sum()/idx.sum()).view(1),(wt@v)/(wt@idx)])
    z=calc(on); lo,hi=A.ci(z.exp())
    show(f'{arm}: {n}/512 pages; spring log contrast {interval(z,1)} nats, geometric ratio {z[0].exp():.5f} [{lo:.5f}, {hi:.5f}]; positive {plus}/{n} ({100*plus/n:.2f}%); max ON vs OFF log ratio error {mx:.4g}.')
    for i,w in enumerate('花聲'):
        d=calc(eff(h[:,:,0,a,:,40,i])); show(f'  same {arm} pages {w} ON Δ {interval(d)} pp')
show('Delayed 花 step 41 spring advantage; free equal halves j=0..63 vs 64..127. Both half intervals use donor-stratified resamples for comparability. Largest change = max absolute leave-one-block change, reweighting within frame (shared: within frame × donor).')
for p,ptr in enumerate(('ON','OFF')):
    for name,arr,mat,strata in [('first',f[:,:64],wt,4),('second',f[:,64:],wt,4),('free',f,wfree,1),('shared',h,wt,4)]:
        v=eff(arr[:,:,p,1,:,40,0]); delta=t.cat([v.mean().view(1),mat@v.flatten()])
        by=v.reshape(8,-1,strata); change=(by-by.mean(1,keepdim=True)).abs().max()/(by.shape[1]-1)/(8*strata)
        show(f'{ptr} {name:<7s} Δ {interval(delta)} pp, max absolute single-block influence {change*100:.5f} pp')
assert sha(G.WEIGHT)==G.SHA
show('PASS original primary prefix preserved, weight sha256 '+G.SHA)
section=('\n'+'\n'.join(info)+'\n').encode()
if marker not in log.read_bytes():
    with log.open('ab') as fp: fp.write(section)
assert log.read_bytes()==base+section
print(section.decode())
