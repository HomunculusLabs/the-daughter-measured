"""D156-v: full log-domain recurrence over descending grid. No D156 imports.
The primary audit matches D36's double-precision Phi difference even in the tails.
"""
import sys
sys.dont_write_bytecode=True
from common_v import *
import torch

def refit(seq,real=False,mirror=False):
    # Largest counts first, so prefix scan in this indexing allows nonincreasing paths.
    support=list(range(1,101))
    while support[-1]<1300:support.append(1.01*support[-1])
    grid=torch.tensor(support[::-1],dtype=torch.float64)
    lg=torch.maximum(grid.reciprocal(),torch.tensor(.01,dtype=torch.float64)).log()
    y,back=torch.unique(torch.tensor(seq[8:],dtype=torch.float64),return_inverse=True); y=y[:,None]
    diff=y-grid
    neg=(diff<0)/grid;pos=((diff>0)&(diff<=grid))/grid
    def best(start):
        a,d=start; pl,ph=.12,.02; previous=None
        def evaluate(params,updates=False):
            par=torch.tensor(params,dtype=grid.dtype)[:,:,None]
            sd=(par[:,0]*grid+(par[:,1]*grid).square()).sqrt()[:,None,:]
            # Primary: exactly D36's definition. Optional diagnostic avoids large positive tails subtracting near-ones.
            x=-diff.abs() if mirror else diff
            norm=lambda z:torch.erfc(z/(-sd*math.sqrt(2)))*.5
            core=norm(x+.5)-norm(x-.5)
            mix=core*(1-pl-ph)+pl*neg+ph*pos
            ell=(mix.log()+lg)[:,back,:].transpose(0,1)
            # w[j] = log sum of prefix weights ending exactly at j
            w=ell[0];pre=[]
            for r in ell[1:]:
                if updates:pre.append(w)
                w=w.logcumsumexp(-1)+r
            ll=w.logsumexp(-1)
            if not updates:return ll.tolist()
            # Posterior marginal at each site: prefix times all admissible extensions.
            pre.append(w);suffix=torch.zeros_like(w); posterior=[]
            for site in reversed(range(len(ell))):
                posterior.append((pre[site]+suffix).softmax(-1)[0])
                suffix=(ell[site]+suffix).flip(-1).logcumsumexp(-1).flip(-1)
            weight=torch.stack(posterior[::-1]); low=(pl*neg/mix[0]).nan_to_num()[back]; high=(ph*pos/mix[0]).nan_to_num()[back]
            return [(weight*x).sum(-1).mean().item() for x in (low,high)]
        for it in range(8):
            jumps=[.5,.7,1,1.4,2] if it<2 else [.75,.87,1,1.15,1.33]
            candidate=[]
            for op in range(3):
                for k in jumps:
                    if op and k==1:continue
                    e=min(a*k,.9) if op!=1 else a
                    s=d if op==0 else max(.001,d*k if op==1 else d/k)
                    if (e,s) not in candidate:candidate.append((e,s))
            score=evaluate(candidate); win=score.index(max(score));a,d=candidate[win]
            l,h=evaluate([(a,d)],True);l,h=max(l,.0001),max(h,.0001)
            stop=previous is not None and abs(previous-score[win])<.02 and abs(l-pl)<.002
            pl,ph=l,h;previous=score[win]
            if stop:break
        ll=evaluate([(a,d)])[0]
        return ll, a+14*d*d, pl, ph, a,d
    fits=[best((.05,.03))]
    if real:fits.extend(best(s) for s in ((.02,.06),(.2,.01)))
    elif fits[0][2]>.2:fits.extend(best(s) for s in ((.15,.03),(.1,.06),(.3,.02)))
    return (max(fits,key=lambda a:a[0]),fits[0])

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    assert 'COMPLETE' in Path('replay.txt').read_text(); inputs=json.loads(Path('vinputs.json').read_text())
    fail=json.loads((A/'failure_x.json').read_text())
    src=(D/'analyze.py').read_text().splitlines();original={'torch':torch,'math':math,'F64':torch.float64}
    assert sha(D/'analyze.py')=='dacdf143866dc50fd5161931359a42da96a5a45ea86f654b94e664d6b99f4500'
    exec('\n'.join(src[693:780]),original)
    check=original['fit_safe'](fail[8:]); print('D36 original fit_safe extreme V',check['v14'],'ll',check['ll']);assert not math.isfinite(check['ll'])
    errors=[];anchors=[];retry=[];alldiff=[]
    for label,seq,v,ll in inputs:
        actual,basic=refit(seq,label=='actual')
        if label=='actual':
            assert basic[2]<=.2 and abs(v-basic[1])<1e-8
            print('Real fit_safe %.8f archive best %.8f LL %.9f'%(basic[1],actual[1],actual[0]))
        if seq==fail:
            ll=float(re.search(r'Repaired extreme case .* V \S+ ll (\S+)',(A/'output.txt').read_text())[1])
            print('Extreme all-log',actual,'LL error',abs(ll-actual[0]))
            check2=refit(seq,mirror=True)[0];print('Verifier-only: re-evaluating normal mass via reflected tails instead of original finite-precision emission (not the registered scorer):',check2)
        dv=abs(actual[1]-v);delta=abs(ll-actual[0]) if ll is not None else None
        print(label,'V',actual[1],'dV',dv,'dLL',delta)
        if label.startswith('anchorD'):anchors.append(dv)
        if label.endswith('retry'):retry.append(dv)
        alldiff.append(dv)
        if not (dv<1e-8 and (delta is None or delta<1e-8)):errors.append(label)
    print('V log-space reruns',len(inputs),'max discrepancy',max(alldiff),'D36 anchors',len(anchors),max(anchors),'retry rows',len(retry),max(retry),'errors',errors)
    assert not errors and len(retry)==8 and len(anchors)==29
if __name__=='__main__':save('refit.txt',main)
