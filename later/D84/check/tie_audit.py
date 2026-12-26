"""Follow up any nonidentical raw ranks. dpy tie_audit.py (also runs stress.py)."""
import sys
sys.dont_write_bytecode=True
from recalc import group,rank
import circuit as v
from intake import weightcheck,load,record,now,table,corpus,lists,wd,checksum
import torch,runpy

def check(name,rows,census):
    eye=torch.eye(256,dtype=torch.bool);order=[];buf=[];ever=torch.zeros(256,dtype=torch.bool)
    for ii,strings in group(rows):
        window,_=v.preceding(strings);t=v.endpoint(window,'~');c=v.endpoint(window,'。')
        order.extend(ii);buf.append(v.paired(t,c,v.simple,eye));ever|=(t.act!=c.act).any(dim=0)
    raw=torch.cat(buf)[torch.tensor(order).argsort()];score,ids=rank(raw)
    reported=[int(census[k][name+'_rank']) for k in v.units];actual=[ids.index(j)+1 for j in range(256)]
    diffs={j for j in range(256) if reported[j]!=actual[j]}
    field='score' if name=='primary' else 'discovery_score'
    assert sorted(reported)==list(range(1,257))
    published=[float(census[k][field]) for k in v.units]
    changed=[(v.units[j],reported[j],actual[j],float(score[j]*100),published[j]) for j in diffs if ever[j]]
    assert all(abs(float(score[j]*100)-published[j])<.50001e-6 for j in ids)
    record(now(),name,'raw rank disagreements',len(diffs),'units with exactly unchanged ReLU on every page',int((~ever).sum()),'rank changes on units ever changing',len(changed),changed[:10])
    record(name,'largest identity-patch absolute mean pp %.4g'%float(score[~ever].abs().max()*100),'largest identity-patch page effect %.4g'%float(raw[:,~ever].abs().max()),'all differing ranks published at zero?',all(published[j]==0 for j in diffs))
    assert all(not ever[j] and published[j]==0 and abs(float(score[j]))<1e-12 for j in diffs)
    assert not set(ids[:8]+ids[-8:])&diffs
    return diffs

if __name__=='__main__':
    torch.set_grad_enabled(False);record(now(),'Rank diagnostic source',checksum(wd/'tie_audit.py'),'audit addendum',checksum(wd/'PREREG.md'))
    weightcheck('before rank diagnostic');v.setup(load(threads=1));a,b,i,p,n=lists(*corpus());census={r['unit']:r for r in table('neurons')}
    d=check('discovery',a[:512],census);f=check('primary',p,census)
    record('Differing rank rows in either sample:',len(d|f),'all identity patches; no change to either top or bottom eight. Ignore ordinal differences among zero effects.')
    weightcheck('after rank diagnostic');runpy.run_path('stress.py',run_name='__main__')
