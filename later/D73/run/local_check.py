"""Exploratory localization check, as specified in LOCAL-CHECK.md; run after digest.js with dpy."""
import sys,io
sys.dont_write_bytecode=True
from core import *
from verify import loadwords
from evidence import Receipt
from collections import defaultdict
from contextlib import redirect_stdout

def check():
    m=init(); tab=static(m); corpus=loadwords('confirm-stock.txt',m); assert sha('confirm-stock.txt') in Path('output.txt').read_text()
    print('D73 exploratory LOCAL-CHECK.md sha256',sha('LOCAL-CHECK.md'),'first scored 愛你。 per eligible held-out poem, same data not a new holdout')
    ids=corpus[:,:-1]; prior=ids.roll(1,1); period=ids==m.id['。']; cols=defaultdict(list)
    hit=period&(prior==m.id['你'])&(ids.roll(2,1)==m.id['愛'])&(th.arange(T)>=2); first=hit&(hit.cumsum(1)==1)
    keep=first.any(-1); sites=first[keep]; eligible=ids[keep]; err=0.; assert (sites.sum(1)==1).all()
    print('total qualifying positions',int(hit.sum()),'first per poem',len(eligible),flush=True)
    for sub,here in zip(eligible.split(16),sites.split(16)):
        x,pr,cu,po,a,w=page(m,sub,tab); z=pr+cu+po; edge=lag(T)==1
        only=here[:,:,None]&edge; broad=(sub==m.id['。'])[:,:,None]&edge
        assert (only.sum((1,2))==1).all(); assert (sub[here]==m.id['。']).all()
        y=(z-pr*only).softmax(-1); q=(z-pr*broad).softmax(-1)
        stock=m.forward(sub).exp(); local=run(m,sub,x,y@w)[0]; allstop=run(m,sub,x,q@w)[0]
        before=here.cumsum(1)==0
        err=max(err,checkmax((local-stock)[before]),checkmax((y-q)[here]))
        p=stock[...,0][here]; l=local[...,0][here]; r=allstop[...,0][here]
        for k,v in {'stock':p,'local':l,'allStops':r,'localGain':p-l,'allGain':p-r,'priorDifference':l-r,'absPriorDifference':(l-r).abs(),'positive':(p>l).double()}.items(): cols[k].append(v)
    print('earlier output + selected routing max error %.4g'%err)
    res=Receipt(len(eligible),730914); res.seal(cols,'local.tsv')
    for key in cols:
        v=res.report(key); print('LOCAL display %s percent-scale %.2f [%.2f, %.2f]'%(key,*(100*x for x in v)))
    hashgate('end')
if __name__=='__main__':
    out=io.StringIO()
    with redirect_stdout(out): check()
    print(out.getvalue()); assert 'D73 exploratory LOCAL-CHECK' not in Path('output.txt').read_text()
    with open('output.txt','a') as f: f.write(out.getvalue())
