"""D119, post-result one-route probe. Run with dpy after analyze.py. See SUPPLEMENT.md."""
import sys
sys.dont_write_bytecode=True
import analyze as a
from contextlib import redirect_stdout
from pathlib import Path
import torch
import torch.nn.functional as F

PAIRS=[('first','otherWordRows'),('fromSign','fromWord'),('oneBackSign','otherWrites')]

def batch(ids):
    r=a.Read(ids); raw=m.embed[ids]; h=a.norm(raw)
    is_sign=a.sign_vocab[ids]; word=~is_sign
    prev=F.pad(ids[:,:-1],(1,0),value=1)
    first=(word & a.sign_vocab[prev])[...,None]
    name='layers.0.heads.0'
    att=m._scores(h,name,0).softmax(-1)
    vv=(h @ W[name+'.v'].T) @ W[name+'.o'].T
    total=att @ vv
    signs=att @ (vv*is_sign[...,None])
    alpha=F.pad(att.diagonal(offset=-1,dim1=1,dim2=2),(1,0))
    prevwrite=F.pad(vv[:,:-1],(0,0,1,0))*alpha[...,None]
    immediate=prevwrite*first
    remove={'base':torch.zeros_like(total),'all':total,'first':total*first,'otherWordRows':total*(~first),
            'fromSign':signs,'fromWord':att @ (vv*word[...,None]),'oneBackSign':immediate,
            'otherWrites':total-immediate,'oneBackWord':prevwrite*(~first)}
    for key,token in [('viaPeriod',a.dot),('viaTilde',a.tilde),('viaLF',a.newline)]:
        remove[key]=immediate*(prev==token)[...,None]
    remove['viaOther']=immediate-remove['viaPeriod']-remove['viaTilde']-remove['viaLF']
    for u,v in PAIRS:a.gate('sum '+u,(remove[u]+remove[v]-total).abs().max())
    pre=raw+total+a.head(h,0,1)
    # All edits are confined to word *receivers*. Signs, including every period, stay intact here.
    vals={k:a.norm(a.mlp(pre-delta*word[...,None],0)) @ W['layers.1.heads.0.v'].T for k,delta in remove.items()}
    stock=r.bank['N']; w=r.bank['W']
    a.gate('all values vs W donor',(vals['all']-w.v[0]).abs().max())
    a.gate('base values vs stock',(vals['base']-stock.v[0]).abs().max())
    d={}
    for q in [0,1]:
        cur=r.bank['SW' if q else 'N']
        # Stock earlier keys, but current row (including self) from chosen q.
        aa=r.scores(r.project(r.take(cur.h),0),stock,0).softmax(-1)
        selfmass=aa.gather(2,r.j[...,None]);aa=aa.scatter(2,r.j[...,None],0.)
        selfval=selfmass*r.take(cur.v[0]);other=r.writes(cur,stock,1)[0]
        def read(write):
            x=r.take(cur.x)+write+other
            z=a.norm(a.mlp(x,1)); logits=z @ m.unembed.T+r.bias
            scores=r.scores(r.project(z,2),stock,2)
            both=torch.cat((logits,scores),dim=-1).softmax(-1)
            y=both[:,:,a.target]+both[:,:,384:] @ r.target_slots
            return y[r.valid]
        out={key:read(((aa @ values)+selfval) @ W['layers.1.heads.0.o'].T) for key,values in vals.items()}
        reference=r.writes(cur,w,0)
        a.gate('whole effect vs V0-only W patch',(out['all']-read(reference[4])).abs().max())
        a.gate('base vs no earlier paths',(out['base']-read(reference[0])).abs().max())
        d[q,'level']=out['base']
        for key,val in out.items():d[q,key]=val-out['base']
        for u,v in PAIRS:
            for x,y in [(u,v),(v,u)]:d[q,'share_'+x]=(d[q,'all']+d[q,x]-d[q,y])/2
            a.gate('order split '+u,(d[q,'share_'+u]+d[q,'share_'+v]-d[q,'all']).abs().max())
        d[q,'singleMinusHalf']=d[q,'oneBackSign']-d[q,'all']/2
    return d

def study(tag):
    ids=a.pages(tag); n=len(ids)
    pieces=a.defaultdict(list)
    for block in ids.split(a.BATCH):
        for key,x in batch(block).items():pieces[key].append(x)
    d={k:torch.cat(rows)*100 for k,rows in pieces.items()}
    pg,t=(ids==a.dot).nonzero(as_tuple=True)
    nlf=(ids==a.newline).cumsum(1)[pg,t]
    delta=(d[1,'level']-d[0,'level']).mean(0)
    print(tag,'local check LF, ~',a.short(delta))
    if tag=='A':assert (delta-torch.tensor([.361,4.946])).abs().max()<.001
    bw=a.boot_matrix(n,11901 if tag=='A' else 11902)
    for label,sel in [('all',pg>=0),('noLF',nlf==0),('hasLF',nlf>0)]:
        keys=[k for k in d if k[1] not in ['base','level']]
        if label!='all':keys=[k for k in keys if k[1] in ['all','oneBackSign','otherWrites','share_oneBackSign','first','fromSign']]
        vals=a.summarize(d,pg,sel,bw,keys)
        for (q,key),val in vals.items():print(f'{tag}/{label} q={q} {key:22} {a.fmt(val[:,0])} | {a.fmt(val[:,1])}')
    a.stamp('relay',tag,'done')

def main():
    global m,W
    def hashes():return a.hashes()|{s:a.digest(s) for s in ['SUPPLEMENT.md','relay.py']}
    sig=hashes();assert sig['model.safetensors']==a.PIN
    print('EXPLORATORY (unscored) D119 sign-to-word relay, after main study. SHA256 start',sig)
    a.m=m=a.load(threads=1);a.W=W=m.W;assert torch.get_num_threads()==1
    a.dot,a.tilde,a.newline=m.encode('。~\n');a.target=[a.newline,a.tilde]
    a.sign_vocab=torch.tensor([c in '~。，？！\n ＊' for c in m.vocab])
    print('V0 at word positions ONLY, other history stock. q=1 period head write already dropped; q=0 intact. LF | ~ changes pp, paired 95% poem intervals. share_ = two-order allocation (pp, not percent).')
    for tag in 'AB':study(tag)
    for key,x in a.CHECKS.items():print('gate',key,'%.6e'%x)
    end=hashes();print('relay SHA256 end',end);assert sig==end
    a.stamp('D119 EXPLORATORY PASS gates, hashes unchanged; DONE')

if __name__=='__main__':
    log=Path('output.txt');old=log.read_text(encoding='utf8')
    assert 'PASS gates, weights and preregistration unchanged; DONE' in old and 'EXPLORATORY (unscored)' not in old
    with log.open('a',encoding='utf8',buffering=1) as f,redirect_stdout(f):
        print('\nmain-only log sha256',a.digest(log))
        main()
