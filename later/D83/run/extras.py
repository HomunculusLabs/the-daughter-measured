"""D83: print the registered verdict from output.txt, then explicitly exploratory checks.
After dpy analyze.py, run with the same campaign dpy: dpy extras.py. No new verdict votes.
"""
import sys, re, copy
sys.dont_write_bytecode=True
from pathlib import Path
from pages import load,t,rms,stamp,sample,N,digest,PAGE
from analyze import Mirror,bootstrap,ci,clock,gate,load_pages,reference
from circuit import Net

def verdict(src):
    assert 'END MAIN' in src and 'END FOCUS' in src and 'GATES PASS' in src
    print('D83 registered bars: A minimum 0.50, fraction 0.80, top 5%; B minimum 0.10 and top fifth; C strict; D gap 0.30, same leader share >=0.50; E majorities >0.50.')
    for sample_ in ['whole','early','late']:
        votes=[(a,int(b)) for line in src.splitlines() if line.startswith('VOTES '+sample_+' ') for a,b in re.findall(r'([ABCDE])=([01])',line)]
        assert sorted(a for a,b in votes)==list('ABCDE')
        s=sum(v for a,v in votes); n=len(votes)
        result='PARTIALLY SUPPORTED' if 0<s<n else ('SUPPORTED' if s==n else 'REFUTED')
        print('REGISTERED',sample_,result,f'{s}/{n}', ' '.join(f'{a}={b}' for a,b in sorted(votes)))

def direct(net):
    print('X1 exploratory, no verdict weight. What is sufficient in the bare lookup?')
    A,U,W=net.A,net.N,net.W; bias=net.bias; m=net.m
    print('no-layer input → output, with counts unless noted; 你 我 。 nats(你−我) and rank of 你')
    for xname,x in [('all',m.embed),('card',net.ei),('own',net.oi)]:
        for uname,u in [('all',m.unembed),('card',net.eo),('own',net.oo)]:
            z=rms(x[A])@u.T+bias; p=z.softmax(-1)
            print(xname,uname,*(f'{p[i]:.6f}' for i in (U,W,m.id['。'])),f'{z[U]-z[W]:+.6f}',int((p>=p[U]).sum()))
    z=rms(m.embed[A])@m.unembed.T
    print('all all no-count',*(f'{z.softmax(-1)[i]:.6f}' for i in (U,W,m.id['。'])),f'{z[U]-z[W]:+.6f}',int((z>=z[U]).sum()))
    # Centered binary table is a fixed offset + individually switchable marks. Keep full RMS for logit ledger.
    D=net.desc; low=D[:96].min(1).values; marks=t.where(D[:96,A]>.30)[0].tolist(); E=net.w['input.meaning']
    parts=[('offset',E[:,:96]@low)] + [(str(k),E[:,k]*(D[k,A]-low[k])) for k in marks]
    parts += [('sound',E[:,96:]@D[96:,A]),('own',net.oi[A])]
    init=m.embed[A]; scale=(init.square().mean()+1e-6).sqrt()
    gate('X1 input rebuild',sum(x for k,x in parts)-init)
    print('Bare readout ledger: fixed-RMS 你 vs 我 via output tags,sound,own and total nats | causal P(你) if input contribution removed')
    out=t.stack([o[U]-o[W] for o in (net.tags,net.sound,net.oo)])
    for label,x in parts:
        components=out@(x/scale)
        pr=net.logits(init-x).softmax(-1)[U]
        print(label,*(f'{s:+.6f}' for s in components),f'{components.sum():+.6f} | {pr:.6f}')
    gate('X1 bare logit difference',(out@(sum(x for _,x in parts)/scale)).sum()-(z[U]-z[W]))
    print('X1 without love marks input bare',f"{net.logits(init-dict(parts)['10']-dict(parts)['11']).softmax(-1)[U]:.6f}")

def rescue(net,data,src):
    print('X2 exploratory, no verdict weight. Do copies offset losing own vectors on identical pages?')
    edited=copy.copy(net); edited.m=copy.copy(net.m)
    edited.m.embed=net.ei; edited.m.unembed=net.eo
    A,U=net.A,net.N; ids=data[:,:-2]; groups=[]; err=0.
    for i in range(0,N,32):
        xx=ids[i:i+32]; x,y,pos,*_=edited.streams(xx)
        a,b=edited.read(xx,x,y,pos,A)
        if i==0:
            stock=reference(edited,xx)[0]
            literal=reference(edited,t.nn.functional.pad(xx,(0,1),value=A))[0][:,-1]
            err=max(float((a['on']-stock).abs().max()),float((b['on'][:,-1]-literal).abs().max()))
        vv=a['v'][:,:,A]*b['v'][:,:,U]
        cc=a['cp'][:,:,A]*b['cp'][:,:,U]
        rows=[vv,cc]
        for trans in (False,True):
            for key in ('f','on'):
                p,q=a[key],b[key]
                if trans: p,q=sample(p),sample(q)
                rows += [p[:,:,A],p[:,:,A]*q[:,:,U]]
        groups.append(t.stack([s.sum(1) for s in rows],1))
    gate('X2 no-own split vs official forward adapted in memory',err)
    R=t.cat(groups); w=bootstrap(N,19)
    floorR,actual=R[:,3],R[:,5]
    assert any(line.startswith('no-own ') and f'{floorR.mean():.6f}' in line for line in src.splitlines())
    print('No-own copies raw: both-vocab',ci(w,R[:,0]),'both-copy',ci(w,R[:,1]),'at least one copy',ci(w,actual-R[:,0]),'copy-involved share',ci(w,actual-R[:,0],actual))
    print('No-own same-prefix starts, pairs, weighted completions:')
    for j,label in enumerate(('raw off','raw on','sampler off','sampler on')):
        u,v=R[:,2+2*j],R[:,3+2*j]
        print(label,ci(w,u),ci(w,v),ci(w,v,u))
    print('No-own pointer effect (on minus off) raw pair',ci(w,actual-floorR),'sampler pair',ci(w,R[:,9]-R[:,7]))
    print('X2 done',clock())

if __name__=='__main__':
    path=Path('output.txt'); marker='\n=== D83 synthesis ===\n'
    src=path.read_text().split(marker)[0]
    sys.__stdout__.reconfigure(line_buffering=True); sys.stdout=Mirror('extras.log')
    stamp('D83 synthesis start'); print('Run',Path.cwd().name,'D83 | daughter-eim1 | D06 D17 D26 D30 D37 D39 | layers L0 L1')
    verdict(src)
    m=load(threads=1); net=Net(m)
    assert digest(PAGE) in src
    direct(net)
    if '--light' not in sys.argv: rescue(net,load_pages(m,False),src)
    stamp('D83 synthesis end'); print('END D83 checks PASS'); sys.stdout.flush()
    path.write_text(src+marker+Path('extras.log').read_text())
