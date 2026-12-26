"""D98: streaming line labels, exact-cell ATT and within-poem clustered IFs."""
import re, random, math
from array import array
from collections import Counter, defaultdict
import torch

MARKS='。？！ ，\n~'.replace(' ','')
LET='嗎呢誰'
EXCL=set('嗎呢誰何怎麼哪')
STOP=set('嗎呢吧啊呀啦嘛麼誰的了也我吾你妳汝君她他們')

FIND=re.compile('([^~。？！，\n]+)([~。？！，\n])')
FEATURES=['complete','Q','diffQ','qsign','repeat','periodS','答','我','starts我','starts你妳','uptake','Iuptake','tilde','sameMarker','neg','Iperiod','repeatWordQ']
SLOTS=6*4*2*2*2*3*2*4

def role(w):
    if w[-1] in LET: return 1+LET.index(w[-1])
    return 0 if EXCL.isdisjoint(w) else -1

def lineiter(txt):
    for m in FIND.finditer(txt):
        w=m.group(1).replace(' ','')
        if w: yield w,m.group(2),m.end()-1,m.start()

def endpoints(src, follow, gap):
    if follow is None: return [False]*len(FEATURES)
    w,s=follow[:2]; r=role(w); period=(r==0 and s=='。'); I='我' in w
    up=period and src!=w and not (set(src)-STOP).isdisjoint(w)
    return [True,r>0,r>0 and src!=w,s=='？',src==w,period,'答' in w,I,w[0]=='我',w[0] in '你妳',up,up and I,'~' in gap,w[-1]==src[-1] and r>0,not set('不沒無未').isdisjoint(w),I and period,r>0 and not (set(src)-STOP).isdisjoint(w)]

def continuation(src,tail):
    f=next(lineiter(tail),None)
    return endpoints(src,f,tail[:f[3]] if f else '')

def parser_gate():
    test='~ 你問誰？\n ~我 在。誰說，星呢！你來嗎'
    l=list(lineiter(test))
    assert [x[:2] for x in l]==[('你問誰','？'),('我在','。'),('誰說','，'),('星呢','！')],l
    assert all(test.index(s)==j for _,s,j,b in l)
    assert [role(x[0]) for x in l]==[3,0,-1,2]
    a,b=({k for k,v in zip(FEATURES,continuation('你來嗎',x)) if v} for x in ['\n~ 我來。','你來嗎？'])
    assert a=={'complete','我','starts我','periodS','uptake','Iuptake','tilde','Iperiod'} and b=={'complete','Q','qsign','repeat','starts你妳','sameMarker','repeatWordQ'}
    assert not any(continuation('誰','\n~我'))
    print('GATE final-not-initial 誰, spaces, intervening ~, repeats, truncation, next-line proxies PASS')

def cell(n,c,u,i,f,j,h,s):
    a=min(n,6)-1
    for v,k in [(min(c,3),4),(u,2),(i,2),(f,2),((j-1)//27,3),(h,2),('。？，！\n~'.index(s),6)]:
        if k==6: k=4; v=[0,0,1,0,2,3][v]
        a=a*k+v
    return a

def clean(x): return x.replace('\n','⏎').replace(' ','␣')

def err(x):
    n=len(x); return (x.square().sum().item()*n/(n-1))**.5

def ci(x,s): return f'{100*x:+.3f} [{100*(x-1.96*s):+.3f}, {100*(x+1.96*s):+.3f}]'

def nat(poems,first):
    parser_gate(); N=len(poems)
    # Only stems observed before 嗎 can enter the exact-text S check.
    stems=set()
    for t in poems:
        if '嗎' in t:
            stems.update(m.group(1)[:-1] for m in FIND.finditer(t.replace(' ','')) if m.group(1).endswith('嗎') and len(m.group(1))>1)
    st={s:k+1 for k,s in enumerate(sorted(stems))}; del stems
    buf=array('i'); pools=defaultdict(list); textkeys=defaultdict(Counter)
    counts=Counter(); close=defaultdict(Counter); sym=defaultdict(Counter); ex={}; pmcnt=Counter(); inc=Counter()
    # roles: 0=S, 1..3=Q, -1=ineligible. Sign code 1=？ 2=。 3=other.
    for p,t in enumerate(poems):
        lines=list(lineiter(t)); prev=-1; old=t.find('？'); seen=set()
        for k,(w,s,j,b) in enumerate(lines):
            f=(prev<0 or '~' in t[prev:b]); prev=j; r=role(w)
            if r<0 or (r==0 and s=='？'): continue
            u='你' in w or '妳' in w; i='我' in w; U=u and not i; name='S' if not r else LET[r-1]
            counts[name]+=1; close[name][s]+=1
            if j+1<len(t): sym[name][t[j+1]]+=1
            if name not in seen: pmcnt[name]+=1; seen.add(name)
            if r and 'anyQ' not in seen: pmcnt['anyQ']+=1; seen.add('anyQ')
            if (r and s=='？' and t[j-1]==w[-1]) or (not r and s=='。' and U and t[j-1]==w[-1]):
                arms=['S'] if r==0 else (['U'] if U else ['other'])+['mark'+name]
                for arm in arms:
                    key='pool'+arm
                    if key not in seen:
                        seen.add(key); pools[arm].append((p,j,w))
            if k+1==len(lines): inc[name]+=1; continue
            c=len(set(w)-STOP); a=cell(len(w),c,u,i,f,j,0<=old<j,s)
            nxt=lines[k+1]; gap=t[j:nxt[3]]
            feats=endpoints(w,nxt,gap); mask=sum(1<<z for z,val in enumerate(feats) if val)
            stem=st.get(w,0) if not r else (st.get(w[:-1],0) if r==1 else 0)
            sign=1 if s=='？' else (2 if s=='。' else 3)
            # type tag includes source and sign (0..3), pronoun class (0=N,1=U,2=I/other), content flag
            typ=r+4*sign+16*(2 if i else int(u))+64*int(c>0)
            buf.extend((p,a,typ,mask,stem))
            if r:
                target=nxt[0]+nxt[1]; textkeys[name+'->'][target]+=1; textkeys['Q:opener'][nxt[0][0]]+=1
                if feats[1]: textkeys['Q->Q'][w+s+target]+=1
                for key,ok in [('repeat',feats[4]),('diffQ',feats[2]),('Iuptake',feats[11]),('other',not feats[1] and not feats[10])]:
                    if ok and (name,key) not in ex: ex[name,key]=(first+p,t[b:nxt[2]+1])
    assert len(buf)%5==0
    print('NATURAL all complete sources incl those with no complete successor; anyQ poems',pmcnt['anyQ'],'Q lines',sum(counts[x] for x in LET))
    for x in ['S',*LET]:
        print(x,'lines',counts[x],'poems',pmcnt[x],'no_complete_next',inc[x],'signs',dict(close[x].most_common()), 'next symbol top8',sym[x].most_common(8))
        if x!='S': print(x,'sign_？ %.3f%%'%(100*close[x]['？']/counts[x]))
    for x in textkeys: print('raw most common',x, textkeys[x].most_common(8))
    for key,(sd,x) in ex.items(): print('first seed/example',key,sd,repr(x))
    print('FIRST eligible prefix pools (selection does not depend on continuation):', {k:len(v) for k,v in pools.items()})
    rng=random.Random(98025); selected={}
    for arm,lim in [('U',4096),('S',2048),('other',1024),('mark嗎',512),('mark呢',512),('mark誰',512)]:
        pp=pools[arm]
        if arm=='S':
            used={p for p,j,w in selected['U']}; pp=[x for x in pp if x[0] not in used]
        selected[arm]=rng.sample(pp,min(len(pp),lim))
        assert len({p for p,j,w in selected[arm]})==len(selected[arm])
    print('selected n',[(k,len(v)) for k,v in selected.items()]); del pools
    x=torch.frombuffer(buf,dtype=torch.int32).reshape(-1,5).T.contiguous(); del buf
    pid,z,typ,mask,stem=x.unbind(0); rr=typ%4; sg=(typ//4)%4; who=(typ//16)%4
    assert int(z.min())>=0 and int(z.max())<SLOTS
    core=(rr>0); ctrl=(rr==0); ret={}
    def match(label,qflag,sflag=ctrl,exact=False,sub=False):
        key=stem if exact else z; kk=len(st)+1 if exact else SLOTS
        ns=torch.bincount(key[sflag],minlength=kk); nq=torch.bincount(key[qflag],minlength=kk)
        ok=(ns>=10)&(nq>0)
        if exact: ok[0]=False
        common=ok[key]; qi=(common&qflag).nonzero().view(-1); si=(common&sflag).nonzero().view(-1)
        nt=int(qflag.sum()); n=len(qi); cov=n/max(1,nt)
        print(f'\nMATCH {label}: eligible_Q={nt} kept_Q={n} coverage={100*cov:.3f}% S={len(si)} cells={int(ok.sum())} Q_poems={int(torch.unique(pid[qi]).numel())}')
        if n==0: return
        qk=key[qi].long(); sk=key[si].long(); qp=pid[qi].long(); sp=pid[si].long(); qm=mask[qi]; sm=mask[si]
        w=nq.double()/ns.clamp(min=1); sw=w[sk]
        assert torch.allclose(torch.bincount(sk,weights=sw,minlength=kk),nq.double()*ok,atol=1e-7,rtol=1e-8)
        assert abs(sw.sum().item()-n)<1e-6
        print('balance exact; weighted S row ESS %.1f max wt %.3f'%(n*n/sw.square().sum(),sw.max()))
        ret[label,'coverage']=cov
        for ix,feature in enumerate(FEATURES):
            if ix==0 or (sub and feature not in ['Q','diffQ','我','uptake','Iuptake','starts我','tilde','periodS','qsign','Iperiod']): continue
            yq=((qm>>ix)&1).double(); ys=((sm>>ix)&1).double()
            sc=torch.bincount(sk,weights=ys,minlength=kk)/ns.clamp(min=1).double()
            aq=yq.mean().item(); ass=sc[qk].mean().item(); d=aq-ass
            assert abs(ass-float((ys*sw).sum())/n)<1e-9
            iq=torch.bincount(qp,weights=yq-aq,minlength=N)/n
            iss=(torch.bincount(qp,weights=sc[qk]-ass,minlength=N)+torch.bincount(sp,weights=sw*(ys-sc[sk]),minlength=N))/n
            inf=iq-iss; se=err(inf)
            assert abs(inf.sum().item())<1e-8
            print(f'{label} {feature} Q={100*aq:.3f}% S={100*ass:.3f}% delta_pp {ci(d,se)} ratio={aq/ass if ass else math.nan:.3f}')
            if feature=='我' and label in ('U','N'): ret[label,'我']=(d,inf)
            if label=='pooled' and feature=='diffQ':
                bar=aq-2*ass; e=err(iq-2*iss); ret['A']=bar>1.96*e
                print('A: different Q minus twice control pp',ci(bar,e),'PASS',ret['A'])

    match('pooled',core)
    for code in range(1,4): match(LET[code-1],rr==code,sub=True)
    for name,c in [('U',1),('N',0)]: match(name,core&(who==c),sub=(c==0))
    match('content',core&(typ>=64),sub=True)
    match('？vs。',core&(sg==1),ctrl&(sg==2),sub=True)
    match('sameStem嗎？vs。',(rr==1)&(sg==1)&(stem>0),ctrl&(sg==2)&(stem>0),exact=True,sub=True)
    match('sameStemU',(rr==1)&(sg==1)&(stem>0)&(who==1),ctrl&(sg==2)&(stem>0)&(who==1),exact=True,sub=True)
    u,ui=ret['U','我']; n,ni=ret['N','我']; dif=u-n; e=err(ui-ni)
    b=(u-1.96*err(ui)>.03) and (dif>1.96*e)
    print('B: U handoff delta pp',ci(u,err(ui)),'U minus N delta pp',ci(dif,e),'PASS',b,flush=True)
    return selected,(ret['A'],b,ret['pooled','coverage'])
