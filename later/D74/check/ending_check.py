import sys
sys.dont_write_bytecode=True
from basis import *
from contextlib import redirect_stdout
from collections import defaultdict

outer=coef(4); inner=coef(6)
# Each source ending has a single horizon. Grouping by exact horizon means
# no future token, including one from the real continuation, is ever present.
# Last three keys are explicitly constructed after crossing player switches.
flags=t.tensor([[int(x) for x in f'{j:04b}'[::-1]] for j in range(16)])

def lclose(state):
    law=draw(project(norm(block(state,1))))
    return t.logit(law[...,Z])

def natural(inp,extras=False):
    x,l0=bottom(inp); h=norm(x)
    att=m._scores(h,H10,0).softmax(2); a=att@ov(h,H10)
    b=m._scores(h,H11,1).softmax(2)@ov(h,H11)
    net=x+a+b
    if not extras: return lclose(net[:,-1])
    last=x[:,-1]+b[:,-1]
    y=norm(block(net,1))
    def pp(hidden):
        ptr=m._scores(hidden,'pointer',2)[:,-1]
        return draw(mix(project(hidden[:,-1]),ptr,inp).log())[:,0]
    alt=t.cat([y[:,:-1],norm(block(last,1))[:,None,:]],1)
    obs=pp(y); raw=m.forward(inp)[:,-1]
    err=(obs-draw(raw)[:,0]).abs().max()
    assert err<1e-10
    return (lclose(net[:,-1]),[o[:,-1] for o in l0],h,lclose(last),obs,pp(alt),att[:,-1,-3:])

def game(pair):
    # two pages: [donors, observed]. Same period at the end of each prefix.
    sz=len(pair)//2; L=pair.shape[1]; h=-1
    def halves(a): return a.reshape(2,sz,*a.shape[1:])
    true,l0,states,nohead,mixed,mixed0,look=natural(pair,True)
    f=t.empty(sz,16); phi=t.zeros(sz,6)
    prefix=halves(states)[:,:,:-1]
    # Past values and the pre-shift keys computed once per actual past state.
    past=ov(prefix,H10); key=mat(prefix,H10,'k')
    # V2/V1 pages indexed separately. The first two switches vary fastest.
    v2=past[t.tensor([0,1,0,1]),:,-2].transpose(0,1)
    v1=past[t.tensor([0,0,1,1]),:,-1].transpose(0,1)
    # Construct shifted keys for L1H0 for all 16 combinations of own and
    # predecessor halves. Everything earlier than the last two words agrees.
    unchanged=t.cat((F.pad(key[0,:,:-2,:half],(0,0,1,0)),key[0,:,:-1,half:]),dim=-1)[:,:-1]
    pen=t.cat([key[0,:,-3,:half].expand(16,-1,-1),key[flags[:,0],:,-2,half:]],-1).transpose(0,1)
    final=t.cat([key[flags[:,1],:,-2,:half],key[flags[:,2],:,-1,half:]],-1).transpose(0,1)
    shifted=key[flags[:,3],:,-1,:half].transpose(0,1)
    for low in range(4):
        local=block(m.embed[D]+halves(l0[0])[low&1]+halves(l0[1])[low>>1],0)
        query=norm(local); q=mat(query,H10,'q')[:,None,:]
        period=t.cat([shifted,mat(query,H10,'k')[:,None,half:].expand(-1,16,-1)],-1)
        common=(q@unchanged.transpose(1,2)).expand(-1,16,-1)
        score=t.cat([common,t.stack([(q*k).sum(2) for k in [pen,final,period]],2)],2)
        alpha=(score/math.sqrt(w)+W['position.0'][L-1,:L]).softmax(2)
        shared=alpha[:,:,:-3]@past[0,:,:-2]+alpha[:,:,-1:]*ov(query,H10)[:,None,:]
        head=(shared[:,:,None,:]+alpha[:,:,-3,None,None]*v2[:,None,:,:]+alpha[:,:,-2,None,None]*v1[:,None,:,:]).reshape(sz,64,w)
        # Use the stock score routine for the sibling head. Rerun each
        # endpoint also for H10 to test K/V wiring under hybrid queries.
        branches=t.cat([prefix,query[None,:,None,:].expand(2,-1,1,-1)],2).reshape(2*sz,L,w)
        def head_at_dot(hh,index):
            weights=m._scores(branches,hh,index)[:,-1:].softmax(-1)
            return halves((weights@ov(branches,hh)).squeeze(1))
        h11=head_at_dot(H11,1)
        ref=head_at_dot(H10,0)
        assert (head[:,[0,63]]-ref.transpose(0,1)).abs().max()<1e-10
        for d in range(2):
            z=low+d*8
            scores=lclose(local[:,None,:]+h11[d,:,None,:]+head)
            f[:,z]=scores[:,0]; f[:,z+4]=scores[:,-1]
            # Coefficient of the positive coalition is exactly the mass of
            # permutations in which L1H0 enters in this other-head state.
            phi+=outer[z+4,2]*(scores@inner)
    heads=f@outer
    assert (f[:,[0,15]]-halves(true).T).abs().max()<1e-10
    assert (phi.sum(1)-heads[:,2]).abs().max()<1e-10
    assert (heads.sum(1)-f[:,15]+f[:,0]).abs().max()<1e-10
    other,real=pair.chunk(2); crossed=pair.clone()
    crossed[:sz,-3]=real[:,-3]; crossed[sz:]=other; crossed[sz:,-2]=real[:,-2]
    partial=halves(natural(crossed)).T
    return t.cat([f,heads,phi,partial,*[halves(z).T for z in (nohead,mixed,mixed0)],halves(look).transpose(0,1).reshape(sz,6)],1)


def verify():
    stock=texts('stock'); cal=texts('calibration'); cases=[]; pool=[]
    for p,s in enumerate(stock):
        cases.extend((p,i) for i in range(3,T) if s[i-2:i+1]=='愛你。')
    for p,s in enumerate(cal):
        pool.extend((p,i) for i in range(3,T) if s[i]=='。' and s[i-2:i]!='愛你' and not set(s[i-2:i]).intersection(marks))
    draw_ids=t.randint(len(pool),(len(cases),),generator=t.Generator().manual_seed(74222))
    donors=[pool[k] for k in draw_ids.tolist()]
    rows=table('endings'); assert len(rows)==len(cases)
    who=t.tensor([p for p,i in cases]); nonmatch=[]; opener=[]; expected=[]; chunks=defaultdict(list)
    print('H3/H4 愛你。 sites',len(cases),'poems',len(set(who.tolist())),'donor pool',len(pool),'seed 74222')
    for j,((p,i),(p1,i1),row) in enumerate(zip(cases,donors,rows)):
        tail=cal[p1][i1-2:i1]; s=stock[p][:i+1]; alt=s[:-3]+tail+'。'
        assert [int(row[x]) for x in ('seed','t','donor_seed','donor_t')]==[7400001+p,i,7403001+p1,i1] and row['ending']==tail
        nonmatch.append(tail[0]!='愛' and tail[1]!='你'); opener.append(s[-4] in marks)
        expected.append([float(v) for v in list(row.values())[5:]])
        chunks[i].append((j,alt,s))
    expected=t.tensor(expected); y=t.zeros_like(expected); progress=0
    for i in sorted(chunks):
        for a in range(0,len(chunks[i]),40):
            js,subs,obs=zip(*chunks[i][a:a+40]); idx=t.tensor(js)
            y[idx]=game(ids(subs+obs)); progress+=len(js)
            assert (y[idx]-expected[idx]).abs().max()<1e-7, (i,(y[idx]-expected[idx]).abs().amax(0))
        if i%10==0 or i==max(chunks): print('recomputed through t',i,'sites',progress,clock())
    print('D34-style game using exact-length prefixes; 16 outer and 64 inner states, explicit permutation coefficients. All endpoints and Shapley sum checks PASS.')
    print('endings.tsv all donor draws, metadata and',y.numel(),'numeric entries PASS, max absolute discrepancy vs rounded TSV',float((y-expected).abs().max()))
    stat=avg(t.cat([y,y[:,[0,15]].sigmoid()],dim=1),who).T
    gain=stat[15]-stat[0]; sh=stat[18]/gain; v2=stat[20]; v1=stat[21]
    for name,x in [('P(~) actual',stat[41]),('P(~) donor',stat[40]),('log odds gain',gain),('restoring 你 alone',stat[27]-stat[0]),('interaction',stat[15]+stat[0]-stat[26]-stat[27]),('mixed actual',stat[31]),('mixed actual local cut',stat[33]),('mixed donor',stat[30]),('mixed donor local cut',stat[32])]: print(name,ci(x))
    for h,x in zip(['L0H0','L0H1','L1H0','L1H1'],stat[16:20]): print(h,'nats',ci(x),'share',ci(x/gain))
    for name,x in [('V2(愛)',v2),('V1(你)',v1),('sum K',stat[22:26].sum(0)),('V1 - half head',v1-stat[18]/2),('V1 - V2',v1-v2),('actual attention 愛',stat[37]),('actual attention 你',stat[38])]: print(name,ci(x))
    for name,mask in [('neither matches',t.tensor(nonmatch)),('mark 愛你。',t.tensor(opener)),('nonmark 愛你。',~t.tensor(opener))]:
        print(name,int(mask.sum()),'V2 V1 and attentions',*[f'{z:.5f}' for z in y[mask][:,[20,21,37,38]].mean(0)])
    p3=gain[0]>.50 and sh[0]>=.20 and inter(gain)[0]>0 and inter(sh)[0]>0
    p4=p3 and inter(v1-stat[18]/2)[0]>0 and inter(v1-v2)[0]>0
    print('H3 gain >0.50 and share >=0.20, positive lower bounds:',p3,'H4 majority V1, V1>V2 both positive lower bounds:',p4)

with open('ending.log','w',buffering=1) as f,redirect_stdout(f):
    report_start(); verify(); report_end(); print('ENDING COMPLETE')
print('ENDING COMPLETE',clock(),flush=True)
# Serialized continuation in the same dpy slot, no competing verifier jobs.
if (base/'fixed.py').is_file():
    import fixed
if (base/'twostep.py').is_file():
    import twostep
