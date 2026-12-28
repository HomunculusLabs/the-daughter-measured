"""Teacher-force every stored text and independently check all selected draws against the original seeds."""
import sys
sys.dont_write_bytecode=True
from independent import *
say=logto('replay.txt'); say('D184-v REPLAY initial',checkpins()); t0=time.monotonic()
m=load(threads=1); V=len(m.vocab)
say('threads',torch.get_num_threads(),'nice',os.nice(0),'torch',torch.__version__,m.embed.dtype,'device',m.embed.device,'vocab',V,'temp',TEMP,'mask 1; draws',STEPS)
assert set(BR)<=set(m.vocab) and m.id['＊']==1 and V==384 and m.id['~']==0
assert list(risk('~月兒。月兒，\n月兒。月兒。~月兒。月兒~月兒。',{M})[M])==[(6,(1,4)),(7,(1,4))]
assert not risk('~月兒，月兒~月兒。',{M})
ex=list(jsonlines('extra')); ev=list(jsonlines('eval')); ca=list(jsonlines('cal'))
assert [s for s,*_ in ca]==list(range(CAL,CAL+NC));assert [s for s,*_ in ev]==list(range(FIRST,FIRST+N))
for s,a,b in ev[:8]:assert m.generate('~',STEPS,TEMP,s)==a
assert m.generate('~',STEPS,TEMP,20261227)+'\n'==(D/'poem.txt').read_text()
say('stock generate exact 8/8 first eval seeds; ritual seed 20261227 reproduced')

def forbidden(text):
    edges=defaultdict(Counter); prev='~'
    for i,c in enumerate(text):
        if c=='~':edges.clear()
        if c not in BR:
            if prev not in BR: edges[prev][c]+=1
            for y,times in edges[c].items():
                if times>1:yield i,y
        prev=c
assert list(forbidden('~來來來'))==[(3,'來')] and not list(forbidden('~月兒月兒~月'))
assert list(forbidden('~月兒月兒。月'))==[(6,'兒')]
tot=0; checks=Counter(); mass_tot=defaultdict(lambda:torch.zeros(4)); err=0.; maxbudget=0.
for mode,paths in [('calibration',[(s,text,None,None) for s,text in ca]),('evaluation',[(s,a,None,None) for s,a,_ in ev]),('G',[(s,b,None,None) for s,_,b in ev]),('T',[(s,t,xy,st[0]) for xy,s,t,r,st in ex]),('R',[(s,r,xy,st[1]) for xy,s,t,r,st in ex])]:
    stock=mode in ('calibration','evaluation'); count=Counter(); denom=torch.zeros(V); sums=torch.zeros(V,V)
    for sub in chunks(paths,32):
        seq=torch.tensor([m.encode(text) for s,text,xy,st in sub]); assert seq.shape==(len(sub),81) and not (seq==1).any() and (seq[:,0]==0).all()
        prompt=seq[:,:-1]; cache={}; p=m.forward(prompt,cache).exp(); slots=cache['copy']
        noise=torch.empty_like(p); starts=[]; banned=[]
        for i,(seed,text,xy,st) in enumerate(sub):
            rand=torch.Generator().manual_seed(seed)
            for e in noise[i]:e.exponential_(generator=rand)
            if stock:
                count.update({line for _,_,line in split(text) if len(line)==2})
                starts.extend((i,j+1) for j,c in enumerate(text[:STEPS-1]) if c in BR and text[j+1] not in BR)
                continue
            banned.extend((i,t,m.id[c]) for t,c in forbidden(text[:STEPS]))
            if xy:
                x=xy[0]; u=u01(seed); info=torch.zeros(4)
                for t,_ in risk(text,{xy})[xy]:
                    prefix=text[:t+1]; probs=slots[i,t,:t+1].tolist()
                    amt,ov,cut=arc(prefix,probs,x,u[t]); assert amt>0
                    if mode=='T':cut=[q if c==x else 0. for q,c in zip(probs,prefix)]
                    assert not any(q for q,c in zip(cut,prefix) if c in BR)
                    took=math.fsum(cut);maxbudget=max(maxbudget,abs(took-amt))
                    info+=torch.tensor([1.,amt,ov,took]); p[i,t].index_add_(0,prompt[i,:t+1],-torch.tensor(cut))
                assert info[0]>0
                err=max(err,(info-torch.tensor(st)).abs().max().item()); mass_tot[mode,xy]+=info
        if starts:
            i,t=torch.tensor(starts).T; chars=prompt[i,t]
            voc=p[i,t].scatter_add(1,prompt[i],-slots[i,t]); voc[:,1]=0
            assert voc.min()>-1e-12
            voc.clamp_min_(0.).pow_(1/TEMP); voc/=voc.sum(1,keepdim=True)
            denom+=torch.bincount(chars,minlength=V); sums.index_add_(0,chars,voc)
        if banned:
            i,t,y=torch.tensor(banned).T
            p[i,t,y]-=(slots[i,t]*(prompt[i]==y[:,None])).sum(1)
        assert p.min()>-1e-12; p[:,:,1]=0
        drawn=(p.clamp_min_(0.).pow_(1/TEMP)/noise).argmax(2)
        bad=(drawn!=seq[:,1:]).nonzero()
        if len(bad):
            i,t=bad[0].tolist(); raise AssertionError((mode,sub[i][0],t,m.vocab[drawn[i,t]],sub[i][1]))
        tot+=drawn.numel(); checks[mode]+=len(sub)
    if stock:
        expected=readj(mode); assert set(count)==set(expected)
        recomputed={k:[f,int(denom[m.id[k[0]]]),float(sums[m.id[k[0]],m.id[k[1]]]/denom[m.id[k[0]]])] for k,f in count.items()}
        be=max(abs(vals[2]-expected[k][2]) for k,vals in recomputed.items()); assert be<1e-11
        assert all(vals[:2]==expected[k][:2] for k,vals in recomputed.items())
        say(mode,'F,starts,B exact within tolerance',len(recomputed),'unique lines; eligible lexical starts',int(denom.sum()),'max B deviation',be)
        if mode=='calibration':
            rank,close=order(recomputed); panel=[M]+rank[:3]; assert rank==order(expected)[0]
            say('eligible other strings',len(rank),'factor 2 / 0.15 close count',len(close),close,'minimum F=12 starts=40')
        say('panel',[(x,recomputed[x]) for x in panel])
    say('exact categorical draws',mode,len(paths),'texts',len(paths)*STEPS,'draws; elapsed',round(time.monotonic()-t0,2))
assert err<1e-10 and maxbudget<1e-10
for (arm,xy),z in mass_tot.items():say(xy,arm,'opportunities, target budget, sham-on-own-prefix overlap, removed',int(z[0]),*(f'{v:.6f}' for v in z[1:]))
say('extra.jsonl counter check: max |difference|',err,'max absolute arc mass mismatch',maxbudget,'no sign removal. T overlap counter is counterfactual sham on T pages.')
say('ALL REPLAY PASS',dict(checks),'total texts',sum(checks.values()),'draws',tot,'mismatches 0')
say('Replay final',checkpins())
