"""D105-v. dpy source.py first; then dpy analyze.py. All compute is local, CPU only."""
import sys
sys.dont_write_bytecode=True
import itertools as it
from pathlib import Path
from contextlib import redirect_stdout,ExitStack
from source import (orig,log,brief,index,slots,subjects,markers,neg,c,b,P,A,Z,frames,torch,os,
                    csv,gzip,json,state,weight,sha)
from forest import predict,T,tails

trios=list(it.combinations(range(9),3))
ix=torch.tensor(trios);aa,bb,cc=ix.T
panels=torch.tensor([[0,1,2,*x] for x in it.combinations(range(3,len(markers)),6)])
cols={'empty':[0],'N':[1,2,3],'C':list(range(4,10)),'B':list(range(10,16)),**{ch:[slots.index(ch)] for ch in neg}}
nb=5000
pairs=list(it.combinations(range(15),2))
left,right=zip(*pairs)

def required(line,where=log):
    assert line in where,line

def resampler():
    # Same stream, independently turn the draw indices into stratum-balanced weights.
    draw=torch.randint(256,(nb,512),generator=torch.Generator().manual_seed(10527))
    draw[:,256:]+=256
    w=torch.bincount((draw+512*torch.arange(nb)[:,None]).flatten(),minlength=nb*512).view(nb,512).double()/512
    assert (w[:,:256].sum(1)==.5).all() and (w[:,256:].sum(1)==.5).all()
    print('Paired resampling',nb,'draws seed 10527; 99% marginal, stratified by realized S, each X carries both supplied S and every slot.')
    return w

def bounds(y):
    return torch.quantile(y,torch.tensor([.005,.995],dtype=T),dim=0)

def ci(x):
    lo,hi=bounds(w@x)
    return f'{x.mean():+.5f} [{lo:+.5f}, {hi:+.5f}]'

def grp(x,key):return x[...,cols[key]].mean(-1)

def table_reader(stack,name,header):
    r=csv.reader(stack.enter_context(gzip.open(orig/(name+'.tsv.gz'),'rt',encoding='utf8')),delimiter='\t')
    assert next(r)==header
    return r

def compare(r,tag,mode,data):
    # Require every identifier AND every float to agree, not just grouped scores.
    values=torch.stack(list(data.values()),-1).flatten(0,2)
    rows=[]
    for i,s,j in it.product(range(512),subjects,slots):
        rec=next(r);assert rec[:5]==[tag,mode,str(i),s,j or '∅']
        rows.append(list(map(float,rec[5:])))
    seen=torch.tensor(rows,dtype=T);assert values.shape==seen.shape
    return (seen-values).abs().max().item(),values.numel(),len(rows)

def amounts(y):
    def mass(chars):return y[...,model.encode(chars)].sum(-1)
    p=mass(P);a=mass(A);e=p+a;sing=mass('唱')
    o=torch.stack([mass(ch)[:,i] for i,ch in enumerate('你我')],1)
    see=mass('見')
    d={'P':p,'A':a,'Z':mass(Z),'要':mass('要'),'起':mass('起')}
    d['rest']=1-sum(d.values())
    d.update({'PA':e,'Q':a/e,'O':o,'唱':sing,'Qpair':sing/(sing+o),'Qno見':(a-see)/(e-see)})
    return d

def check_stored(pr):
    with ExitStack() as stack:
        s=table_reader(stack,'scores',['frame','mode','row','subject','slot',*'P A Z 要 起 rest PA Q O 唱 Qpair Qno見'.split()])
        p=table_reader(stack,'paths',['frame','mode','row','subject','slot',*'Pr想 Pr想P Pr想A Pr想要 Pr想要P Pr想要A Pr想起 Pr想起P Pr想起A O。|想 唱。|想 O了|想 唱歌|想 OA|想'.split()])
        keep={};measurements={'scores':[],'paths':[]}
        for f in frames:
            for r,mode in enumerate(('stock','off')):
                y=pr[tails.index(f),r];v=amounts(y);keep[f,mode]=v
                measurements['scores'].append(compare(s,f,mode,v))
        for r,mode in enumerate(('stock','off')):
            entry=pr[0,r,...,model.id['想']];d=keep['想',mode]
            paths={'Pr想':entry,'Pr想P':entry*d['P'],'Pr想A':entry*d['A']}
            for f in ('想要','想起'):
                hit=entry*d[f[-1]];paths['Pr'+f]=hit
                for cat in 'PA': paths['Pr'+f+cat]=hit*keep[f,mode][cat]
            for start,end in [('O','。'),('唱','。'),('O','了'),('唱','歌'),('O','A')]:
                y=pr[tails.index('想'+start),r]
                paths[start+end+'|想']=d[start]*y[...,model.encode(A if end=='A' else end)].sum(-1)
            measurements['paths'].append(compare(p,'joint',mode,paths))
            for key in ['empty','N','C','B']:
                line='paths '+mode+' '+key+' '+' '.join(f'{grp(z,key).mean():.9f}' for z in list(paths.values())[-5:]);required(line)
        assert next(s,None) is None and next(p,None) is None
        for name,values in measurements.items():
            diffs,nums,nrow=zip(*values)
            print('recomputed',name+'.tsv.gz','every label and number',sum(nrow),'rows',sum(nums),'numeric entries, max abs error',max(diffs)); assert max(diffs)<1e-9
        return keep

def dist(y):
    # Per prompt, excluding the blank arm. Pairwise L1 TV for distributions;
    # absolute difference for binary choice probabilities.
    if y.ndim==3: v=y[:,:,1:]; out=(v.unsqueeze(-1)-v.unsqueeze(-2)).abs()
    else:
        v=y[:,:,1:];out=torch.cdist(v,v,p=1)/2
    return out.mean(1)

def judge(matrices):
    # Compute cut weight from vertex degrees and each trio's three edges.
    # Distances are symmetric and hollow. Derive the complement by subtraction.
    degree=matrices.sum(-1); total=degree.sum(-1)/2
    a=matrices[:,aa,bb];d=matrices[:,aa,cc];e=matrices[:,bb,cc]
    inside=a+d+e
    member_degrees=degree[:,ix]
    cut=member_degrees.sum(-1)-2*inside
    outside=total[:,None]-cut-inside
    scores=cut/18-inside/6-outside/30
    internal=torch.stack((a+d,a+e,d+e),-1)
    margin=(member_degrees-internal)/6-internal/2
    rank=(scores>=scores[:,:1]).sum(1)
    passes=(rank<=4)&(scores[:,0]>.005)&(margin[:,0].amin(1)>0)
    return scores,margin,rank,passes

def check_rank(ds,tag,bootstrap=False,showgrid=False):
    # panels[0] is C, panels[-1] B. Only run grid on 想 and benchmark controls.
    which=panels if showgrid else panels[[0,-1]]
    matrices=ds.mean(0)[which[:,:,None],which[:,None,:]]
    scores,margins,rank,passes=judge(matrices)
    if showgrid:
        msg=f'panel-grid {tag} pass {int(passes.sum())}/{len(which)} top4 {int((rank<=4).sum())} rank1 {int((rank==1).sum())} rank range {int(rank.min())} {int(rank.max())} score range {scores[:,0].min():.6f} {scores[:,0].max():.6f}'
        required(msg);print(msg)
    for i,name in ((0,'C'),(-1,'B')):
        panel=which[i];active=''.join(markers[q] for q in panel)
        def group(j):return ''.join(active[q] for q in trios[j])
        best=group(scores[i].argmax());terms=' '.join(f'{v:+.5f}' for v in margins[i,0])
        msg=f'rank {tag} {name} score={scores[i,0]:+.6f} {int(rank[i])}/84 margins {terms} pass {bool(passes[i])} best {best}'
        if bootstrap:
            mat=ds[:,panel[:,None],panel[None,:]].reshape(512,81)
            sample=(w@mat).reshape(nb,9,9); bs,_,br,bp=judge(sample)
            lo,hi=bounds(bs[:,0]);msg+=f'  99%score=[{lo:+.6f}, {hi:+.6f}] boot_pass={int(bp.sum())}/{nb} boot_rank1={int((br==1).sum())}/{nb}'
            winners=[group(j) for j in range(len(trios)) if sum((scores[i]>=scores[i,j]).tolist())<=4 and scores[i,j]>.005 and min(margins[i,j])>0]
            other=f'qualifying trios {tag} {name} {len(winners)} {winners}';required(other);print(other)
        required(msg);print(msg)
        if tag=='想 stock full' and name=='C':
            required(f'{scores[i,0]:+.6f}',brief);required(f'{int((br==1).sum())}/{nb}',brief)
    return passes,[f'{int(rank[i])}/84' for i in [0,-1]]

def conditional(y,drop):
    z=y.clone();z[...,model.encode(drop)]=0;return z/z.sum(-1,keepdim=True)

def verify_distances(pr,keep):
    results={};ranks={};maxerr=0;nums=0;nrow=0
    with ExitStack() as stack:
        dfile=table_reader(stack,'distances',['frame','mode','row',*[''.join(pair) for pair in it.combinations(markers,2)]])
        for f in frames[:3]:
            for r,mode in enumerate(('stock','off')):
                y=pr[tails.index(f),r];q=keep[f,mode]['Q']
                for key in ('Q','full','Han'):
                    if key=='Q': ds=dist(q)
                    elif key=='full': ds=dist(y)
                    else:
                        han=conditional(y,Z);assert (amounts(han)['Q']-q).abs().max()<1e-10
                        ds=dist(han);del han
                    rows=[]
                    for i in range(len(ds)):
                        rec=next(dfile);assert rec[:3]==[f,mode+'-'+key,str(i)]
                        rows.append(list(map(float,rec[3:])))
                    ref=torch.tensor(rows,dtype=T);v=ds[:,left,right];assert v.shape==ref.shape
                    maxerr=max(maxerr,(ref-v).abs().max().item());nums+=v.numel();nrow+=len(ds)
                    tag=' '.join((f,mode,key));results[tag],ranks[tag]=check_rank(ds,tag,f=='想',f=='想')
            warm=pr[tails.index(f),0].pow(1/.85); warm/=warm.sum(-1,True)
            check_rank(dist(warm),f+' T=.85 full'); del warm
        assert next(dfile,None) is None
    print('recomputed distances.tsv.gz every label and number',nrow,'rows',nums,'numeric entries, max abs error',maxerr);assert maxerr<1e-9
    for name,key in [('Full distribution','stock full'),('Condition on Han characters only','stock Han'),('Remove direct copying on the same text','off full'),('Both restrictions','off Han'),('Person vs action choice alone','stock Q')]:
        line='| '+' | '.join([name,*ranks['想 '+key]])+' |';required(line,brief);print(line)
    a,both=ranks['想要 stock full'];assert a==both
    p,q=ranks['想要 off full'];u,v=ranks['想起 stock full']
    required(f'After 想要 the full stock rank was {a} on both panels, but without copying it was {p} on C and {q} on B. After 想起 even the stock ranks were {u} and {v}.',brief)
    required('ranked '+ranks['想 stock full'][0]+' after 想 on the full distribution but '+ranks['想 stock Q'][0]+' on person vs action alone',index)
    all4=torch.stack([results['想 '+mode+' '+metric] for mode in ('stock','off') for metric in ('full','Han')]).all(0)
    print('all four TV tests pass',int(all4.sum()),'of',len(all4),'Q pass stock/off',int(results['想 stock Q'].sum()),int(results['想 off Q'].sum()))
    required(f'{int(all4.sum())} of {len(all4)} panels',brief)
    for r in ['stock','off']:required(f'passed {int(results["想 "+r+" Q"].sum())}/{len(all4)}',brief)
    return bool(results['想 stock full'][0]),bool(all4[0] and all4[-1])

def power(y,keep):
    # Unseen artificial indicator uses the blocked token column so no real mass is displaced into it.
    for uniform in (True,False):
        d=y.clone()
        if uniform:
            d.fill_(1/(d.size(-1)-1));d[...,1]=0
            out,_=check_rank(dist(d),'homogeneous unplanted');assert not out.any()
        assert not d[...,1].any()
        d[:,:,1:4,:]*=.95;d[:,:,1:4,1]=.05
        out,_=check_rank(dist(d),('homogeneous' if uniform else 'positive stock 想')+' +5% new shared outcome');assert out.all()
        del d
    # For the homogeneous plant the only nonzero distances are 0.05 between groups.
    toy=torch.zeros(1,15,15,dtype=T);toy[:,:3,3:]=.05;toy[:,3:,:3]=.05
    assert judge(toy[0][panels[:,:,None],panels[:,None,:]])[3].all()
    # False specificity risk: what other control trios also clear the action-shift bar?
    names=[]; total=0
    qs=[keep['想',mode]['Q'].mean(1) for mode in ['stock','off']];bs=[w@z for z in qs]
    for triple in it.combinations(range(4,16),3):
        total+=1;ids=list(triple);ok=True
        for test,boot in zip(qs,bs):
            for k in ('C','B','empty'):
                residual=[j for j in cols[k] if j not in ids]
                if test[:,ids].mean(0).min()<=test[:,residual].mean():ok=False;break
                if torch.quantile(boot[:,ids].mean(1)-boot[:,residual].mean(1),.005)<=.05:ok=False;break
            if not ok:break
        if ok:names.append(''.join(slots[j] for j in ids))
    line=f'Q power: unrelated control-only trios clearing joint common bar vs residual C/B and empty {len(names)} of {total} {names}'
    required(line);print(line)

def contrast(keep,pr):
    print('D105 masked T=1. Columns P,A,Q(想), Q(想要), Q(想起). Each ratio before averaging.')
    tab=[keep[f,'stock'][metric] for f,metric in [('想','P'),('想','A'),('想','Q'),('想要','Q'),('想起','Q')]]
    for label,g in [('Nothing','empty'),*[(u,u) for u in neg],('Trio','N'),('C','C'),('B','B')]:
        line='| '+' | '.join([label,*[f'{grp(x,g).mean():.2%}' for x in tab]])+' |';print(line);required(line,brief)
    for ch in '你唱':
        x=pr[1,0,:,0,:,model.id[ch]]
        v,u=[f'{x[:,j].mean():.2%}' for j in [0,1]]
        line=f'我想 to 我不想 ({ch}) {v} → {u}';print(line,'paired Δ',ci(x[:,1]-x[:,0]))
        required(v+' → '+u,index);required('from '+v+' to '+u,brief)
    allpass=True
    for r,mode in enumerate(['stock','off']):
        for f in frames:
            v=keep[f,mode]
            for metric in (['Q','Qpair','Qno見'] if f=='想' else ['Q']):
                q=v[metric].mean(1)
                for g in ('empty','C','B'):
                    delta=torch.stack([grp(q,h)-grp(q,g) for h in ['N',*neg]],1)
                    lo,hi=bounds(w@delta);avg=delta.mean(0)
                    passed=bool(lo[0]>.05 and (avg[1:]>0).all())
                    line=' '.join(f'{k}={y:+.5f} [{l:+.5f}, {h:+.5f}]' for k,y,l,h in zip(['N',*neg],avg,lo,hi))
                    required(f'contrast {f} {mode} {metric} vs {g} {line} bar {passed}')
                    if f!='想' or metric!='Q':continue
                    allpass&=passed
                    a,b1,b2=100*avg,100*lo,100*hi
                    text=' '.join(f'{k} {y:+.2f} [{l:+.2f}, {h:+.2f}]' for k,y,l,h in zip(['N',*neg],a,b1,b2))
                    required(f'Q pp vs {g} {mode} {text}')
                    print('G3 Q pp vs',g,mode,text,'pass',passed)
                    if g=='C':
                        required(f'{a[0]:+.2f} [{b1[0]:+.2f}, {b2[0]:+.2f}]',brief)
                        if r==0:required(', '.join(f'{k} {y:+.2f}' for k,y in zip(neg,a[1:])),brief)
                    if not r:
                        required(f'{a[0]:+.2f}',brief)
                        if g=='empty':
                            for k in 'PA':
                                z=v[k];u=(grp(z,'N')-grp(z,g)).mean()*100
                                print('absolute',k,'N minus blank pp',f'{u:+.2f}');required(f'{u:+.2f}',brief)
        for g in cols:
            q=[grp(keep[f,mode]['Q'].mean(1),g) for f in frames[1:]]
            j=q[0]-q[1];k=q[2]-q[3]
            required(f'frame Q difference {mode} {g} 想要−想起 {ci(j)} 要−起 {ci(k)} interaction {ci(j-k)}')
    return allpass

def sensitivity(keep,pr):
    # Averages of local mass substitutions, split the net change symmetrically over the two orders.
    p=keep['想','stock']['P'];a=keep['想','stock']['A']
    ratio=lambda p,a:a/(p+a)
    a0,p0=a[:,:,:1],p[:,:,:1];a1,p1=a[:,:,1:4],p[:,:,1:4]
    change=ratio(p1,a1)-ratio(p0,a0)
    via_p=(ratio(p1,a0)-ratio(p0,a0)+ratio(p1,a1)-ratio(p0,a1))/2
    print('Verifier diagnostic only: average two-order substitution of P/A into Q; N minus blank pp through P/A',*[f'{100*x.mean():+.4f}' for x in (via_p,change-via_p)],'total',f'{100*change.mean():+.4f}')
    for f in ('想起','想要'):
        y=pr[tails.index(f),0];aa=y[...,model.encode(A.replace('來',''))].sum(-1);p=keep[f,'stock']['P']
        q0=(aa/(aa+p))[:,:,0].mean()
        print('post hoc remove 來 from A blank after',f,f'{q0:.2%}');required(f'{q0:.2%}',brief)
    y=pr[1,0];v=y.mean((0,1));n=y[:,:,1:4]
    for k in ['C','B']:
        ctrl=y[:,:,cols[k]]
        def mean_abs(a,b):return torch.mean((a-b).abs(),(0,1,2))/2
        def within(a):
            i,j=zip(*it.combinations(range(a.size(2)),2));return mean_abs(a[:,:,i],a[:,:,j])
        across=sum(mean_abs(n[:,:,i:i+1],ctrl) for i in range(3))/3
        terms=across-(within(n)+within(ctrl))/2
        top=terms.argmax().item();leader=model.vocab[top]
        share=terms[model.encode(P+A)].sum()/terms.sum();mean_n=v[1:4,top].mean();mean_c=v[cols[k],top].mean()
        print('signed score decomposition',k,'total',f'{terms.sum():+.6f}','P+A share',f'{share:.2%}','leader',leader,f'{terms[top]:+.6f}',f'{mean_n:.5f}',f'{mean_c:.5f}')
        required(f'by id 想 stock {k} sum={terms.sum():+.6f} largest terms: char:contribution/N_mean/control_mean {leader}:{terms[top]:+.6f}/{mean_n:.5f}/{mean_c:.5f}')
        if k=='C':
            required(f'{share:.2%}',brief);required(f'{leader} was the largest term ({terms[top]:+.6f})',brief)
            required(f'{mean_n:.5f} for the trio vs {mean_c:.5f} for C',brief)
            z=dist(conditional(y,leader)).mean(0)[:9,:9];sc,_,rk,passed=judge(z.unsqueeze(0))
            print('condition out',leader,'C',f'{int(rk)}/84',f'{sc[0,0]:+.6f}',bool(passed[0]));required(f'left rank {int(rk)}/84',brief)
        else:required(f'On B the largest term was {leader} instead',brief)

@torch.inference_mode()
def main():
    global model,w
    stamps=json.loads(Path('snapshot.json').read_text());assert state()==stamps
    print('D105-v independent replay. P',P,'A',A,'C',c,'B',b,'negative',neg)
    model,pr=predict();assert os.nice(0)>=15
    w=resampler();keep=check_stored(pr)
    g1,g2=verify_distances(pr,keep)
    power(pr[1,0],keep)
    g3=contrast(keep,pr)
    sensitivity(keep,pr)
    gates=[g1,g2,g3];verdict=['REFUTED','PARTIALLY SUPPORTED','PARTIALLY SUPPORTED','SUPPORTED'][sum(gates)]
    print('G1 replication, G2 survival, G3 common action shift',gates,f'{sum(gates)}/3',verdict)
    required(f'{gates} {sum(gates)}/3 {verdict}');required(f'{verdict}, {sum(gates)}/3',brief);required(f'{verdict} {sum(gates)}/3',index)
    assert stamps==state()
    print('End SHA256',sha(weight),'D105 directory, inputs, verifier registration unchanged. Numeric audit complete.')

if __name__=='__main__':
    with open('output.txt','a',buffering=1) as f, redirect_stdout(f):main()
