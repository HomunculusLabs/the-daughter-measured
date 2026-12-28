"""D145-v. Run via dpy after replay.py. Rebuild all designs; check receipts against model-verified records."""
import sys
sys.dont_write_bytecode=True
import hashlib, math, itertools, re, json
from pathlib import Path
from collections import Counter
import torch as t
import torch.nn.functional as F
here=Path.cwd(); orig=here.parent/'20261227-burn-D145'
sys.path.insert(0,str(here.parents[1]))
from tools.common import load, WDIR
assert 'MODEL REPLAY PASS' in Path('output.txt').read_text()
output=(orig/'output.txt').read_text()
lines=output.splitlines()
assert hashlib.sha256(output.encode()).hexdigest() in Path('output.txt').read_text()
reports=[]
def log(*s): reports.append(' '.join(map(str,s)))
def require(s):
    assert s in output,s
    log(s)

def section(prefix,tag):
    hit=[n for n,s in enumerate(lines) if s.startswith(prefix)]
    assert len(hit)==1,hit
    at=hit[0]
    while True:
        at+=1
        assert lines[at].startswith(' '),(prefix,tag,lines[at])
        if lines[at].strip().startswith(tag+' '): return lines[at].strip()

m=load(threads=1);t.set_grad_enabled(False)
assert t.get_num_threads()==1
wt=Path(WDIR)/'model.safetensors'
sha=lambda:hashlib.sha256(wt.read_bytes()).hexdigest()
start=sha(); assert start in output
z=t.load(orig/'scores.pt',map_location='cpu',weights_only=True)
assert hashlib.sha256((orig/'scores.pt').read_bytes()).hexdigest() in output
poems=[m.decode(p) for p in z['poems'].tolist()];N=len(poems)
assert (N,len(set(poems)))==(1536,1536) and all(s[0]=='~' and len(s)==81 for s in poems)
lf=m.id['\n'];dot=m.id['。'];question=m.id['？']
log('D145-v: independently reconstructed inputs and statistics. Stock weight pin before statistics',start)

# Separate incidental implementation check: reproduce the author's incremental error using
# the observed stock prefixes. The sampled draws themselves are checked in replay.py.
def incremental_error():
    from daughter import rms_norm
    w=m.W
    largest=0.
    for batch in z['poems'].long().split(64):
        ids=batch[:,:80];n=len(ids)
        memory={}; values={}
        for j in range(80):
            def att(h,name,i):
                k=memory.setdefault(name,t.zeros((n,81,128),dtype=t.float64)) if name not in memory else memory[name]
                a,b=F.linear(h,w[name+'.k']).chunk(2,dim=-1)
                k[:,j+1,:64]=a;k[:,j,64:]=b
                q=F.linear(h,w[name+'.q'])
                return t.bmm(k[:,:j+1],q.unsqueeze(-1)).squeeze(-1)/math.sqrt(128)+w['position.'+str(i)][j,:j+1]
            h=m.embed[ids[:,j]]
            for level in ['layers.0','layers.1']:
                x=rms_norm(h); msg=[]
                for i in range(2):
                    key=level+'.heads.'+str(i)
                    a=att(x,key,i).softmax(-1)
                    if key not in values: values[key]=t.empty(n,80,128,dtype=t.float64)
                    v=values[key];v[:,j]=F.linear(x,w[key+'.v'])
                    msg.append(F.linear(t.bmm(a.unsqueeze(1),v[:,:j+1]).squeeze(1),w[key+'.o']))
                h=h+sum(msg)
                hidden=F.linear(rms_norm(h),w[level+'.first']).relu()
                h=h+F.linear(hidden,w[level+'.second'])
            x=rms_norm(h)
            logits=F.linear(x,m.unembed)+w['bias'][j]
            q=t.cat((logits,att(x,'pointer',2)),dim=-1).softmax(-1)
            mixed=q[:,:384].scatter_add(1,ids[:,:j+1],q[:,384:])
            if j==0: stock=m.forward(ids).exp()
            largest=max(largest,float((mixed-stock[:,j]).abs().max()))
    log('Exact incremental max',largest)
    require('max abs incremental vs stock all test rows '+f'{largest:.3g}')
    assert largest<=2.61e-15
incremental_error()

# Generate by editing strings (no D145 functions), including the untouched member of every transfer quartet.
def han(a): return 0x4e00<=ord(a)<=0x9fff
def swap(s,i,j):
    u=list(s);u[i],u[j]=u[j],u[i];return ''.join(u)
def permutations(text,r,i):
    assert text[r]=='\n' and han(text[i])
    ru=swap(text,r-1,i-1)
    return [text,ru,swap(ru,r,i),swap(text,r,i)]
def reconstruct():
    controls=[];native=[];donors=[];foils=Counter();d_counts=Counter()
    for idx,text in enumerate(poems):
        base=text[:16]+''.join(ch for ch in text[16:] if han(ch))[:38]
        if len(base)==54:
            donors.append(base)
            d=3+idx%2;d_counts[d]+=1
            for current,other in [('。','？'),('？','。')]:
                bag=None
                for gap in (3*d,2*d):
                    # Build a regular page using three multiples of its period.
                    last=54-gap; alt=54-(5*d-gap)
                    s=list(base);s[-1]=current;s[-9*d]=base[-4*d];s[alt]=base[-2*d]
                    for anchor in (1,2,3): s[-gap*anchor]='\n'
                    s[last-1]=current;s[alt-1]=other;s[-5*d]='！'
                    rm=''.join(s)
                    for flag in (0,1):
                        variants=permutations(swap(rm,last-1,54-5*d) if flag else rm,last,alt)
                        for j,v in enumerate(variants):
                            if bag is None: bag=sorted(v)
                            assert bag==sorted(v) and v[-1]==current and v[:16]==text[:16]
                            last3=[i for i,c in enumerate(v) if c=='\n'][-3:]+[54]
                            assert (len({b-a for a,b in zip(last3,last3[1:])})==1)==(j<2)
                            assert (v[last3[-2]-1]==current)==(not flag and j in (0,2))
                        controls.append(([idx,53,m.id[current],last,alt,flag,-1,1,d],variants))
        for end in range(1,81):
            s=text[:end];current=s[-1];b=s.rfind('\n',0,end-1)
            if b<2 or current in '~\n ' or s[b-1] in '~\n ':continue
            a=s.rfind('\n',0,b);exact=int(a>=0 and end-b==b-a)
            def candidate(i):
                return (2<=i<=end-4 and han(s[i]) and s[i-1] not in '~\n ' and
                        sum(v==current for v in (s[b-1],s[i-1]))==1)
            k=next((x for x in range(3,11) if candidate(b+x) and candidate(b-x)),None)
            if k is None: continue
            for i in (b-k,b+k):
                orig=int(s[b-1]!=current)
                rm=swap(s,b-1,i-1) if orig else s
                assert rm[i-1]!=current and rm[b-1]==current
                foils['Han' if han(rm[i-1]) else 'nonHan']+=1
                variants=permutations(rm,b,i)
                assert variants[orig]==s
                native.append(([idx,end-1,m.id[current],b,i,0,orig,exact,k],variants))
    for key,data in [('c',controls),('a',native)]:
        meta,grids=zip(*data)
        assert t.equal(z[key+'m'],t.tensor(meta))
        width=z[key+'x'].size(-1)
        expected=t.tensor([[m.encode(v.ljust(width,'~')) for v in x] for x in grids],dtype=t.int16)
        assert t.equal(expected,z[key+'x'])
        log(key,'all metadata, both cue orders, both target orders and all input IDs identical; matched quartets',len(data))
        r=z[key+'m']
        assert int((r[:,3]<r[:,4]).sum())*2==len(data)
        if key=='a':
            for field in ('p','w'):
                orig=z[field][r[:,0],r[:,1]]
                assert t.equal(orig,z[key+field][t.arange(len(data)),r[:,6]])
    assert len(donors)==len(set(donors))>=1000
    assert len(set(x[0] for _,x in controls[::8]))==len(donors)
    require(f'controlled n=54 donors={len(donors)} excluded={N-len(donors)} d3={d_counts[3]} d4={d_counts[4]} quartets={len(controls)} rows={4*len(controls)} real={2*len(controls)} sham={2*len(controls)}')
    require('controlled construction: first 16 untouched, 38 Han, gaps (6 or 9) and (8 or 12)')
    require(f'native eligible prefixes={len(native)//2} distinct poems={len(set(u[0] for u,_ in native))} quartets={len(native)} rows={len(native)*4} exactly spaced prefixes={sum(u[7] for u,_ in native)//2} original aligned prefixes={sum(not u[6] for u,_ in native)//2}')
    require(f'native original transfer grids: Han nonmatching cue {foils["Han"]}/{len(native)}')
    log('Template floor 1000 met with distinct actual controlled pages before unique source IDs are used. Native versions include two copies of each untouched prefix by design; not independent.')
reconstruct()

# All observations, not only positives, enter the pooled statistics. Draw donors once,
# then use a flat resampling table to preserve the same paired multiplicities.
rng=t.Generator().manual_seed(145027)
B=2000
resamp=t.randint(N,(B,N),generator=rng)
weights=t.zeros(B+1,N,dtype=t.float64);weights[0]=1
weights[1:].scatter_add_(1,resamp,t.ones_like(resamp,dtype=t.float64))
assert (weights.sum(dim=1)==N).all()
log('central 95% paired bootstrap',B,'whole-poem replicates seed 145027, conditional on fixed calibration')
def aggregate(ids,x):
    g=t.zeros(N,x.shape[-1],dtype=t.float64)
    g.scatter_add_(0,ids[:,None].expand_as(x),x.double())
    return weights@g

def interval(x):
    if not t.isfinite(x[1:]).all(): return [math.nan,math.nan]
    u=sorted(x[1:].tolist())
    def qt(q):
        j=(len(u)-1)*q;i=int(j);return u[i]+(j-i)*(u[i+1]-u[i])
    return [qt(.025),qt(.975)]
def fmt(x,pct=False,brackets=True):
    def number(v):
        if not math.isfinite(v): return 'NA'
        return f'{100*v:.2f}%' if pct else f'{v:+.5f}'
    base=number(x[0].item())
    return base+' ['+', '.join(map(number,interval(x)))+']' if brackets else base

def eqzero(s):return s.replace('-0.00000','+0.00000')

def calls(which,ids,ref,guessers,verbose=False):
    head='CALL '+which
    n=int(ref.sum());np=ids.unique().numel()
    assert f'{head} rows={ref.numel()} poems={np} reference positives={n}' in output,head
    if verbose:log(head,'rows='+str(ref.numel()),'poems='+str(np),'reference positives='+str(n))
    answers={}
    for name,call in guessers.items():
        line=section(head+' rows=',name)
        counts=t.bincount((2*call.long()+ref.long()).flatten(),minlength=4)
        tn,fn,fp,tp=map(int,counts)
        assert n==tp+fn
        group=ids.flatten()
        predn=len(t.unique(ids[call]));refn=len(t.unique(ids[ref]))
        val=aggregate(group,t.stack([(ref&call).flatten(),call.flatten(),ref.flatten()],dim=-1))
        precision=val[:,0]/val[:,1];recall=val[:,0]/val[:,2]
        has='[' in line
        check=f'{name} predicted={tp+fp} TP={tp} FP={fp} FN={fn} TN={tn} precision={fmt(precision,True,has)} recall={fmt(recall,True,has)} positive-poems pred/ref={predn}/{refn}'
        if not has and check!=line:
            # D145 displays the descriptive per-cell rates in float32 rather than doubles.
            check=check.replace(fmt(precision,True,False),fmt(precision.float(),True,False)).replace(fmt(recall,True,False),fmt(recall.float(),True,False))
        assert check==line,(which,line,check)
        if verbose: log(check)
        answers[name]=(precision,recall,min(tp+fp,n)>=100 and min(predn,refn)>=30)
    return answers

truth=z['w']==lf;S,V,E=truth.unbind(-1)
id0=t.arange(N)[:,None].expand_as(S)
draw=z['poems'][:,1:]==lf
rule=t.tensor([[s[j]+'\n' in s[:j+1] for j in range(80)] for s in poems])
nat=calls('untouched.ALL vs S',id0,S,{'V':V,'E':E,'ever-current-LF':rule},True)['E']
calls('untouched.ALL vs sampled',id0,draw,dict(S=S,V=V,E=E),True)
current=z['poems'][:,:80]
for name,sel in [('after-stop',current==dot),('after-question',current==question),('other-current',(current!=question)&(current!=dot)),('previous-LF',(current==lf).cumsum(1)>0)]:
    calls('untouched.'+name+' vs S',id0[sel],S[sel],{'V':V[sel],'E':E[sel],'ever-current-LF':rule[sel]})
require(f'untouched S LF winners: {S.sum()} lost if muted: {(S&~V).sum()} {100*float((S&~V).sum())/float(S.sum()):.2f}%')
cm=z['cm'];am=z['am'];real=cm[:,5]==0
p=z['cp'];wp=z['cw'];ap=z['ap'];wa=z['aw']
def grid(name,info,probs,winners):
    ref,v,e=(winners[:,:,:3]==lf).unbind(-1);ids=info[:,0,None].expand_as(ref)
    tags={'E':e,'V':v}
    if name in ('real','sham'):
        tags.update({'match-rule':t.tensor([True,False,True,False]).expand_as(ref),'regular-rule':t.tensor([True,True,False,False]).expand_as(ref)})
    for title,k in [('all',slice(None)),('conflict',slice(1,3)),('RM',0),('RU',1),('IM',2),('IU',3)]:
        key=name+'.'+title
        r=calls(key+' vs S',ids[:,k],ref[:,k],{a:b[:,k] for a,b in tags.items()},title in ('all','conflict'))
        if title=='conflict':result=r['E']
        if name in ('real','native') and title in ('all','conflict'):
            calls(key+' constant vs S',ids[:,k],ref[:,k],{'always-LF':t.ones_like(ref[:,k])},True)
        if isinstance(k,int):
            for j,who in enumerate(['S','V','E','S_eq','E_eq'][:probs.size(-1)]):
                x=probs[:,k,j];row=section('CELL MEANS '+name+' ',title+' '+who)
                expected=f'{title} {who} Y={t.logit(x).mean():+.5f} meanP={x.mean():.6f} calls={(winners[:,k,j]==lf).sum()}/{len(x)} '
                assert row.startswith(expected),row
    return result
stress=grid('real',cm[real],p[real],wp[real]);grid('sham',cm[~real],p[~real],wp[~real]);grid('pooled-control',cm,p,wp)
grid('native',am,ap,wa);exact=am[:,7]==1;grid('native.exact',am[exact],ap[exact],wa[exact])
idx=t.unique(am[:,:2],dim=0)
assert len(idx)*2==len(am)
src,at=idx.T
calls('native.untouched unique eligible prefixes vs S',src,S[src,at],{'E':E[src,at],'V':V[src,at]},True)
for tag,sel in [('older',cm[:,3]<cm[:,4]),('newer',cm[:,3]>cm[:,4]),('stop',cm[:,2]==dot),('question',cm[:,2]==question)]:
    keep=real&sel
    sr,vr,er=(wp[keep,1:3,:3]==lf).unbind(-1)
    calls('real.'+tag+'.conflict vs S',cm[keep,0,None].expand_as(sr),sr,dict(E=er,V=vr))
log('Per-cell means and all grid call tables reproduced, including negative cases, shams and naive controls.')

# Orthogonal contrast matrix across RM, RU, IM, IU. A double-check via conflict identity.
contrasts=t.tensor([[.5,-.5,.5,-.5],[.5,.5,-.5,-.5],[0.,-1.,1.,0.],[1.,-1.,0.,0.],[0.,0.,1.,-1.]],dtype=t.float64)
def effects(key,meta,prob):
    Y=t.logit(prob);q=contrasts@Y
    assert (q[:,2]-q[:,0]+q[:,1]).abs().max()<1e-12
    src=meta[:,0];near=meta[:,3]>meta[:,4]
    Q=t.cat([q,q[:,1:2]*t.where(near[:,None,None],1.,-1.)],1)
    sc,vc,ec=q[:,2,:3].unbind(-1)
    assert min(float(u.abs().min()) for u in (sc,vc,ec))>1e-9
    extras=t.stack([sc>0,vc>0,ec>0,ec.sign()==sc.sign(),sc>0,(sc<0)==near,(ec-sc).abs()],1)
    allmeans=aggregate(src,t.cat([Q.flatten(1),extras,t.ones(len(q),1)],dim=1))
    means=allmeans[:,:-1]/allmeans[:,[-1]]
    main=means[:,:-7].view(B+1,6,-1);comp=means[:,-7:]
    head='EFFECT '+key+' '
    assert head+f'quartets={len(q)} poems={len(t.unique(src))} R-newer={int(near.sum())}' in output
    log(head,'quartets',len(q))
    for j,who in enumerate(['S','V','E','S_eq','E_eq'][:main.size(-1)]):
        row=who+' '+' '.join(x+'='+fmt(y) for x,y in zip(('A','P','C','A_R','A_I','newer'),main[:,:,j].T))
        assert eqzero(row)==eqzero(section(head,who)),(head,row,section(head,who))
        if j<3 or key=='real.all':log(row)
    for j,label in enumerate('APC'):
        row='paired E-S '+label+' '+fmt(main[:,j,2]-main[:,j,0]);assert row==section(head,'paired E-S '+label)
        if key=='real.all':log(row)
    for i,label in enumerate(('C_S_positive','C_V_positive','C_E_positive','sameSign','alwaysPositive','newerLF','MAE')):
        row=label+' '+fmt(comp[:,i],i!=6);assert row==section(head,label),(row,section(head,label))
        if key in ('real.all','native.all','sham.all'):log(row)
    if key=='real.all':
        log('Verifier sensitivity, paired percentage-point difference in conflict sign accuracy (newer-LF baseline minus E)',fmt(comp[:,5]-comp[:,3],True))
        log('Verifier sensitivity, newer minus the absolute net placement, pooled stock nats',fmt(main[:,5,0]-main[:,1,0].abs()))
    return main,comp
subs={'all':cm[:,0]>=0,'older':cm[:,3]<cm[:,4],'newer':cm[:,3]>cm[:,4],'stop':cm[:,2]==dot,'question':cm[:,2]==question,'d3':cm[:,8]==3,'d4':cm[:,8]==4}
full={}
for label,s in subs.items():
    for nm,b in [('real',real),('sham',~real)]:
        key=nm+'.'+label;full[key]=effects(key,cm[s&b],p[s&b])
for label,sel in [('all',am[:,0]>=0),('exact',exact),('stop',am[:,2]==dot),('nonstop',am[:,2]!=dot),('R-older',am[:,3]<am[:,4]),('R-newer',am[:,3]>am[:,4])]:
    effects('native.'+label,am[sel],ap[sel])

r,comp=full['real.all'];sh,_=full['sham.all']
assert nat[2] and stress[2]
log('Both classification groups exceed 100 S positives and 100 E predictions, each in at least 30 poems.')
marks={}
def gate(label,x,op,cut,perc=False):
    lo,hi=interval(x); ok={'>':lo>cut,'>=':lo>=cut,'<=':hi<=cut}[op]
    marks.setdefault(label[:2],[]).append(ok)
    side='upper' if op=='<=' else 'lower'
    require(f'{label} {fmt(x,perc)} {side} {op} {cut} '+('PASS' if ok else 'FAIL'))
for title,j in [('H1 S',0),('H3 E',2)]:
    gate(title+' A-|P|',r[:,0,j]-r[:,1,j].abs(),'>=',.5)
    gate(title+' A-|Asham|',r[:,0,j]-sh[:,0,j].abs(),'>=',.5)
    for b in ['older','newer','stop','question']:gate(title+' C '+b,full['real.'+b][0][:,2,j],'>',0.)
gate('H2 S A-|V A|',r[:,0,0]-r[:,0,1].abs(),'>=',.5)
gate('H2 |V A|',r[:,0,1].abs(),'<=',.5)
gate('H3 same sign',comp[:,3],'>=',.8,True)
for label,(pr,rec,_) in [('untouched',nat),('conflict',stress)]:
    gate('H4 '+label+' precision',pr,'>=',.8,True);gate('H4 '+label+' recall',rec,'>=',.8,True)
assert len(marks)==4 and not any(map(all,marks.values()))
require('VERDICT REFUTED 0/4 H1 H2 H3 H4 FAIL FAIL FAIL FAIL')
log('Stock net placement 95% inside ±0.10:',max(map(abs,interval(r[:,1,0])))<=.10)

# Manual line-by-line semantic mapping of every numeric occurrence, including citations,
# compared with the recalculated result groups above. Range labels are original output lines.
link={4:[1],8:[719],14:[1,19,21,91,92,94,98,115,710],18:[23,24],24:[266,284],25:[267,285],26:[268,286],28:[24,266,302,341,380,419,458,494],29:[269,270,701],30:[265,273,277,278,279],31:[142,143,144,147,148,752],35:[26,547,548,567,568,569,576,577,583],37:[748,757,766,773,780],41:[1,2,13,15,20,21,78,85,738]}
index=[1,21,92,266,277,279,719]
follow=[1,24,380,419,458,494]
proposals=json.loads((orig/'followups.json').read_text())
assert len(proposals)<=2 and all(set(x)=={'title','goal'} and all(map(bool,x.values())) for x in proposals)
assert len((orig/'index_line.txt').read_text().splitlines())==1
brief=(orig/'brief.md').read_text()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---') and all(('## '+s) in brief for s in ('Verified','What it means','Open questions'))
# Ignore embedded alphanumerics in the tag daughter-eim1 only. D145, D95, SHA256 are included.
token=re.compile(r'D\d+|SHA256|(?<![\da-zA-Z])[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:/\d+)?%?')
for name,refs in [('brief.md',link),('index_line.txt',index),('followups.json',follow)]:
    count=0
    for lineno,text in enumerate((orig/name).read_text().splitlines(),1):
        nums=token.findall(text)
        if not nums:continue
        receipt_ids=refs[lineno] if isinstance(refs,dict) else refs
        fragment='\n'.join(lines[j-1] for j in receipt_ids)
        missing=[x for x in nums if x not in fragment]
        assert not missing,(name,lineno,missing)
        count+=len(nums);log(name,'line',lineno,'original output.txt',','.join(map(str,receipt_ids)),'tokens',*nums)
    log(name,'numeric/citation tokens located',count,'missing 0')
assert sha()==start
log('End SHA256',sha())
log('No change to files of record. All numeric checks completed. Same-model verifier: stats and artifact check PASS.')
base=Path('output.txt').read_text().split('\nD145-v: independently reconstructed')[0]
Path('output.txt').write_text(base.rstrip()+'\n'+'\n'.join(reports)+'\n')
for row in reports:
    if any(row.startswith(key) for key in ['Exact incremental','controlled n=','native eligible','Verifier sensitivity','H1 ','H2 ','H3 ','H4 ','VERDICT ','End SHA','No change']) or 'tokens located' in row:print(row)
