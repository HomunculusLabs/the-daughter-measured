"""D137-v. Run with the card's dpy from this folder. Never import the author's code.
Prove every sampled path by evaluating all of its causal decisions against the
weight file. A saved continuation is only a candidate witness, not ground truth.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import csv,json,hashlib,math,os,time,itertools,re
from collections import defaultdict,Counter
from statistics import fmean
ROOT=Path(__file__).resolve().parent
assert Path.cwd()==ROOT and ROOT.name=='20261227-burn-D137-v'
R=ROOT.with_name('20261227-burn-D137'); D=ROOT.with_name('20261225-burn-D88')
sys.path.insert(0,str(ROOT.parents[1]/'tools'))
from common import load,WDIR
import torch
W=Path(WDIR)/'model.safetensors'; expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
start=time.monotonic()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def log(*a):
    print(*a,file=out,flush=True)
    print(*a,flush=True)
def batches(items,n=24):
    for j in range(0,len(items),n):yield items[j:j+n]
def tsv(p):
    with p.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f,delimiter='\t'))
def lines(p):
    with p.open(encoding='utf-8') as f:
        for line in f:yield json.loads(line)
def show(s):return s.replace('\n','⏎').replace(' ','␠')
err=defaultdict(float)
def near(a,b,k):
    diff=abs(a-b); err[k]=max(err[k],diff); assert diff<2e-12,(k,a,b)
C=dict(tilde='~',lf='\n',stop='。',comma='，',wind='風',wine='酒')
SP=set('~＊\n 。，？！'); BR=('來了','我的名字'); EX=SP|set(C.values())|set(''.join(BR))
RULES=['left','right','target','on_stop','on_tilde','off_tilde','late','ban','keywind']
P=defaultdict(dict); E={}; visited=set(); raw=''; states=Counter()

def arms():
    spec={'bare':('stock',lambda x:x)}
    for name,c in C.items():
        spec[name]=('stock',lambda x,c=c:c+x)
        spec[name+'_all']=('all',lambda x,c=c:c+x)
    for cut in RULES:spec['tilde_'+cut]=(cut,lambda x:'~'+x)
    for a,b in [('tilde','wind'),('wind','tilde')]:
        spec[a+'_first3_'+b]=('stock',lambda x,a=a,b=b:C[a]+x+P[b][x]['page'][2:5])
    for a,b in itertools.product(C,repeat=2):
        if a==b or 'tilde' in (a,b):spec[f'forced_{a}_{b}']=('stock',lambda x,a=a,b=b:C[a]+x+'來了'+C[b])
    return spec

def cycle(s):
    # First return distance in the doubled text yields the primitive period.
    k=(s+s).index(s,1); p=s[:k]; assert p*(len(s)//k)==s
    return min([p[i:]+p[:i] for i in range(k)],key=lambda t:tuple(map(m.id.__getitem__,t)))

def audit_paths():
    for r in lines(R/'edges.jsonl'):
        assert set(r)=={'rule','state','out'} and r['rule'] in ('stock','ban')
        a=(r['rule'],r['state']); assert a not in E and len(a[1])==65 and len(r['out'])==64
        E[a]=r['out']; states[a[0]]+=1
    for r in lines(R/'paths.jsonl'):
        x=r['x']; assert x==V[r['i']] and 0<=r['i']<len(V) and x not in P[r['condition']]
        P[r['condition']][x]=r
    spec=arms(); assert P.keys()==spec.keys()
    longest=0; anchors={}
    for name,(action,fmt) in spec.items():
        assert set(P[name])==set(V)
        for x in V:
            r=P[name][x]; p=fmt(x); s=r['page']; rule='ban' if action=='ban' else 'stock'
            assert r['prompt']==p and s.startswith(p) and len(s)==129 and r['intervention']==action and r['rule']==rule
            hist={}
            while s[-65:] not in hist:
                a=s[-65:];hist[a]=len(s);assert len(hist)<=64
                visited.add((rule,a));s+=E[rule,a]
            j=hist[s[-65:]]; repeat=s[j:]; motif=cycle(repeat)
            assert (j-129)==64*r['skip'] and len(repeat)==r['blocks']*64
            assert r['motif']==motif and r['y']==int(x in repeat)
            assert '＊' not in s[len(p):] and (rule!='ban' or '~' not in s[len(p):])
            assert set(s)<=set(V)
            if name in C:assert r['ever_cue']==(p[0] in s[len(p):])
            if name in ('bare','tilde'):
                while len(s)<257:s+=E[rule,s[-65:]]
                anchors[name,r['i']]=(show(s[:257]),show(motif))
            longest=max(longest,len(hist))
    assert visited==set(E)
    log('PATH CERTIFICATES',len(P),'arms',sum(map(len,P.values())),'paths; censored 0; graph',dict(states),'all edges reached; longest proof edges',longest,'of cap 64')
    z={r['motif']:r['canonical'] for r in tsv(D/'basins.tsv')}; old={}
    for r in tsv(D/'openings.tsv'):
        a=({'raw':'bare','marked':'tilde'}[r['form']],int(r['id'])); assert a not in old
        old[a]=(r['first_257_incl_prompt'],z[r['motif']])
    assert anchors==old
    log('D88 independently checked first 257 inclusive and canonical primitives',f'{len(anchors)}/{len(old)}')
    for a in ('bare','tilde'):
        s=[r['motif'] for r in P[a].values()]; n=sum(r['y'] for r in P[a].values());assert (n,len(set(s)))=={'bare':(7,25),'tilde':(107,127)}[a]
        log(a,'survivors',f'{n}/{len(s)}','distinct texts',len(set(s)),'expected survivors under label permutation',f'{fmean(len(set(x)) for x in s):.6f}')

def singleton(c):
    # Only one available token: both attention maps are exactly identity.
    def norm(x):return x*torch.rsqrt(torch.mean(x*x)+1e-6)
    w=m.W; h=m.embed[m.id[c]]
    for layer in range(m.c['layers']):
        a=f'layers.{layer}.';u=norm(h)
        for i in range(m.c['heads']):
            p=a+f'heads.{i}.'; h=h+w[p+'o'].mv(w[p+'v'].mv(u))
        h=h+w[a+'second'].mv(torch.relu(w[a+'first'].mv(norm(h))))
    return w['pointer.k'][:64].mv(norm(h))

# Have stock forward itself perform masked or swapped pointer softmax. No generation
# code, cached incremental values, or post-softmax deletion logic from the run.
stockdraws=Counter(); minimum=math.inf; probes=defaultdict(list); totals=Counter()
def scores(ids,action='stock',record=False):
    original=m._scores; capture=[]
    def intercept(h,key,idx):
        z=original(h,key,idx)
        if key!='pointer':return z
        if record:capture.append(h)
        if action in ('stock','ban'):return z
        if action=='keywind':
            # Compute just ONE slot as a hybrid vector, not a change in probability.
            coords=torch.cat((K['風'].expand(len(h),-1),h[:,1]@m.W['pointer.k'][64:].T),dim=-1)
            z[:,1:,1]=torch.einsum('btd,bd->bt',h[:,1:]@m.W['pointer.q'].T,coords)/math.sqrt(m.c['width'])+m.W['position.2'][1:ids.shape[1],1]
            return z
        slot={'left':0,'right':2}.get(action,1)
        # For a page AX..., each query index t is the corresponding 1-based draw.
        cut=torch.ones_like(ids,dtype=torch.bool)
        if action=='on_tilde':cut=ids.eq(m.id['~'])
        elif action=='off_tilde':cut=ids.ne(m.id['~'])
        elif action=='on_stop':cut=ids.eq(m.id['。'])
        else:assert action in ('left','right','target','all','late')
        cut[:,:{'late':4,'all':1}.get(action,2)]=False
        z[:,:,slot][cut]=-torch.inf
        return z
    cache={}; m._scores=intercept
    try: lp=m.forward(ids,cache)
    finally:del m._scores
    if action=='ban':lp[:,:,0]=-torch.inf
    return lp,cache['copy'],capture[0] if record else None

def encode(strings):
    return torch.tensor([[m.id[c] for c in s] for s in strings],dtype=torch.long)

def certify(strings,prompt_len,action,rows=None):
    global minimum
    ids=encode(strings); b=ids[:,:-1]; record=rows is not None and rows[0]['condition']=='tilde'
    lp,cp,h=scores(b,action,record)
    lp[:,:,1]=-torch.inf
    pred=lp[:,prompt_len-1:].argmax(-1); truth=ids[:,prompt_len:]
    assert torch.equal(pred,truth),(action,strings[0],(pred!=truth).nonzero()[:10].tolist())
    win=lp[:,prompt_len-1:].topk(2).values.exp(); minimum=min(minimum,float((win[...,0]-win[...,1]).min()))
    stockdraws[action]+=truth.numel();totals['blocks']+=len(strings)
    if rows is None or not (rows[0]['condition'] in C or action=='ban'):return
    # Rebuild every native metadata field from the stock cache, including all pivot times.
    pr=lp.exp(); ban=action=='ban'
    for j,r in enumerate(rows):
        s=strings[j]; c,x=s[:2]; k=r['i']; f=s.find(x,2); first=f-1 if f!=-1 else None
        reduced=pr[j].clone();reduced[:,k]-=cp[j,:,1]; reduced[:,1]=-1
        if ban:reduced[:,0]=-1
        nw=reduced.argmax(-1); piv=[t for t in range(1,128) if s[t+1]==x and int(nw[t])!=k]
        if ban:
            if r['y']:
                totals['ban survivors']+=1;totals['ban pivots']+=int(first in piv)
                if x not in SP:totals['ban ordinary']+=1;totals['ban ordinary pivots']+=int(first in piv)
            continue
        assert r['first_draw']==first and r['cue_first_draw']==(s[2:].find(c)+1 or None)
        assert r['pivots']==len(piv) and r['orig_key_flips_t']==piv and r['first_pivot']==int(first in piv)
        for u in range(3):near(r[f'intact_sum{u}'],float(cp[j,2:,u].sum()),'summed_mass')
        if first:
            t=first; w=cp[j,t]; prob=float(pr[j,t,k]); mass=float(w[1]); other=float(w[0]) if c==x else 0.
            assert r['predecessor']==s[t] and r['prior_cue']==(c in s[2:t+1]) and r['winner_without']==V[int(nw[t])]
            assert r['pointer_top']==(int(w.argmax())==1)
            for field,value in [('mass',mass),('pX',prob),('copy_share',mass/float(w.sum())),('othercopy',other),('vocab',prob-mass-other)]:near(r[field],value,field)
        totals['native trace rows']+=1
        if record and x not in SP:
            for mark in ('。','~'):
                t=s.find(mark,2,128)
                if t==-1 or (f!=-1 and f<=t):continue
                # Fixed page, fresh softmax from final state and unnormalized logits.
                U=h[j,:t+1]; q=m.W['pointer.q'].mv(U[-1]); key=U@m.W['pointer.k'].T
                left=key[:-1,:64]@q[:64]; right=key[:,64:]@q[64:]; raw=right.clone();raw[1:]+=left
                bias=m.W['position.2'][t,:t+1]; logits=m.unembed.mv(U[-1])+m.W['bias'][t]
                for subst,vec in K.items():
                    raw[1]=q[:64].dot(vec)+right[1]
                    probs=torch.cat((logits,raw/math.sqrt(128)+bias)).softmax(0); ptr=probs[len(V):]
                    value=probs[:len(V)].index_add(0,b[j,:t+1],ptr); value[1]=0.
                    if subst=='~':
                        near(float((value-pr[j,t]).abs().max()),0.,'fixed_prob');near(float(ptr[1]),float(cp[j,t,1]),'fixed_pointer')
                    probes[mark,subst].append((float(ptr[1]),int(value.argmax())==k,s[t+1]==x,r['y'],t in piv))

def cert_all():
    for name,(action,fmt) in arms().items():
        for xs in batches(V):
            rows=[P[name][x] for x in xs];certify([r['page'] for r in rows],len(fmt(xs[0])),action,rows)
        log('REPLAY',name,action,len(P[name]),'pages exact; cumulative decisions',sum(stockdraws.values()))
    for rule in states:
        for batch in batches([s+E[k,s] for k,s in E if k==rule]):certify(batch,65,rule)
    log('Causal model certificates',dict(stockdraws),'generated decisions',sum(stockdraws.values()),'min normalized margin',f'{minimum:.10g}','counts',dict(totals))
    assert minimum>1e-10 and f'"verified_generated":{sum(stockdraws.values())}' in raw and f'"verified_blocks":{totals["blocks"]}' in raw
    for mark in ('。','~'):
        for group in ('opportunity','first_X','Y_first_X'):
            text=[]
            for sub in K:
                a=[e for e in probes[mark,sub] if group=='opportunity' or (e[2] and (group=='first_X' or e[3]))]
                text.append(f'{show(sub)}:{fmean(e[0] for e in a):.6f}:{sum(e[1] for e in a)}')
            line=f'FIXED {mark} {group} n {len(a)} pivots {sum(e[4] for e in a)} delayed_key:mean_raw_slot1_mass:X_wins '+ ' '.join(text)
            assert line in raw,line;log(line)

def grid():
    tab=tsv(R/'probes.tsv');i={(r['bridge'],r['A'],r['C'],r['sample']):r for r in tab};assert len(i)==len(tab)
    clean=torch.tensor([x not in EX for x in V]); n=0
    for bridge in BR:
        prob={};controls={}
        for a,c in itertools.product(C.values(),repeat=2):
            inp=encode([a+x+bridge+c for x in V]);cache={}
            p=m.forward(inp,cache)[:,-1].exp(); cp=cache['copy'][:,-1]
            mass=cp[:,1]; fraction=mass/cp.sum(1); px=p.diag().clone();p[:,1]=0.
            xs=torch.arange(len(V)); win=p.argmax(1); p[xs,xs]-=mass
            flip=win.ne(p.argmax(1)); assert torch.all(~flip | win.eq(xs));n+=len(V)
            for label,mask in [('all',torch.ones_like(clean)),('balanced',clean)]:
                r=i.pop((bridge,show(a),show(c),label))
                assert int(r['n'])==int(mask.sum()) and int(r['wins'])==int(win.eq(xs)[mask].sum()) and int(r['pivots'])==int(flip[mask].sum())
                for field,f in [('mass',mass),('share',fraction),('pX',px)]:near(float(r[field]),float(f[mask].mean()),'grid_'+field)
                if label=='balanced':prob[a,c]=float(mass[mask].mean()); controls[a,c]=(int(win.eq(xs)[mask].sum()),int(flip[mask].sum()))
        gaps=[]
        for c in C.values():
            alt={a:prob[a,c] for a in C.values() if a!=c}; delta=prob[c,c]-fmean(alt.values());gaps.append(delta)
            top=max(alt,key=alt.get);log('COLUMN',bridge,show(c),'same %.6f delta %.6f best_other %s %.6f'%(prob[c,c],delta,show(top),alt[top]),'matched wins/pivots',controls[c,c])
        pos=sum(x>0 for x in gaps);delta=fmean(gaps); log('D',bridge,'balanced n',int(clean.sum()),'positive',f'{pos}/{len(gaps)}','difference',f'{delta:.6f}','pass',delta>=.05 and pos>=4)
        assert f'difference {delta:.6f} positive_columns {pos}/6 bar 0.05 and 4/6 pass {delta>=.05 and pos>=4}' in raw
    assert not i;log('GRID verified all cells of',len(tab),'TSV records;',n,'model inputs')

def free():
    # Decode the example from scratch, rolling stock _push one symbol at a time.
    for name in ('tilde','tilde_on_stop','tilde_target'):
        action=arms()[name][0];s='~春';w=[m.id['~']]; seen={}
        while True:
            w=m._push(w,m.id[s[-1]])
            if len(w)==65 and len(s)>128:
                assert m.decode(w)==s[-65:];u=tuple(w)
                if u in seen:break
                seen[u]=len(s);assert len(seen)<=64
            lp,_,_=scores(torch.tensor([w]),action if len(s)<=128 else 'stock')
            y=lp[0,-1];y[1]=-torch.inf;s+=V[int(y.argmax())]
        r=P[name]['春'];assert s[:129]==r['page'] and cycle(s[seen[u]:])==r['motif']
        log('DIRECT',name,show(s[:16]),'canonical',show(r['motif']),'proof length',len(s))
    poem=m.generate('~',80,temperature=.85,seed=20261227); assert (R/'poem.txt').read_text()==poem+'\n' and json.dumps(poem,ensure_ascii=False) in raw
    log('POEM stock ~ n=80 T=0.85 seed 20261227 exact',json.dumps(poem,ensure_ascii=False))

@torch.inference_mode()
def main():
    global raw,m,V,K
    log('D137-v 2026-12-27 CPU PREREG.md',digest(ROOT/'PREREG.md'),'certify.py',digest(ROOT/'certify.py'))
    log('weights sha256 before',digest(W));assert digest(W)==expected
    raw=(R/'output.txt').read_text();assert raw.count(expected)==4 and 'COMPUTE PASS\n--- D137 EXPLORATORY' in raw and raw.endswith('EXPLORATORY COMPUTE PASS\n')
    for p in sorted(R.iterdir()):
        v=digest(p);log('SOURCE',p.name,v)
        if p.name in {'PREREG.md','analyze.py','routes.py','EXPLORATORY.md','probes.tsv','paths.jsonl','edges.jsonl'}:assert v in raw
    try:m=load(threads=1)
    except Exception as e:log('blocked:',repr(e));raise
    assert torch.get_num_threads()==1 and m.embed.dtype==torch.float64 and m.embed.device.type=='cpu'
    V=list(m.vocab);assert len(V)==len(set(V))==384 and V[:2]==['~','＊'] and m.encode(''.join(V))==list(range(len(V)))
    log('torch',torch.__version__,'threads',torch.get_num_threads(),'dtype',m.embed.dtype,'nice',os.nice(0),'vocabulary',len(V))
    K={c:singleton(c) for c in C.values()};K['zero']=torch.zeros_like(K['~'])
    audit_paths();free();grid();cert_all()
    log('MAX ABS ERRORS',dict(err));log('MODEL CERTIFICATION PASS elapsed seconds %.2f'%(time.monotonic()-start))

if __name__=='__main__':
    with open('output.txt','w',encoding='utf-8') as out:
        try:main()
        finally:log('weights sha256 after',digest(W));assert digest(W)==expected
