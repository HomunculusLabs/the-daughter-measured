"""D137. From this directory, run with the campaign's dpy analyze.py.
No project writes, weight edits, downloads or training. All paths for output are local.
Each path is checked by stock teacher forcing. A slide edge includes the draw from
128 inputs and goes from a 65-character state to the next 65-character state.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import csv, hashlib, json, math, time
from collections import Counter
from statistics import mean
from functools import lru_cache
from types import MethodType

HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd()
sys.path.insert(0, str(HERE.parents[1] / 'tools'))
from common import load, WDIR, poem
from daughter import Daughter, rms_norm
import torch

EXPECTED = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
WEIGHT = Path(WDIR)/'model.safetensors'
N, STEP, CAP, B = 384, 64, 64, 48
CUES, BRIDGES = '~\n。，風酒', ('來了','我的名字')
SPECIAL = '~＊\n 。，？！'
NAME = dict(zip(CUES, ('tilde','lf','stop','comma','wind','wine')))
START = time.monotonic()
TALLY = Counter()
MAXERR = 0.
MINMARGIN = float('inf')
EDGES, RESULTS, TRACE = {}, {}, {}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(obj): return json.dumps(obj, ensure_ascii=False, separators=(',',':'))
def show(s): return s.replace('\n','⏎').replace(' ','␠')
def msg(*a): print(*a, file=logfile, flush=True)
def progress(*a): print('wall=%.1fs'%(time.monotonic()-START), *a, flush=True)
def batches(items, n=B):
    for k in range(0,len(items),n): yield items[k:k+n]
def frac(a,b): return f'{a}/{b} ({100*a/b:.2f}%)' if b else 'NA'
def fmt(x): return '%.6f'%x
def tab(name, rows):
    with open(name, 'w', newline='', encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader(); w.writerows(rows)
    msg('TABLE',name,'rows',len(rows),'sha256',sha(name))

def rotate(s,k): return s[k:]+s[:k]
@lru_cache(None)
def primitive(s):
    for k in range(1,len(s)+1):
        if len(s)%k==0 and s[:k]*(len(s)//k)==s:
            p=s[:k]
            return min((rotate(p,j) for j in range(k)),key=M.encode)

def path_of(start,graph):
    seen={}; state=start
    for step in range(CAP+1):
        if state in seen:
            at=seen[state]
            return list(seen)[:at], list(seen)[at:]
        if step==CAP: return list(seen), []
        seen[state]=step
        state=state[-1]+graph[state]

def tests():
    assert primitive('我愛你'*64)==primitive('你我愛'*4) and len(primitive('我愛你'*5))==3
    assert len(primitive('愛'*128+'你'))==129
    states=['我'*65, '我'+'你'*64, '你'*65]
    assert path_of(states[0], dict.fromkeys(states,'你'*64))==(states[:2],states[2:])
    assert [M.encode(s) for s in V]==[[i] for i in range(N)]
    assert V[1]=='＊' and V[0]=='~' and M.c['period']==128 and all(c in M.id for c in CUES+''.join(BRIDGES))
    msg('CHECK vocab 384/384 mask id 1; primitive rotation, transient before a cycle PASS')

# Teacher swap uses a new pointer score matrix built on the same transformer output.
# The incremental version below instead adds the scalar difference term at slot 1.
def single_key(c):
    data=[]
    def capture(self,x,name,index):
        if name=='pointer': data.append((x[0,0]@self.W['pointer.k'].T)[:64])
        return Daughter._scores(self,x,name,index)
    M._scores=MethodType(capture,M)
    try: M.forward(torch.tensor([M.encode(c)]))
    finally: del M._scores
    return data[0]

def repl(self,x,name,index):
    if name!='pointer': return Daughter._scores(self,x,name,index)
    T=x.shape[1]
    k=x@self.W['pointer.k'].T
    shift=torch.zeros_like(k[:,:,:64]); shift[:,1:]=k[:,:-1,:64]; shift[:,1]=WIND
    q=x@self.W['pointer.q'].T
    scores=q@torch.cat((shift,k[:,:,64:]),2).transpose(1,2)/math.sqrt(128)+self.W['position.2'][:T,:T]
    return scores.masked_fill(~torch.ones(T,T,dtype=torch.bool).tril(),-torch.inf)

# draw d (1-based) from AX reads t=d (0-based). Control slots available at t>=2.
# (position to delete, earliest t, optional test on current query id)
CUTS={'all':(1,1,'*'),'left':(0,2,'*'),'target':(1,2,'*'),'right':(2,2,'*'),
      'on_tilde':(1,2,'~'),'off_tilde':(1,2,'!'),'on_stop':(1,2,'。'),'late':(1,4,'*')}

def edit_time(rule,now,t):
    if rule=='*': return torch.ones_like(now,dtype=torch.bool)
    if rule=='!': return now!=0
    return now==M.id[rule]

def verify(ids,pre,lp,arm,check_only):
    global MAXERR, MINMARGIN
    cache={}; x=ids[:,:128]; q=x[:,pre-1:]; real=ids[:,pre:]
    baseline=M.forward(x,cache)[:,pre-1:]
    delta=(lp-baseline).abs().max().item()
    MAXERR=max(MAXERR,delta)
    assert delta<1e-9,(delta,arm)
    TALLY['checked_stock_lp_rows']+=real.numel()
    if check_only: return
    if arm in CUTS:
        j,st,cond=CUTS[arm]
        # Stock raw output probabilities minus the deleted path (common denominator
        # is immaterial to argmax). In generation the logit is excluded pre-softmax.
        p=baseline.exp()
        active=(torch.arange(pre-1,128)[None,:]>=st)&edit_time(cond,q,None)
        mass=cache['copy'][:,pre-1:,j]*active
        p.scatter_add_(2,x[:,None,j,None].expand(-1,real.shape[1],1),-mass[:,:,None])
        assert p.min()>-1e-12
        pred=p
    elif arm=='keywind':
        M._scores=MethodType(repl,M)
        try: pred=M.forward(x)[:,pre-1:].exp()
        finally: del M._scores
    else: pred=baseline.exp()
    pred[...,1]=-1
    if arm=='ban': pred[...,0]=-1
    chosen=pred.argmax(-1)
    assert torch.equal(chosen,real), ('teacher mismatch',arm,(chosen!=real).nonzero()[:4])
    v=pred.topk(2,dim=-1).values
    MINMARGIN=min(MINMARGIN,float((v[...,0]-v[...,1]).min()))
    TALLY['verified_generated']+=real.numel(); TALLY['verified_blocks']+=len(ids)
    if arm in CUTS or arm=='keywind': TALLY['verified_edited_blocks']+=len(ids)
    return baseline,cache['copy']

def block(prompts,arm='stock',arbitrary=None,trace=False):
    # KV implementation of Daughter, with all retained slots re-encoded on a slide.
    n=len(prompts); pre=len(prompts[0]); assert all(len(s)==pre for s in prompts)
    W=M.W; ids=torch.empty((n,129),dtype=torch.long)
    ids[:,:pre]=torch.tensor([M.encode(s) for s in prompts])
    if arbitrary is not None: ids[:,pre:]=arbitrary
    if arm in CUTS or arm=='keywind': assert pre==2
    if arm=='keywind': assert ids[:,0].eq(0).all()
    A=[f'layers.{l}.heads.{h}' for l in range(2) for h in range(2)]
    keys={a:torch.empty((n,129,128),dtype=torch.float64) for a in A+['pointer']}
    vals={a:torch.empty((n,128,128),dtype=torch.float64) for a in A}
    for k in keys.values(): k[:,0,:64].zero_()
    lp=torch.empty((n,129-pre,N),dtype=torch.float64)
    def score(a,h,u,t):
        k=u@W[a+'.k'].T; q=u@W[a+'.q'].T
        K=keys[a]; K[:,t,64:]=k[:,64:]; K[:,t+1,:64]=k[:,:64]
        s=torch.bmm(K[:,:t+1],q[:,:,None]).squeeze(2)/math.sqrt(128)+W['position.'+str(h)][t,:t+1]
        return s,q
    def merge(z,s,t):
        both=torch.cat((z,s),1).softmax(-1)
        return both[:,:N].clone().scatter_add_(1,ids[:,:t+1],both[:,N:])
    for t in range(128):
        x=M.embed[ids[:,t]]
        for l in range(2):
            u=rms_norm(x); add=0
            for h in range(2):
                a=A[2*l+h]
                s,_=score(a,h,u,t)
                vals[a][:,t]=u@W[a+'.v'].T
                v=torch.bmm(s.softmax(-1)[:,None,:],vals[a][:,:t+1]).squeeze(1)
                add=add+v@W[a+'.o'].T
            x=x+add
            x=x+(rms_norm(x)@W[f'layers.{l}.first'].T).relu()@W[f'layers.{l}.second'].T
        s,q=score('pointer',2,rms_norm(x),t)
        if t<pre-1: continue
        z=rms_norm(x)@M.unembed.T+W['bias'][t]
        p=merge(z,s,t); lp[:,t-pre+1]=p.log()
        if arbitrary is not None: continue
        if arm in CUTS:
            j,start,cond=CUTS[arm]
            if t>=start:
                if cond=='*': s[:,j]=-torch.inf
                else: s[:,j].masked_fill_(edit_time(cond,ids[:,t],t),-torch.inf)
                p=merge(z,s,t)
        if arm=='keywind':
            s[:,1]+=(q[:,:64]@(WIND-TILDE))/math.sqrt(128)
            p=merge(z,s,t)
        p[:,1]=-1
        if arm=='ban': p[:,0]=-1
        ids[:,t+1]=p.argmax(1)
    out=verify(ids,pre,lp,arm,arbitrary is not None)
    if arbitrary is not None: return
    if trace: collect_native(ids,*out)
    return [M.decode(x) for x in ids[:,pre:].tolist()]

def collect_native(ids,base,copy):
    # Raw probabilities before the unknown mask. One first-hit record plus first-page
    # aggregates for all rows, including the rows that never hit their opener.
    assert base.shape[1]==127
    p=base.exp(); p[:,:,1]=-1
    no=p.clone(); no.scatter_add_(2,ids[:,None,1,None].expand(-1,127,1),-copy[:,1:,1,None])
    runner=no.argmax(2); flip=runner.ne(ids[:,2:]); assert not (flip & ids[:,2:].ne(ids[:,1,None])).any()
    masses=copy[:,2:,:3].sum(1).tolist()
    for b,a in enumerate(ids.tolist()):
        c,x=V[a[0]],V[a[1]]; after=M.decode(a[2:]); i=after.find(x); d=i+1
        hit=dict(first_draw=d or None, cue_first_draw=after.find(c)+1 or None, first_pivot=0,
                 intact_sum0=masses[b][0], intact_sum1=masses[b][1], intact_sum2=masses[b][2],
                 pivots=int(flip[b].sum()), orig_key_flips_t=[k+1 for k in flip[b].nonzero().flatten().tolist()])
        if d:
            row=copy[b,d]; m=float(row[1]); tot=float(row.sum()); other=float(row[:d+1][ids[b,:d+1]==a[1]].sum())-m
            px=float(p[b,i,a[1]])
            hit.update(predecessor=V[a[d]],prior_cue=c in after[:i],mass=m,copy_share=m/tot,
                       pointer_top=int(row.argmax())==1, pX=px,vocab=px-m-other,othercopy=other,
                       first_pivot=int(flip[b,i]),winner_without=V[int(runner[b,i])])
        TRACE[(c,x)]=hit

def expand(starts,rule):
    graph=EDGES.setdefault(rule,{})
    f=set(starts); done=set()
    for _ in range(CAP):
        if not f: break
        todo=sorted(f-graph.keys())
        for ss in batches(todo):
            assert all(len(s)==65 for s in ss)
            ys=block(ss,rule)
            for s,y in zip(ss,ys):
                assert len(y)==64 and (rule!='ban' or '~' not in y)
                graph[s]=y
        done.update(f); f={s[-1]+graph[s] for s in f}-done
    return graph

def run(name,prompts,arm='stock',trace=False):
    assert name not in RESULTS and len(prompts)==N
    rule='ban' if arm=='ban' else 'stock'
    pages=[]
    for ss in batches(prompts):
        pages.extend(s+y for s,y in zip(ss,block(ss,arm,trace=trace)))
    starts=[a[-65:] for a in pages]
    graph=expand(starts,rule)
    rows=[]
    for i,(x,prompt,page,st) in enumerate(zip(V,prompts,pages,starts)):
        assert len(page)==129 and (rule!='ban' or '~' not in page[len(prompt):])
        before,cycle=path_of(st,graph)
        for s,nxt in zip(before+cycle,(before+cycle)[1:]+cycle[:1]):
            assert (s+graph[s])[-65:]==nxt
        motif=None; ever=None
        if cycle:
            motif=primitive(''.join(graph[s] for s in cycle))
            assert len(cycle)==len(motif)//math.gcd(len(motif),64)
            ever=set(page[len(prompt):]+''.join(graph[s] for s in before)+motif)
        y=None if motif is None else int(x in motif)
        row=dict(condition=name,intervention=arm,i=i,x=x,prompt=prompt,page=page,rule=rule,
                 skip=len(before),blocks=len(cycle),motif=motif,y=y)
        if trace:
            row.update(TRACE[prompt[0],x]); row['ever_cue']=None if ever is None else prompt[0] in ever
        rows.append(row); print(js(row),file=pathsfile)
    pathsfile.flush(); RESULTS[name]=rows
    tally(name,rows)
    progress(name,'closed',sum(r['y'] is not None for r in rows),'total verified draws',TALLY['verified_generated'])
    return rows

def survivors(rows): return [r for r in rows if r['y']==1]
def ordinary(rows): return [r for r in rows if r['x'] not in SPECIAL]
def clean(rows): return [r for r in rows if r['x'] not in SPECIAL+CUES+''.join(BRIDGES)]
def sy(rows): return len(survivors(rows))
def tally(name,rows):
    closed=[r for r in rows if r['y'] is not None]
    y=sy(rows); cens=len(rows)-len(closed)
    msg('CENSUS',name,'Y',frac(y,len(rows)),'bounds',f'{y}..{y+cens}',
        'ordinary',frac(sy(ordinary(rows)),len(ordinary(rows))),'motifs',len(set(r['motif'] for r in closed)),
        'relabel_expected_count',fmt(sum(len(set(r['motif'])) for r in closed)/len(rows)),
        'max_proof_total',max((129+64*(r['skip']+r['blocks']) for r in closed),default=None))
    if cens: msg('CENSORED',name,js([r['i'] for r in rows if r['y'] is None]))

def contrast(base,other,label):
    assert [r['i'] for r in base]==[r['i'] for r in other]
    pairs=list(zip(base,other))
    lost=sum(a['y']==1 and b['y']==0 for a,b in pairs); got=sum(a['y']==0 and b['y']==1 for a,b in pairs)
    kept=sum(a['y']==b['y']==1 for a,b in pairs)
    msg('PAIR',label,'base',sy(base),'other',sy(other),'kept',kept,'lost',lost,'gained',got,'net_cost',lost-got,
        'page_suffix_after_AX_diff',sum(a['page'][2:]!=b['page'][2:] for a,b in pairs),
        'motif_diff',sum(a['motif']!=b['motif'] for a,b in pairs),'ordinary_cost',sy(ordinary(base))-sy(ordinary(other)))
    return lost-got

def native_report(c,rows):
    y=survivors(rows); cleanx=[r for r in y if r['x'] not in SPECIAL and r['x']!=c]
    for label,group in [('all',rows),('Y',y),('Y_ordinary_unequal',cleanx)]:
        hits=[r for r in group if r['first_draw']]
        by=Counter(show(r['predecessor']) for r in hits)
        msg('TRACE',NAME[c],label,'n',len(group),'firstX',len(hits),'predecessors',js(by),
            'any_A_before_firstX',sum(r['prior_cue'] for r in hits),'firstX_after_generated_A',sum(r['first_draw']>1 and r['predecessor']==c for r in hits),
            'never_A_before_slide',sum(not r['cue_first_draw'] for r in group),'never_A_entire_output',sum(r['ever_cue']==False for r in group),
            'A_in_cycle',sum(c in (r['motif'] or '') for r in group),'first_draw_le3',sum(r['first_draw']<=3 for r in hits))
        if hits:
            msg('FIRST',NAME[c],label,'pivots',frac(sum(r['first_pivot'] for r in hits),len(hits)),
                'pivots_no_prior_A',sum(r['first_pivot'] and not r['prior_cue'] for r in hits),
                'pivots_by_predecessor',js(Counter(show(r['predecessor']) for r in hits if r['first_pivot'])),
                'pointer_top',sum(r['pointer_top'] for r in hits),*(k+'='+fmt(mean(r[k] for r in hits)) for k in ['mass','copy_share','pX','vocab','othercopy']))
        if c=='~' and label=='Y':
            for k in sorted(by):
                z=[r for r in hits if show(r['predecessor'])==k]
                msg('TILDE_Y BY_FIRST_PREDECESSOR',k,'n',len(z),'pivots',sum(r['first_pivot'] for r in z),'no_prior_tilde',sum(not r['prior_cue'] for r in z),
                    *(u+'='+fmt(mean(r[u] for r in z)) for u in ['mass','copy_share','pX','vocab','othercopy']))
            msg('TILDE_Y first return draw histogram',js(Counter(r['first_draw'] for r in hits)))
    msg('CONTROL',NAME[c],'mean summed raw positional mass, intact draws 2..127, slots 0 1 2',
        *(fmt(mean(r['intact_sum'+str(j)] for r in rows)) for j in range(3)))

def compare_d88():
    # Prior TSVs are only an external reference after the two independent runs.
    old=HERE.parent/'20261225-burn-D88'
    with open(old/'basins.tsv',encoding='utf8') as f:
        ids={r['motif']:r['canonical'] for r in csv.DictReader(f,delimiter='\t')}
    with open(old/'openings.tsv',encoding='utf8') as f:
        check=list(csv.DictReader(f,delimiter='\t'))
    assert len(check)==2*N
    for r in check:
        new=RESULTS['tilde' if r['form']=='marked' else 'bare'][int(r['id'])]
        assert show(new['motif'])==ids[r['motif']] and show(new['page'])==r['first_257_incl_prompt'][:129]
    msg('CHECK D88 first 129 characters and canonical motifs agree',f'{len(check)}/{len(check)}')

def direct(row):
    s=row['page']; graph=EDGES[row['rule']]; prompt=row['prompt']
    for _ in range(2): s+=graph[s[-65:]]
    w=[]
    for k,c in enumerate(s[:-1]):
        w=M._push(w,M.id[c]); t=len(w)
        if k+1<len(prompt): continue
        lp=M.forward(torch.tensor([w]))[0,-1]; lp[1]=-torch.inf
        if row['rule']=='ban': lp[0]=-torch.inf
        assert int(lp.argmax())==M.id[s[k+1]]
        if k+1 in (129,193): assert t==65
    msg('CHECK direct stock _push',row['condition'],show(prompt),'through length',len(s),'PASS')

def probes():
    # Full factorial of initial token vs later query: no assumptions about natural paths.
    panel=[]; ok=[]
    for bridge in BRIDGES:
        by={}
        for a in CUES:
            for c in CUES:
                rows=[]
                for xs in batches(V,96):
                    prompt=[a+x+bridge+c for x in xs]
                    ids=torch.tensor([M.encode(s) for s in prompt]); cache={}
                    raw=M.forward(ids,cache)[:,-1].exp(); cp=cache['copy'][:,-1]
                    mass=cp[:,1]; xids=ids[:,1]; raw_x=raw.gather(1,xids[:,None]).flatten(); share=mass/cp.sum(1)
                    raw[:,1]=-1; pred=raw.argmax(1)
                    raw.scatter_add_(1,xids[:,None],-mass[:,None]); no=raw.argmax(1)
                    for x,m,h,p,win,change in zip(xs,mass.tolist(),share.tolist(),raw_x.tolist(),pred.eq(xids).tolist(),pred.ne(no).tolist()):
                        assert not change or win
                        rows.append(dict(x=x,mass=m,share=h,pX=p,win=int(win),piv=int(change)))
                for sample,group in [('all',rows),('balanced',clean(rows))]:
                    r=dict(bridge=bridge,A=show(a),C=show(c),sample=sample,n=len(group),
                           **{k:mean(z[k] for z in group) for k in ['mass','share','pX']},
                           wins=sum(z['win'] for z in group),pivots=sum(z['piv'] for z in group))
                    panel.append(r)
                    if sample=='balanced':
                        by[a,c]=r
                        msg('PROBE',bridge,'A',show(a),'C',show(c),'balanced n',r['n'],
                            *(k+'='+fmt(r[k]) for k in ('mass','share','pX')),'wins',r['wins'],'pivotal',r['pivots'])
        for way in ['column','row']:
            diffs=[]
            for c in CUES:
                same=by[c,c]['mass']
                off=mean((by[a,c] if way=='column' else by[c,a])['mass'] for a in CUES if a!=c)
                diffs.append(same-off)
                msg('MATCH',bridge,way,show(c),'same',fmt(same),'other',fmt(off),'delta',fmt(same-off))
            if way=='column':
                npos=sum(v>0 for v in diffs); d=mean(diffs); ok.append(npos>=4 and d>=.05)
                msg('TEST D',bridge,'balanced_n',by['~','~']['n'],'diagonal',fmt(mean(by[c,c]['mass'] for c in CUES)),
                    'off_diagonal',fmt(mean(by[a,c]['mass'] for a in CUES for c in CUES if a!=c)),
                    'difference',fmt(d),'positive_columns',f'{npos}/6','bar 0.05 and 4/6','pass',ok[-1])
    tab('probes.tsv',panel)
    return all(ok)

def native():
    run('bare',V)
    for c in CUES:
        rows=run(NAME[c],[c+x for x in V],trace=True)
        native_report(c,rows)
        if c=='~':
            assert sy(rows)==107 and len({r['motif'] for r in rows})==127
            assert sy(RESULTS['bare'])==7 and len({r['motif'] for r in RESULTS['bare']})==25
            compare_d88()
            direct(rows[M.id['春']])
    tilde=RESULTS['tilde']; base=sy(tilde)
    for c in CUES[1:]: contrast(tilde,RESULTS[NAME[c]],'tilde vs '+NAME[c])
    gap=100*(base-mean(sy(RESULTS[NAME[c]]) for c in '風酒'))/N
    msg('TEST A Y vs mean lexical controls gap_pp',f'{gap:.2f}','bar 10 pp pass',gap>=10)
    return gap>=10

def lesions():
    z=RESULTS['tilde']; prompts=[r['prompt'] for r in z]
    for c in CUES:
        ref=RESULTS[NAME[c]]
        other=run(NAME[c]+'_all',[r['prompt'] for r in ref],'all')
        contrast(ref,other,NAME[c]+' vs remove slot 1 through eviction')
        # Before the first divergence the two histories coincide. Removing a single
        # positive path can change a greedy winner only when that winner was X.
        for a,b in zip(ref,other):
            j=next((k for k in range(1,128) if a['page'][k+1]!=b['page'][k+1]),None)
            assert j==next(iter(a['orig_key_flips_t']),None)
    msg('CHECK full slot 1 cuts first divergences match intact teacher-forced pivot times',6*N,'PASS')
    costs={}
    for arm in ['left','target','right','on_tilde','off_tilde','on_stop','late','keywind','ban']:
        twin=run('tilde_'+arm,prompts,arm)
        costs[arm]=contrast(z,twin,'tilde vs '+arm)
        if arm in CUTS:
            j,st,cond=CUTS[arm]
            for r,s in zip(z,twin):
                assert r['page'][:st+1]==s['page'][:st+1]
                if j==1:
                    expected=next((t for t in r['orig_key_flips_t'] if t>=st and
                                (cond=='*' or (cond=='!' and r['page'][t]!='~') or r['page'][t]==cond)),None)
                    diff=next((t for t in range(1,128) if r['page'][t+1]!=s['page'][t+1]),None)
                    assert expected==diff
        if arm=='ban': direct(twin[M.id['春']])
    diff=costs['target']-max(costs['left'],costs['right'])
    b=costs['target']>=60 and diff>=30
    msg('TEST B draw 2 onward target net cost',costs['target'],'excess over worse control',diff,'bars 60 and 30 pass',b)
    y=survivors(z)
    never=[r for r in ordinary(y) if r['ever_cue']==False]
    bypass=[r for r in y if r['first_pivot'] and not r['prior_cue']]
    c=bool(never) and len(bypass)*3>=len(y) and costs['off_tilde']>=30
    msg('TEST C ordinary never regenerated ~',frac(len(never),len(ordinary(y))),
        'first X pivotal without earlier generated ~',frac(len(bypass),len(y)),
        'non-~ cut net cost',costs['off_tilde'],'bars 1 case, 1/3 and 30 pass',c)
    msg('BYPASS ordinary never ~ list',show(''.join(r['x'] for r in never)))
    for label,sub in [('never',never),('ever',[r for r in ordinary(y) if r['ever_cue']]),
                      ('no_prior_piv',bypass),('all_Y',y),('early_X',[r for r in y if r['first_draw'] and r['first_draw']<=3]),
                      ('no_early_X',[r for r in y if not r['first_draw'] or r['first_draw']>3])]:
        msg('SURVIVORS',label,len(sub),'still Y after',*(name+'='+str(sum(RESULTS['tilde_'+name][r['i']]['y']==1 for r in sub)) for name in ['all',*costs]))
    examples=[r for r in never if r['first_pivot'] and r['predecessor']=='。' and not RESULTS['tilde_all'][r['i']]['y']]
    for r in [z[M.id['春']]]+examples[:3]+[r for r in y if r['first_pivot'] and r['predecessor']=='~'][:2]:
        msg('CASE',show(r['prompt']),'beginning',show(r['page'][:18]),'motif',show(r['motif']),'ever_generated_tilde',r['ever_cue'],
            'after_slot1_cut',show(RESULTS['tilde_all'][r['i']]['motif'] or '?'),
            'after_ban',show(RESULTS['tilde_ban'][r['i']]['motif'] or '?'),
            *(k+'='+str(r.get(k)) for k in ['first_draw','first_pivot','winner_without']),
            *(k+'='+fmt(r[k]) for k in ['mass','copy_share','pX','vocab','othercopy'] if k in r))
    return b,c

def transplant():
    for src,dest in [('tilde','wind'),('wind','tilde')]:
        a=RESULTS[src]; b=RESULTS[dest]
        tag=dest+'_first3_'+src
        twin=run(tag,[s['prompt']+r['page'][2:5] for r,s in zip(a,b)])
        contrast(a,twin,src+' vs '+tag); contrast(b,twin,dest+' vs '+tag)
        early=[r for r in a if r['first_draw'] and r['first_draw']<=3]
        msg('TIME',tag,'first 3 chars contain X',frac(len(early),N),'of which Y after swap',sum(twin[r['i']]['y']==1 for r in early),
            'prefix first3 agree',sum(r['page'][2:5]==s['page'][2:5] for r,s in zip(a,b)))

def forced_loops():
    for a in CUES:
        for c in CUES:
            if a!=c and '~' not in (a,c): continue
            rows=run('forced_'+NAME[a]+'_'+NAME[c],[a+x+BRIDGES[0]+c for x in V]); z=clean(rows)
            nextx=[r for r in z if r['page'][len(r['prompt'])]==r['x']]
            msg('FORCED',BRIDGES[0],'A',show(a),'C',show(c),'Y',frac(sy(rows),len(rows)),
                'balanced_Y',frac(sy(z),len(z)),'balanced_nextX',len(nextx),'of_these_Y',sy(nextx))

def finish(ok):
    pathsfile.close()
    with open('edges.jsonl','w',encoding='utf8') as f:
        for rule,g in EDGES.items():
            for s,y in sorted(g.items()): print(js(dict(rule=rule,state=s,out=y)),file=f)
    for name in ['paths.jsonl','edges.jsonl']: msg('ARTIFACT',name,sha(name))
    cens=sum(r['y'] is None for z in RESULTS.values() for r in z)
    msg('CHECK',len(RESULTS),'arms',sum(map(len,RESULTS.values())),'paths','censored',cens,'cap',CAP,
        'distinct slide edges',js({k:len(v) for k,v in EDGES.items()}))
    msg('CHECK',js(TALLY),'max_abs_unedited_logp_error',f'{MAXERR:.6g}','min_replay_argmax_margin',f'{MINMARGIN:.6g}')
    if cens: msg('INCONCLUSIVE pending audit of censoring bounds; no point verdict.')
    else:
        n=sum(ok); verdict='SUPPORTED' if n==4 else ('REFUTED' if n==0 else 'PARTIALLY SUPPORTED')
        msg('D137 registered verdict',verdict,f'{n}/4',*(k+'='+str(v) for k,v in zip('ABCD',ok)))
    ritual=poem(M,seed=20261227); Path('poem.txt').write_text(ritual+'\n',encoding='utf8')
    msg('Ritual only, stock ~ temperature 0.85 seed 20261227 n=80',js(ritual))

@torch.inference_mode()
def main():
    global M,V,WIND,TILDE,logfile,pathsfile
    logfile=open('output.txt','w',encoding='utf8')
    msg('D137 | Daughter EIM-1 | greedy T=0 | 2026-12-27 | D88 extension')
    msg('PREREG.md sha256',sha('PREREG.md'),'analyze.py sha256',sha('analyze.py'))
    msg('weights sha256 before',sha(WEIGHT)); assert sha(WEIGHT)==EXPECTED
    try:
        try: M=load(threads=1)
        except Exception as e: msg('blocked:',repr(e)); raise
        V=list(M.vocab); assert len(V)==N and M.embed.device.type=='cpu' and M.embed.dtype==torch.float64 and torch.get_num_threads()==1
        msg('torch',torch.__version__,'cpu threads',torch.get_num_threads(),'dtype',M.embed.dtype)
        tests(); WIND=single_key('風'); TILDE=single_key('~')
        msg('AX: slot 0 = A, slot 1 = X, slot 2 = first draw. Native through eviction = 127 draws. Late cut from draw 4. ⏎=LF ␠=space.')
        msg('ordinary excludes',show(SPECIAL),'balanced also excludes',show(CUES+''.join(BRIDGES)))
        random=torch.randint(0,N,(4,129),generator=torch.Generator().manual_seed(137))
        for pre in [1,2,65]: block([M.decode(x) for x in random[:,:pre].tolist()],arbitrary=random[:,pre:])
        msg('CHECK random-page teacher forcing PASS max_abs_unedited_logp_error',MAXERR)
        pathsfile=open('paths.jsonl','w',encoding='utf8')
        a=native(); b,c=lesions(); d=probes(); transplant(); forced_loops(); finish([a,b,c,d])
    finally:
        msg('weights sha256 after',sha(WEIGHT)); assert sha(WEIGHT)==EXPECTED
    msg('COMPUTE PASS'); progress('done')

if __name__=='__main__': main()
