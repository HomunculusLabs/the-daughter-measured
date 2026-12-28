"""D137 post hoc only. Invoke via dpy after analyze.py. See EXPLORATORY.md."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import math,json,io
from statistics import mean
from collections import defaultdict,Counter
from types import MethodType
import analyze as a
from analyze import sha,show,js,load,WEIGHT,EXPECTED,CUES,SPECIAL,frac,fmt,torch,Daughter

BUF=io.StringIO()
SEP='--- D137 EXPLORATORY (not a vote) ---'
def tell(*args): print(*args,file=BUF)

def read():
    data=defaultdict(dict)
    with open('paths.jsonl',encoding='utf8') as f:
        for line in f:
            r=json.loads(line); g=data[r['condition']]
            assert r['i'] not in g and r['y'] in (0,1); g[r['i']]=r
    assert all(len(g)==384 for g in data.values())
    return data

def route_counts(d):
    T=d['tilde']; ys=[i for i,r in T.items() if r['y']]
    def y(arm,i): return d['tilde_'+arm][i]['y']
    def p(arm,i): return d['tilde_'+arm][i]['page']
    def matrix(group): return Counter(str(y('on_tilde',i))+str(y('off_tilde',i))+str(y('target',i)) for i in group)
    tell('joint code = Y after on_tilde / off_tilde / target (all draw 2+). 1 means survived.')
    tell('JOINT all 107',js(matrix(ys)))
    for b in [True,False]:
        g=[i for i in ys if (T[i]['first_draw']<=3)==b]
        tell('LATE X already in first 3',b,'Y count',len(g),'lost with late cut',sum(1-y('late',i) for i in g),'of',len(g))
    for c in '。~':
        group=[i for i in ys if T[i]['x'] not in SPECIAL and T[i]['first_pivot'] and T[i]['first_draw']>1 and T[i]['predecessor']==c and (c=='~' or not T[i]['prior_cue'])]
        tell('GROUP ordinary Y pivotal first X right after generated',c,'n',len(group),'joint',js(matrix(group)))
        arms=['off_tilde','on_stop'] if c=='。' else ['on_tilde']
        for arm in arms:
            after=Counter(); via=[]; immediate=[]; forced=[]; retained=[]; rows=[]
            for i in group:
                r=T[i]; x=r['x']; j=r['first_draw']+1
                s=p(arm,i); both=p('target',i); native=r['page']
                assert s[:j]==both[:j]==native[:j] and s[j]==both[j]==r['winner_without']!=x
                after[show(s[j])]+=1
                opp=(s[j]=='~') if c=='。' else (s[j]!='~')
                if opp:
                    via.append(i)
                    if s[j+1]==x:
                        immediate.append(i)
                        if both[j+1]!=x:
                            forced.append(i)
                            if y(arm,i) and not y('target',i): retained.append(i)
                rows.append(dict(x=x,prefix=native[:j],intact=native[j:j+4],cut=s[j:j+4],union=both[j:j+4],Y=y(arm,i),union_Y=y('target',i)))
            tell('FALLBACK',c,arm,'n',len(group),'first_alternatives',js(after),'opposite_route',len(via),'then_X',len(immediate),
                 'then_X_union_flips',len(forced),'then_X_kept_in_loop_but_not_union',len(retained),'total_survivors',sum(y(arm,i) for i in group))
            if arm=='off_tilde':
                tell('RELAY openers',show(''.join(T[i]['x'] for i in retained)))
                tell('ROUTE RECORDS',js(rows))
    i=a.M.id['春']
    for g in ['tilde','tilde_on_tilde','tilde_off_tilde','tilde_on_stop','tilde_target','tilde_ban','tilde_keywind']:
        r=d[g][i]; tell('SPRING',g,'initial',show(r['page'][:16]),'primitive',show(r['motif']),'Y',r['y'])
    for g in ['tilde','wind','wind_first3_tilde','tilde_first3_wind']:
        group=list(d[g].values()); s=[r for r in group if r['x'] not in r['page'][2:5]]
        tell('FIRST3',g,'Y',frac(a.sy(group),len(group)),'Y in no early X',frac(a.sy(s),len(s)))

def query_probe(d):
    m=a.M; keys={c:a.single_key(c) for c in CUES}; keys['zero']=torch.zeros_like(keys['~']); a.WIND=keys['風']
    events=[]; check=0.
    # Call stock forward on complete pages. A hook captures the final state only;
    # all decisions are at causal cells, and no swapped query is carried forward.
    capture=[]
    def hook(self,x,name,index):
        if name=='pointer': capture.append(x)
        return Daughter._scores(self,x,name,index)
    for batch in a.batches(a.ordinary(list(d['tilde'].values()))):
        ids=torch.tensor([m.encode(r['page'][:128]) for r in batch]); cache={}
        capture.clear(); m._scores=MethodType(hook,m)
        try: baseline=m.forward(ids,cache).exp()
        finally: del m._scores
        alt_cache={}; m._scores=MethodType(a.repl,m)
        try: alt=m.forward(ids,alt_cache).exp()
        finally: del m._scores
        assert len(capture)==1
        for b,r in enumerate(batch):
            text=r['page']; x=r['x']; i=r['i']
            for c in '。~':
                t=text.find(c,2,128)
                if t<0 or x in text[2:t+1]: continue
                p=baseline[b,t]; mass=cache['copy'][b,t,1].item()
                q=(capture[0][b,t]@m.W['pointer.q'].T)[:64]
                event=dict(i=i,c=c,hit=text[t+1]==x,surv=r['y'],first=r['first_draw']==t)
                assert (p.index_fill(0,torch.tensor([1]),-1).argmax().item()==i)==event['hit']==event['first']
                other=p.clone(); other[i]-=mass; other[1]=-1
                event['pivot']=event['hit'] and other.argmax().item()!=i
                for label,k in keys.items():
                    factor=math.exp(float(q@(k-keys['~']))/math.sqrt(128))
                    denom=1+mass*(factor-1)
                    shifted=mass*factor/denom
                    full=p.clone(); full[i]+=mass*(factor-1); full/=denom
                    if label in ['~','風']:
                        ref=alt[b,t] if label=='風' else p
                        refcp=float(alt_cache['copy'][b,t,1]) if label=='風' else mass
                        check=max(check,float((full-ref).abs().max()),abs(refcp-shifted))
                    full[1]=-1
                    event[label]=(shifted,int(full.argmax())==i)
                events.append(event)
    assert check<1e-9
    tell('FIXED one first generated cue of each kind per ordinary opener, before first X, through eviction; direct ~ and 風 score checks max_abs',f'{check:.6g}','PASS')
    for c in '。~':
        group=[e for e in events if e['c']==c]; hits=[e for e in group if e['hit']]; yes=[e for e in hits if e['surv']]
        for label,subset in [('opportunity',group),('first_X',hits),('Y_first_X',yes)]:
            tell('FIXED',c,label,'n',len(subset),'pivots',sum(e['pivot'] for e in subset),
                 'delayed_key:mean_raw_slot1_mass:X_wins',*(f'{show(k)}:{fmt(mean(e[k][0] for e in subset))}:{sum(e[k][1] for e in subset)}' for k in keys))
    for label,rows in [('all',a.survivors(d['tilde_ban'].values())),('ordinary',a.ordinary(a.survivors(d['tilde_ban'].values())))]:
        counts=Counter(); flips=Counter(); paths=0
        for batch in a.batches(rows):
            ids=torch.tensor([m.encode(r['page'][:128]) for r in batch]); cache={}
            raw=m.forward(ids,cache).exp(); raw[:,:,:2]=-1
            for b,r in enumerate(batch):
                j=r['page'].find(r['x'],2)
                if j==-1: continue
                t=j-1; paths+=1; c=show(r['page'][t]); counts[c]+=1
                pred=raw[b,t].clone(); assert int(pred.argmax())==r['i']
                pred[r['i']]-=cache['copy'][b,t,1]
                if int(pred.argmax())!=r['i']: flips[c]+=1
        tell('BAN FIRST X',label,'survivors',len(rows),'first_X_on_page',paths,'first_pivotal',sum(flips.values()),'after',js(counts),'pivotal_after',js(flips))

@torch.inference_mode()
def main():
    p=Path('output.txt'); prior=p.read_text(encoding='utf8').split(SEP)[0]
    assert prior.rstrip().endswith('COMPUTE PASS') and sha('paths.jsonl') in prior and sha('analyze.py') in prior
    tell(SEP); tell('routes.py sha256',sha('routes.py'),'EXPLORATORY.md sha256',sha('EXPLORATORY.md'))
    assert sha(WEIGHT)==EXPECTED; tell('weights before',sha(WEIGHT))
    a.M=load(threads=1); assert torch.get_num_threads()==1
    d=read(); route_counts(d); query_probe(d)
    assert sha(WEIGHT)==EXPECTED; tell('weights after',sha(WEIGHT)); tell('EXPLORATORY COMPUTE PASS')
    p.write_text(prior+BUF.getvalue(),encoding='utf8'); print(BUF.getvalue(),end='')

if __name__=='__main__': main()
