"""Independent D125-v, pass one. Batch-teacher-force each complete trajectory, verify
all 80 sequential multinomial draws, and recover summaries without D125 imports.
Execute from here via the burn dpy wrapper. No model parameters written."""
import sys, os
sys.dont_write_bytecode=True
from pathlib import Path
here=Path.cwd()
os.environ['TMPDIR']=str(here)
import gzip, json, csv, hashlib, contextlib, time, copy
from collections import Counter,defaultdict
sys.path.insert(0,str(here.parents[1]))
from tools.common import load,WDIR,torch as t
from daughter import Daughter
W=Path(WDIR)/'model.safetensors'
WT='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
P=here.parent/'20261227-burn-D125'
N,F,T=1024,271250000,80
AB=('keep','L0','L1','both')
ARMS=[f'{h}_{s}' for s in ('on','off') for h in AB]
corner=[a for a in ARMS if a.split('_')[0] in ('keep','both')]
widths=range(2,7); B=24
D=t.float64

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def model_with(m,h,off=False,shift=False):
    # Use the official method for every head; redirect specific score lookups
    # to a new zero bias table. Never subtract scores or modify a shared weight.
    z=copy.copy(m);z.W=m.W.copy()
    selected={'keep':[],'both':[0,1],'L0':[0],'L1':[1]}[h]
    chosen={f'layers.{i}.heads.0' for i in selected}
    z.W['position.3']=t.zeros_like(m.W['position.0'])
    if shift:
        const=t.arange(128,dtype=D).view(-1,1)/8
        for i in [0,3]:z.W[f'position.{i}']=z.W[f'position.{i}']+const
    if off: z.W['position.2']=t.full_like(m.W['position.2'],-t.inf)
    def scores(x,name,index):
        return Daughter._scores(z,x,name,3 if name in chosen else index)
    z._scores=scores
    return z

def draw(lp):
    q=lp/.85;q[:,:,1]=-t.inf
    return q.softmax(2)

def forward(z,inp,start=0,check_heads=True):
    # Recover each joint vocabulary mass by subtracting the sum of copy bids from
    # the final probability. Compare to the separate -inf variant on controls.
    cache={}; lp=z.forward(inp,cache)[:,start:]; slots=cache['copy'][:,start:];p=lp.exp()
    if check_heads:
        for key,a in cache.items():
            if '.heads.' in key:
                assert not a.triu(1).any() and (a.tril().tril().sum(-1)-1).abs().max()<1e-12
                assert (a.diagonal(0,1,2)>0).all()
        assert not slots.triu(1).any()
    vocab=p.scatter_add(2,inp[:,None,:].expand_as(slots),-slots)
    assert vocab.min()>-1e-13 and (p.sum(-1)-1).abs().max()<1e-12
    vocab.clamp_min_(0)
    floor=vocab/vocab.sum(-1,keepdim=True)
    return p,slots,vocab,floor,draw(lp),draw(floor.log())

def pages(m):
    rows={c:[] for c in ARMS}
    with gzip.open(P/'pages.jsonl.gz','rt') as fp:
        for line in fp:
            seed,c,y=json.loads(line);assert seed==F+len(rows[c]) and len(y)==T+1 and y[0]=='~' and '＊' not in y
            assert m.decode(m.encode(y))==y
            rows[c].append(y)
    assert all(len(y)==N for y in rows.values());return rows

def anchors(m,models,ids):
    poem=m.generate(seed=20261227)
    assert poem+'\n'==(P/'poem.txt').read_text() and json.dumps(poem,ensure_ascii=False) in (P/'output.txt').read_text()
    print('Ritual matches stock seed=20261227',json.dumps(poem,ensure_ascii=False))
    x=t.tensor([m.encode(m.generate(seed=i))[:-1] for i in range(1,25)])
    c={};m.forward(x,c);best=c['copy'].argmax(-1).tolist();num=den=0
    for row,index in zip(x.tolist(),best):
        for i in range(20,T):
            hits=[j+1 for j in range(i) if row[j]==row[i]]
            den+=bool(hits);num+=index[i] in hits
    gate=float(c['copy'].sum(-1).mean());print(f'D09 anchor seeds=1..24 gate={gate:.3f} induction t=20..79 {num}/{den}={num/den:.3f}')
    assert (num,den)==(834,1032) and round(gate,3)==.261
    for h,z in models.items():
        inp=ids[h+'_on'][:6,:-1]
        p,slots,v,f,a,b=forward(z,inp)
        ctl=model_with(m,h,off=True);shift=model_with(m,h,shift=True)
        l=ctl.forward(inp); d0=(f-l.exp()).abs().max().item();d1=(b-draw(l)).abs().max().item();d2=(p-shift.forward(inp).exp()).abs().max().item()
        stock=m.forward(inp).exp();tv=(p-stock).abs().sum(-1).mean().item()/2
        print(f'{h} masked slots vs subtraction max raw={d0:.3g} draw={d1:.3g} H0 row constants={d2:.3g} mean TV vs unedited={tv:.8f}')
        assert max(d0,d1,d2)<1e-9 and ((tv==0)==(h=='keep'))
        for s,arm in [('on',z),('off',ctl)]:
            a=h+'_'+s
            for i in [0,N-1]:assert arm.generate(seed=F+i)==m.decode(ids[a][i].tolist())
            print(a,'original generate() exact 2/2')

# D77 literal suffix test. Compute candidates by completing the putative
# second copy with the character w positions back. Separately detect all
# actual matches with regex lookahead (no subsampling, no tokenizer effects).
import re
patterns={w:re.compile(r'(?=(.{'+str(w)+r'})\1)',re.S) for w in widths}

def enumerate_page(y,i,arm,stats,mc,byphase):
    cnt=Counter();op=[];old=set();first=False
    expected=defaultdict(set)
    for w,pat in patterns.items():
        for j in pat.finditer(y):expected[j.start()+2*w-1].add(w)
    for j,ch in enumerate(y):
        tryable=defaultdict(list)
        for w in widths:
            src=j-w
            if src>=w-1:
                word=y[src-w+1:src+1]
                if y[src+1:j]+y[src]==word:tryable[y[src]].append(w)
        now=set(tryable.get(ch,()));assert now==expected.get(j,set())
        S={};E={}
        for symbol,ws in tryable.items():
            if old.intersection(ws):E[symbol]=sorted(old.intersection(ws))
            else:S[symbol]=ws
        assert bool(E)==bool(old)
        cnt['So']+=bool(S);cnt['Eo']+=bool(E);cnt['multiS']+=len(S)>1;cnt['bothSE']+=bool(S and E)
        cnt['S']+=ch in S;cnt['E']+=ch in E
        if arm in corner:
            for k,bids in [('S',S),('E',E)]:
                if bids:
                    slots=[1+j-w for ws in bids.values() for w in ws]
                    op.append((k,i,j,list(bids),slots))
                    if k=='E' and len(bids)==1 and arm.endswith('_on'):
                        byphase[arm][(i,j)]=(first,y[j-min(old):j])
        if now:
            cnt['total']+=1;cnt['any']=1;cnt['end80']+=j==T-1;cnt['adj']+=bool(old)
            b=y[j+1-min(now):j+1]
            cnt['triple']+=any(y[:j+1].endswith(y[j+1-w:j+1]*3) for w in now)
            han=lambda c:'\u4e00'<=c<='\u9fff'
            cnt['han']+=any(all(map(han,y[j+1-w:j+1])) and len(set(y[j+1-w:j+1]))>1 for w in now)
            n=sum(map(han,b));cat='signs' if not n else 'mixed' if n<len(b) else 'flatHan' if len(set(b))==1 else 'variedHan'
            mc[arm][cat]+=1;mc[arm][len(b)]+=1;mc[arm][min(b[k:]+b[:k] for k in range(len(b)))]+=1
            cnt['year']+=y[j-3:j+1]=='年年年年';cnt['flat']+=len(set(y[j-3:j+1]))==1
            cnt['period_change']+=bool(old & now and min(old)!=min(now))
        old=now;first=ch in S
    assert cnt['S']+cnt['E']==len(expected)==cnt['total'] and cnt['Eo']==len(expected)-cnt['end80']
    for k in 'total S E any end80 adj triple han multiS bothSE So Eo year flat period_change'.split():stats[arm+'.'+k][i]=cnt[k]
    if arm in corner:
        for k in 'SE':stats[arm+'.'+k+'contrib'][i]=int(cnt[k+'o']>0)
    return op

def metrics(arm,op,models,rows,stats,m,byphase,match):
    own,s=arm.split('_'); hs=AB if arm=='keep_on' else ['keep','both'] if arm in corner else [own]
    checked=0
    for lo in range(0,N,B):
        seq=rows[arm][lo:lo+B];inp=seq[:,:-1];e=defaultdict(list);route={}
        for j in range(lo,lo+len(seq)):
            for k,i,col,targets,sources in op[j]:e[k].append((i-lo,col,m.encode(targets),sources))
        for h in hs:
            out=forward(models[h],inp)
            if h==own:
                # Same random generator and draw API as stock; prefix checking
                # simultaneously validates the whole autoregressive path by induction.
                for r,q in enumerate(out[4 if s=='on' else 5]):
                    rng=t.Generator().manual_seed(F+lo+r)
                    sampled=t.multinomial(q,1,generator=rng).flatten()
                    assert t.equal(sampled,seq[r,1:]),(arm,lo+r,(sampled!=seq[r,1:]).nonzero())
                    checked+=len(sampled)
            for k,events in e.items():
                ri=t.tensor([v[0] for v in events]); col=t.tensor([v[1] for v in events]); num=len(events)
                target=t.zeros((num,len(m.vocab)),dtype=t.bool); aligned=t.zeros((num,T),dtype=t.bool)
                for ix,(_,_,chars,src) in enumerate(events):target[ix,chars]=True;aligned[ix,src]=True
                # Directly sum slots where the original id is a member of the target set.
                elig=target.gather(1,inp[ri]);assert not (aligned&~elig).any()
                bids=out[1][ri,col];gate=bids.sum(1);cp=(elig*bids).sum(1);al=(aligned*bids).sum(1)
                sums={label:(target*out[idx][ri,col]).sum(1) for label,idx in [('raw',0),('V',2),('floor',3),('on',4),('off',5)]}
                assert (sums['raw']-sums['V']-cp).abs().max()<1e-12
                sums.update(C=cp,align=al,g=gate,r=cp/gate)
                if h=='keep':route[k]=(gate,cp/gate,sums['on'])
                if h=='both':
                    g0,r0,old=route[k];diff=sums['on']-old
                    delta=(gate-g0)*(r0+cp/gate)/2
                    for field,value in [('gate',delta),('route',cp-g0*r0-delta)]:
                        stats[f'f.{arm}.split.{k}.{field}'].index_add_(0,ri+lo,value)
                    if k=='E' and arm.endswith('_on'):
                        for (j,u,chars,_),gap in zip(events,diff.tolist()):
                            if len(chars)==1:match[arm][byphase[arm][lo+j,u]].append(gap)
                for key,values in sums.items():stats[f'f.{arm}.{h}.{k}.{key}'].index_add_(0,ri+lo,values)
            del out
    assert checked==N*T
    print('All seeded multinomial predictions match',arm,checked,'other readings checked',hs,flush=True)
    return checked

def force(models,lines,m,stats):
    # Compute all path probabilities with the log-chain rule after the original
    # suffix and after appending it. Each eligibility check is on raw characters.
    for w in widths:
        data=[]
        for i,line in enumerate(lines):
            stem=line[:41];b=stem[-w:]
            if b in (b+b)[1:-1] or stem[-w-1]==b[-1]:continue
            stats['blocks.count'][i]+=1;data.append((i,m.encode(stem+b+b)))
        print('forced full blocks w=',w,'eligible',len(data),flush=True)
        for lo in range(0,len(data),B):
            ix,pairs=zip(*data[lo:lo+B]);seq=t.tensor(pairs);ix=t.tensor(ix)
            for h,model in models.items():
                q=forward(model,seq[:,:-1],start=40,check_heads=False)
                for sw,dist in zip(['on','off'],q[4:]):
                    observed=t.gather(dist,2,seq[:,41:,None]).squeeze(-1)
                    for nr,piece in enumerate(observed.split(w,1),2):
                        stats[f'blocks.{h}_{sw}.begin{nr}'][ix]+=piece[:,0]
                        stats[f'blocks.{h}_{sw}.whole{nr}'][ix]+=piece.log().sum(1).exp()
                del q

def check_artifact(stats):
    with gzip.open(P/'by_seed.tsv.gz','rt') as src:
        tab=csv.reader(src,delimiter='\t');header=next(tab);rows=list(tab)
    assert len(rows)==N and header[0]=='seed' and len(set(header))==len(header)
    assert all(int(row[0])==F+i and len(row)==len(header) for i,row in enumerate(rows))
    assert set(header[1:])=={k for k in stats if k.split('.')[-1] not in ['year','flat','period_change']}
    errors={}
    for k,x in zip(header[1:],list(zip(*rows))[1:]):
        err=(t.tensor(list(map(float,x)),dtype=D)-stats[k]).abs().max().item()
        if k.split('.')[0] in ARMS:assert err==0
        errors[k]=err
    print('All by_seed.tsv.gz summaries checked, seeds',len(rows),'columns excl. seed',len(errors),'values',len(rows)*len(errors),'worst error',max(errors.values()),max(errors,key=errors.get))
    assert max(errors.values())<1e-9
    with gzip.open('rebuilt.tsv.gz','wt') as dest:
        dest.write('\t'.join(stats)+'\n')
        for row in t.stack(list(stats.values()),1).tolist():dest.write('\t'.join(map(str,row))+'\n')

@t.inference_mode()
def run():
    print('D125-v prereg SHA256',sha(here/'PREREG.md'),'start weights',sha(W));assert sha(W)==WT
    try:m=load(threads=1)
    except Exception as er:
        Path('blocked.txt').write_text('blocked: '+str(er));raise
    assert m.embed.dtype==D and m.embed.device.type=='cpu' and t.get_num_threads()==1
    print('Daughter official forward CPU',t.__version__,m.embed.dtype,'threads',t.get_num_threads())
    print('Design',len(ARMS),'cells',N,'seeds',F,'through',F+N-1,'width 2 through 6, bare ~, mask 1, T=0.85 draws',T)
    models={h:model_with(m,h) for h in AB};lines=pages(m);rows={k:t.tensor([m.encode(y) for y in lines[k]]) for k in ARMS}
    print('Validated pages.jsonl.gz, complete rows',sum(map(len,lines.values())))
    anchors(m,models,rows)
    stats=defaultdict(lambda:t.zeros(N,dtype=D));mc=defaultdict(Counter);byphase=defaultdict(dict);match=defaultdict(lambda:defaultdict(list)); checked=0
    for arm in ARMS:
        op=[enumerate_page(y[1:],i,arm,stats,mc,byphase) for i,y in enumerate(lines[arm])]
        print('D77 regex endpoint + prefix enumeration',arm,'total',int(stats[arm+'.total'].sum()),'period_change',int(stats[arm+'.period_change'].sum()))
        print('Shortest classification signs mixed flatHan variedHan w2..6',arm,*(mc[arm][key] for key in ['signs','mixed','flatHan','variedHan',*widths]))
        checked+=metrics(arm,op,models,rows,stats,m,byphase,match)
    print('all path predictions matched',checked,'of',N*T*len(ARMS))
    for sw in ['on','off']:
        extra=mc['both_'+sw]-mc['keep_'+sw]
        motifs=sorted(((val,k) for k,val in extra.items() if isinstance(k,str) and len(k)<=6 and k not in ('mixed','signs')),reverse=True)
        print(sw,'top extra shortest-period rotations',motifs[:10])
    for label,use in [('all',(False,True)),('first',(True,)),('later',(False,))]:
        a,b=match['keep_on'],match['both_on'];common={k:min(len(a[k]),len(b[k])) for k in set(a)&set(b) if k[0] in use};size=sum(common.values())
        means=[sum(sum(hist[k])*v/len(hist[k]) for k,v in common.items())/size for hist in (a,b)]
        print(label,'shared groups',len(common),'weight',size,'conditional delta on keep/both',*(f'{v:+.6f}' for v in means))
    force(models,lines['keep_on'],m,stats);check_artifact(stats)
    print('End weight',sha(W));assert sha(W)==WT
    print('REPLAY PASS')

if __name__=='__main__':
    with open('replay.txt','w',buffering=1) as output,contextlib.redirect_stdout(output):run()
