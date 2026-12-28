"""D138. Run from this directory with the campaign's dpy analyze.py.
All grid and mechanism numbers come from the stock model, not D88's scores.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import csv
import hashlib
import math
import itertools
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from dataclasses import dataclass

HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
sys.path.insert(0, str(HERE.parents[1] / 'tools'))
from common import load, poem, WDIR
import torch
from daughter import rms_norm

WT = Path(WDIR) / 'model.safetensors'
PRIOR = HERE.parent / '20261225-burn-D88' / 'openings.tsv'
WSHA = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
PSHA = '4ce4c9a9011430b67a3ffa43ff91220023157631d836e19a84df9b60722c2df0'
APP = {'~喚': '~喚我。喚你。', '~知': '~知音。知音。知音。'}
LENS = range(65, 129)
TOL = 1e-10
errors = defaultdict(float)
checks = Counter()

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def check(tag, a, b):
    e = (a-b).abs().max().item() if isinstance(a,torch.Tensor) else abs(a-b)
    assert e < TOL, (tag,e)
    errors[tag] = max(errors[tag],e)
    checks[tag] += 1

def pic(s):
    return s.replace('\n','⏎').replace(' ','␠')

def unpic(s):
    return s.replace('⏎','\n').replace('␠',' ')

def rot(s,r):
    r %= len(s)
    return s[r:]+s[:r]

def repeat(s,r,L):
    a = rot(s,r)
    return (a*(L//len(a)+1))[:L]

def canon(s):
    return min(rot(s,r) for r in range(len(s)))

def short_period(s):
    return next((j for j in range(1,17) if s[j:]==s[:-j]),None)

def which(s,text):
    z = [r for r in range(len(s)) if repeat(s,r,len(text))==text]
    assert len(z)==1
    return z[0]

def blockseq(p,r):
    return [(r+64*i)%p for i in range(p//math.gcd(p,64))]

def fmt(xs):
    return ','.join(str(i) for i in xs) or '-'

def spans(xs):
    out = []
    for _,d in itertools.groupby(enumerate(sorted(xs)),lambda v:v[1]-v[0]):
        v=[i for j,i in d]
        out.append(str(v[0]) if len(v)==1 else f'{v[0]}..{v[-1]}')
    return fmt(out)

def save(name, rows):
    rows=list(rows)
    with open(name,'w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader(); w.writerows(rows)
    print('TABLE',name,'rows',len(rows),'sha256',sha(name))

def enc(s):
    assert m.decode(m.encode(s))==s
    return m.encode(s)

def candidates():
    with PRIOR.open(encoding='utf8',newline='') as f:
        data=[row for row in csv.DictReader(f,delimiter='\t') if row['form']=='marked']
    assert len(data)==len(m.vocab)==384
    prior={unpic(d['input']): d for d in data}
    assert list(prior)==['~'+c for c in m.vocab]
    alltext=[unpic(d['first_257_incl_prompt']) for d in data]
    assert all(len(s)==257 and s.startswith(a) for s,a in zip(alltext,prior))
    gaps=[]
    for i in range(0,len(data),8):
        ids=torch.tensor([enc(x[:129]) for x in alltext[i:i+8]])
        lp=m.forward(ids[:,:128])[:,1:,:]
        lp[:,:,1]=-torch.inf
        assert torch.equal(lp.argmax(-1),ids[:,2:])
        val=lp.topk(2,-1).values
        gaps.append((val[:,:,0]-val[:,:,1]).min().item())
    print('GATE D88 marked prompts',len(data),'stock teacher forced through total 129, choices',sum(len(t[:129])-2 for t in alltext),'min masked log gap',min(gaps))
    pages={a:t[64:129] for a,t in zip(prior,alltext)}
    motifs={}
    for a,page in pages.items():
        k=short_period(page)
        if k is None: continue
        u=canon(page[:k]); motifs[a]=APP.get(a,u)
        assert u==canon(motifs[a])
    print('FIRST SLIDE apparent period <=16',len(motifs),'of',len(data),'noncandidates',fmt(pic(a) for a in pages if a not in motifs))
    assert len(motifs)==382
    return prior,pages,motifs

@dataclass(frozen=True)
class Cell:
    want: str
    win: str
    alt: str
    gap: float
    g: float
    # optional pair contrast: joint probabilities for vocab and copy
    vt: float=0.0
    vo: float=0.0
    ct: float=0.0
    co: float=0.0
    @property
    def v(self): return (self.vt-self.vo)/(1-self.g)
    @property
    def c(self): return (self.ct-self.co)/self.g
    @property
    def D(self): return self.vt-self.vo+self.ct-self.co
    @property
    def triple(self): return self.g,self.v,self.c
    def fields(self):
        return dict(want=pic(self.want),win=pic(self.win),alt=pic(self.alt),gap=self.gap,g=self.g,
                    vt=self.vt,vo=self.vo,ct=self.ct,co=self.co,v=self.v,c=self.c,D=self.D)

def mix(g,v,c): return (1-g)*v+g*c

def pairrow(prob,cp,want,op):
    # The best other character excludes both the target and id 1.
    masked=prob.clone(); masked[1]=-torch.inf; top=int(masked.argmax())
    ti=m.id[want]; masked[ti]=-torch.inf; alt=int(masked.argmax())
    t,o=m.id['~'],m.id[op]; v=prob-cp
    cell=Cell(want,m.vocab[top],m.vocab[alt],float(prob[ti]-prob[alt]),float(cp.sum()),
              float(v[t]),float(v[o]),float(cp[t]),float(cp[o]))
    assert cell.g>0 and cell.g<1
    check('additive',cell.D,float(prob[t]-prob[o])); check('mixture',cell.D,mix(*cell.triple))
    return cell

def scatter(ids,cp):
    z=torch.zeros((*cp.shape[:-1],len(m.vocab)),dtype=cp.dtype)
    return z.scatter_add_(-1,ids[:,None,:].expand_as(cp),cp)

def grid_all(units):
    # All 64 predictions from one oldest phase use causal prefixes of one forward.
    units=sorted(units)
    plan=[(s,r) for s in units for r in range(len(s))]
    G={s:{} for s in units}
    for i in range(0,len(plan),8):
        batch=plan[i:i+8]
        ids=torch.tensor([enc(repeat(s,r,129)) for s,r in batch]); buf={}
        inputs=ids[:,:128]
        prob=m.forward(inputs,cache=buf)[:,64:].exp()
        cp=buf['copy'][:,64:]; g=cp.sum(-1)
        copied=scatter(inputs,cp)
        check('sum',prob.sum(-1),torch.ones_like(g))
        assert (prob-copied).min().item()>-TOL
        allowed=prob.clone(); allowed[...,1]=-torch.inf
        vals,idx=allowed.topk(2,-1)
        assert (vals[...,0]-vals[...,1]).min().item()>TOL
        req=ids[:,65:]; alt=torch.where(idx[...,0]==req,idx[...,1],idx[...,0])
        gap=(prob.gather(-1,req[...,None])-prob.gather(-1,alt[...,None])).squeeze(-1)
        for b,(s,r) in enumerate(batch):
            focus=s in APP.values()
            for j,L in enumerate(LENS):
                y=s[(r+L)%len(s)]; assert y==m.vocab[int(req[b,j])]
                u=Cell(y,m.vocab[int(idx[b,j,0])],m.vocab[int(alt[b,j])],float(gap[b,j]),float(g[b,j]))
                if focus:
                    q=pairrow(prob[b,j],copied[b,j],y,s[1]); assert q.win==u.win
                    check('top',q.gap,u.gap)
                    short=inputs[b:b+1,:L]; sub={}
                    single=m.forward(short,cache=sub)[0,-1].exp()
                    check('truncated',single,prob[b,j]); check('truncated_copy',sub['copy'][0,-1],cp[b,j,:L])
                    assert sub['copy'].size(-1)==L
                    single[1]=-1; assert u.win==m.vocab[int(single.argmax())]
                    u=q
                G[s][r,L]=u
    print('GATE stock grid distinct units',len(G),'rotations',len(plan),'cells',sum(map(len,G.values())),
          'min abs eligible gap',min(abs(z.gap) for gg in G.values() for z in gg.values()))
    save('grid.tsv',(dict(unit=pic(s),r=r,L=L,want=pic(z.want),win=pic(z.win),best_other=pic(z.alt),gap=z.gap,g=z.g)
                     for s,gg in G.items() for (r,L),z in gg.items()))
    save('pairs.tsv',(dict(prompt=a,unit=s,r=r,L=L,**z.fields()) for a,s in APP.items() for (r,L),z in G[s].items()))
    return G

def first(gg,p,r):
    for b,r0 in enumerate(blockseq(p,r)):
        for L in LENS:
            z=gg[r0,L]
            if z.want!=z.win: return (64*b+L-65,r0,L,z.want,z.win)
    return None

def replay(a,s,d,page):
    # Independent free decisions until a complete repeated post-slide page.
    w=[]; text=enc(a); seen={}; trace=[]
    for tok in text: w=m._push(w,tok)
    while len(text)<4226:
        n=len(text)
        if n>=129 and len(w)==65:
            key=tuple(w)
            if key in seen:
                entry=seen[key]; break
            seen[key]=n
        prob=m.forward(torch.tensor([w]))[0,-1].exp(); prob[1]=-1
        tok=int(prob.argmax()); actual=m.vocab[tok]
        if n>=129:
            trace.append(dict(prompt=a,next_total=n+1,next_generated=n+1-len(a),L=len(w),
                              expected=repeat(s,which(s,page),n-64+1)[-1],chosen=actual,
                              D=float(prob[m.id['~']]-prob[m.id[a[-1]]]),p_chosen=float(prob[tok]),suffix=m.decode(w[-10:])))
        text.append(tok); w=m._push(w,tok)
    else: raise AssertionError('censored')
    seq=m.decode(text); assert seq[:257]==unpic(d['first_257_incl_prompt']) and seq[64:129]==page
    assert entry==int(d['entry_total']) and n==int(d['proof_total'])
    cycle=seq[entry:n]
    k=next(q for q in range(1,len(cycle)+1) if len(cycle)%q==0 and cycle[:q]*(len(cycle)//q)==cycle)
    j=entry
    while j>len(a) and seq[j-1]==cycle[(j-1-entry)%k]: j-=1
    skip=j-len(a); final=seq[j:j+k]
    assert skip==int(d['skip_generated']) and final==unpic(d['rotation_at_onset']) and k==int(d['period_letters'])
    miss=next(i for i,t in enumerate(trace) if t['chosen']!=t['expected'])
    t=trace[miss]; assert t['chosen']==a[-1] and t['expected']=='~'
    assert miss=={'~喚':197,'~知':1}[a]
    print('ANCHOR',a,'apparent',s,'period',len(s),'first page',page,'r0',which(s,page))
    print('FREE',a,'match after 129:',miss,'first wrong total',t['next_total'],'generated',t['next_generated'],'L',t['L'],
          'expected',t['expected'],'actual',t['chosen'],'suffix',t['suffix'],'skip_generated',skip,'true_start_generated',skip+1,
          'true',final,'period',k,'entry_total',entry,'proof_total',n)
    print('POST-MISS',a,'generated ~ positions through proof',fmt(i-len(a)+1 for i,x in enumerate(seq) if x=='~' and i>=129+miss),
          'slice from miss to onset inclusive',seq[129+miss:j+1])
    marks=[i-len(a)+1 for i,x in enumerate(seq) if x=='~' and i>=129+miss]
    print('POST-MISS',a,'mark count',len(marks),'consecutive intervals',fmt(y-x for x,y in zip(marks,marks[1:])))
    return trace,miss,final

def control_summary(G,prior,pages,motifs):
    out=[]; group={a:s for a,s in motifs.items() if a not in APP}
    for a,s in motifs.items():
        r=which(s,pages[a]); p=len(s); gg=G[s]; reachable=set(blockseq(p,r))
        f=first(gg,p,r)
        if a in APP: assert f is not None; continue
        assert f is None and int(prior[a]['entry_total'])==129 and int(prior[a]['period_letters'])==p
        assert canon(unpic(prior[a]['rotation_at_onset']))==canon(s)
        assert int(prior[a]['proof_total'])==129+64*len(reachable)
        off=[v for (rr,L),v in gg.items() if rr not in reachable]
        on=[v for (rr,L),v in gg.items() if rr in reachable]
        out.append(dict(prompt=pic(a),unit=pic(s),r0=r,reachable=fmt(sorted(reachable)),period=p,on=len(on),
                        min_on=min(v.gap for v in on),off=len(off),off_miss=sum(v.win!=v.want for v in off),
                        min_all=min(v.gap for v in gg.values()),off_mark_miss=sum(v.win!=v.want and v.want=='~' for v in off),
                        all_starts_that_break=fmt(j for j in range(p) if first(gg,p,j) is not None)))
    save('controls.tsv',out); assert len(out)==380
    print('NEGATIVE CONTROL on-schedule: marked never-break prompts',len(group),'distinct units',len(set(group.values())),
          'prompt-weighted on-schedule cells',sum(z['on'] for z in out),'errors 0','min gap %.9f'%min(z['min_on'] for z in out))
    print('OFF-SCHEDULE by prompt: prompts with unseen rotations',sum(z['off']>0 for z in out),'prompts with unseen error',sum(z['off_miss']>0 for z in out),
          'off cells',sum(z['off'] for z in out),'misses',sum(z['off_miss'] for z in out),'mark misses',sum(z['off_mark_miss'] for z in out))
    for name,test in [('all',lambda s:True),('unit includes ~',lambda s:'~' in s),('unit period 7',lambda s:len(s)==7),('unit period 10',lambda s:len(s)==10)]:
        names=[a for a,s in group.items() if test(s)]
        unique=sorted(set(group[a] for a in names)); bad=[s for s in unique if any(v.gap<0 for v in G[s].values())]
        cells=[z for s in unique for z in G[s].values()]; mark=[z for z in cells if z.want=='~']
        print('CONTROL all rotations',name,'openers',len(names),'unique units',len(unique),'units failing',len(bad),'openers affected',sum(group[a] in bad for a in names),
              'unique fails/cells',f'{sum(z.gap<0 for z in cells)}/{len(cells)}','~ fails/cells',f'{sum(z.gap<0 for z in mark)}/{len(mark)}',
              'minimum margin',f'{min(z.gap for z in cells):.9f}' if cells else 'NA','bad units',fmt(pic(s) for s in bad))
    # All control motifs are counted once here, even if several openers share one.
    unique=set(group.values()); z,s,r,L=min(((v,u,i,l) for u in unique for (i,l),v in G[u].items()),key=lambda x:x[0].gap)
    print('CONTROL weakest all-phase',pic(s),'r',r,'L',L,'want',pic(z.want),'wins',pic(z.win),'vs',pic(z.alt),'gap',f'{z.gap:+.9f}')
    print('CONTROL whole grid verified using causal prefixes: no prompt reweighting in unique counts')
    for a,s in group.items():
        if len(s) not in (7,10): continue
        print('EXP matched period',a,s,'period',len(s),'first r',which(s,pages[a]))
        for L in ((70,127) if len(s)==7 else (66,)):
            z=details(repeat(s,-L,L),a[-1])[0]
            check('control_grid',z.gap,G[s][(-L)%len(s),L].gap)
            print('EXP matched mark',a,'L',L,desc(z),'best rival',z.alt,'gap %+.9f'%z.gap)

# Independent reconstruction of final scores for slot interventions.
def details(text, op, store=None):
    ids=torch.tensor([enc(text)]); buf={}; W=m.W; L=len(text)
    raw=m.forward(ids,cache=buf)[0,-1].exp()
    cp=buf['copy'][0,-1]
    z=pairrow(raw,scatter(ids,buf['copy'])[0,-1],'~',op)
    x=m.embed[ids]
    for l in range(2):
        h=rms_norm(x); att=0
        for i in range(2):
            nm=f'layers.{l}.heads.{i}'
            att=att+buf[nm]@(h@W[nm+'.v'].T)@W[nm+'.o'].T
        x=x+att+buf[f'layers.{l}.mlp']@W[f'layers.{l}.second'].T
    h=rms_norm(x[0]); last=h[-1]
    vocab=m.unembed@last+W['bias'][L-1]
    k=h@W['pointer.k'].T; q=W['pointer.q']@last
    prev=torch.cat((q.new_zeros(1),k[:-1,:64]@q[:64])) / math.sqrt(128)
    own=(k[:,64:]@q[64:])/math.sqrt(128)
    score=prev+own+W['position.2'][L-1,:L]
    def evalscore(s):
        w=torch.cat((vocab,s)).softmax(0)
        co=torch.zeros_like(vocab).scatter_add(0,ids[0],w[len(m.vocab):]); p=w[:len(m.vocab)]+co
        return pairrow(p,co,'~',op),p,w[len(m.vocab):]
    zz,pp,pc=evalscore(score)
    check('final_distribution',pp,raw); check('cache_slots',pc,cp)
    check('vocab_conditional',z.v,float(vocab.softmax(0)[m.id['~']]-vocab.softmax(0)[m.id[op]]))
    check('copy_conditional',z.c,zz.c)
    no_old=score.clone(); no_old[0]=-torch.inf
    no_pre=no_old.clone(); no_pre[1]-=prev[1]
    if store is not None:
        store.update(k=k,q=q,prev=prev,score=score,evalscore=evalscore)
    return z,cp,prev,evalscore(no_old)[0],evalscore(no_pre)[0]

def boundary_extras(text, op):
    # Only the shared suffix slots remain in the patch. The long page uses
    # these exact same distances. Query, contextualized keys, and the missing
    # predecessor half of the first shared key can be patched independently.
    L=len(text); suf=text[1:]; long={}; short={}
    z=details(text,op,long)[0]; zz=details(suf,op,short)[0]
    same=[j for j in range(1,L) if text[j-1:j+1]==text[:2]]
    impacts=[]
    for j in same:
        changed=long['score'].clone(); changed[j]-=long['prev'][j]
        cut=long['evalscore'](changed)[0]
        impacts.append(cut.D)
    print('EXP one predecessor score zeroed, original slot retained, L',L,'pair',text[:2],
          'uncut %+.9f earliest %+.9f'%(z.D,impacts[0]),'positions affected separately',len(same),
          'flips',sum(d*z.D<0 for d in impacts),'range',f'{min(impacts):+.9f}..{max(impacts):+.9f}')
    if L!=71: return
    table={}
    for qsrc,ksrc,pred in itertools.product('SL',repeat=3):
        q=(short if qsrc=='S' else long)['q']
        k=short['k'] if ksrc=='S' else long['k'][1:]
        left=long['k'][0,:64] if pred=='L' else q.new_zeros(64)
        lagged=torch.cat((left[None],k[:-1,:64]),dim=0)
        sc=(lagged@q[:64]+k[:,64:]@q[64:])/math.sqrt(128)+m.W['position.2'][L-2,:L-1]
        row=short['evalscore'](sc)[0]
        table[qsrc+ksrc+pred]=row.D
        if qsrc==ksrc==pred=='S': check('patch_stock',row.D,zz.D)
        if qsrc==ksrc==pred=='L': check('patch_long_scores',sc,long['score'][1:])
    print('EXP shared 70, short vocabulary, copy query/keys/left predecessor sources S=70 L=71:',
          ' '.join(f'{k}:{v:+.9f}' for k,v in table.items()))
    print('EXP full L=71 %+.9f vs L=70 %+.9f'%(z.D,zz.D))

def desc(z):
    return ('win=%s Pmark=%.9f Popener=%.9f D=%+.9f Vjoint=%+.9f Cjoint=%+.9f g=%.9f v=%+.9f c=%+.9f'
            %(z.win,z.vt+z.ct,z.vo+z.co,z.D,z.vt-z.vo,z.ct-z.co,z.g,z.v,z.c))

def deltas(a,b):
    g,v,c=[(x+y)/2 for x,y in zip(a.triple,b.triple)]
    d=((1-g)*(b.v-a.v),g*(b.c-a.c),(c-v)*(b.g-a.g))
    check('difference',sum(d),b.D-a.D)
    return d

def diag(a,s,gg,r,trace,miss,seams,slots,pre):
    p=len(s); op=a[-1]
    print('\nMOTIF',a,s,'p',p,'r indexes oldest token, L includes final cue, D=~ minus',op)
    print('next block +64 mod p =',64%p,'gcd',math.gcd(64,p),'observed starting r',r,'block order if forced',fmt(blockseq(p,r)))
    print('Symbols D positive + / negative - at every L=65..128, regardless of cue. Capital T=expected ~ wins; X=expected ~ loses; !=other miss; .=other correct')
    starts=[]
    for j in range(p):
        f=first(gg,p,j); starts.append(f[0] if f else 'never')
        zs=[gg[j,L] for L in LENS]; wrong=[L for L,z in zip(LENS,zs) if z.win!=z.want]
        print('r',j,'page65',repeat(s,j,65),'Dsign',''.join('+' if z.D>0 else '-' if z.D<0 else '0' for z in zs))
        print('r',j,'tests ',''.join(('T' if z.win=='~' else 'X') if z.want=='~' else ('.' if z.win==z.want else '!') for z in zs),
              'bad_L',fmt(wrong),'first_miss_after_matches',f or 'never')
    print('MATCHES by starting r=0..p-1',fmt(starts))
    print('ORDER starting r as on path',fmt(blockseq(p,r)), 'matches',fmt(starts[j] for j in blockseq(p,r)))
    print('GREEDY block errors',sum(z.win!=z.want for z in gg.values()),'/',len(gg),'nonmark',sum(z.win!=z.want and z.want!='~' for z in gg.values()))
    f=first(gg,p,r); assert f is not None and f[0]==miss and f[3:] == ('~',op)
    sched=blockseq(p,r)
    for n,t in enumerate(trace[:miss+1]):
        z=gg[sched[(n//64)%len(sched)],65+n%64]; assert z.win==t['chosen'] and z.want==t['expected']
        check('direct_path',t['D'],z.D)
    mark={L: gg[(-L)%p,L] for L in LENS}
    assert all(z.want=='~' for z in mark.values()) and s.count('~')==1
    fail=[L for L,z in mark.items() if z.D < -TOL]; badr=sorted({(-L)%p for L in fail})
    print('~ cue negative',len(fail),'of',len(mark),'L',fmt(fail),'r',fmt(badr),'negative phases',len(badr),'/',p)
    print('COMPACT',a,'all errors %d/%d'%(sum(z.gap<0 for z in gg.values()),len(gg)),
          'matched ~ winners',dict(Counter(z.win for z in mark.values())),
          'opener wins %d/%d'%(sum(z.win==op for z in mark.values()),len(mark)))
    for key in ['D','v','c']:
        v={L:getattr(z,key) for L,z in mark.items()}; assert min(abs(x) for x in v.values())>TOL
        print('MARK',key,'negative',sum(x<0 for x in v.values()),'positive',sum(x>0 for x in v.values()),'negative L',spans(L for L,x in v.items() if x<0),
              'range',f'{min(v.values()):+.9f}..{max(v.values()):+.9f}')
    roll=[L for L in LENS if all(gg[j,L].win==gg[j,L].want for j in range(p))]
    print('ROLLING intact p-step loops',len(roll),'of',len(LENS),'safe L',spans(roll),'unsafe L',spans(set(LENS)-set(roll)))
    print('COMPACT rolling',f'{len(roll)}/{len(LENS)}','L:D',fmt(f'{L}:{mark[L].D:+.6f}' for L in (65,66,69,70,71,77,120,127,128)))
    print('ROLLING D per L at matched ~ cue (oldest r = -L mod p)')
    for L,z in mark.items():
        print(f'  {a} L={L} r={(-L)%p} {desc(z)}')
    # On the repeating schedule from the first page, identify the comparison ~.
    def lookup(n): return (sched[(n//64)%len(sched)],65+n%64)
    ok=[n for n in range(miss) if gg[lookup(n)].want==gg[lookup(n)].win=='~']
    if ok: n0=max(ok); mode='last success before miss'
    else:
        ok=[n for n in range(miss+1,miss+1+64*len(sched)) if gg[lookup(n)].want==gg[lookup(n)].win=='~']
        if ok: n0=min(ok); mode='next forced success'
        else: n0=None; mode='nearest matched L'
    jF,LF=lookup(miss)
    print('FIRST MISS block arithmetic',miss//64,'x 64 +',miss%64,'=',miss,'L=65 +',miss%64,'=',LF,
          'window',repeat(s,jF,LF),'complete units',LF//p,'fixed suffix in seam test',LF-p)
    for j in range(p):
        z=gg[j,LF]; print('AT BREAK LENGTH all r',a,'L',LF,'r',j,'end',repeat(s,j,LF)[-p:],'expected',z.want,
                          'winner',z.win,'alt',z.alt,'D %+.9f'%z.D,'gap %+.9f'%z.gap)
    missing=not any(z.win=='~' for z in mark.values())
    if n0 is not None: jS,LS=lookup(n0)
    elif not missing:
        LS=min((L for L,z in mark.items() if z.win=='~'),key=lambda L:(abs(L-LF),L)); jS=(-LS)%p
    else:
        assert a=='~知'
        LS=pre.rindex('~'); jS=None
        mode='EXPLORATORY pre-slide actual (registered S unavailable)'
    textS=pre[:LS] if missing else repeat(s,-LS,LS)
    success=details(textS,op)[0]; err=mark[LF]
    assert success.win=='~'
    if missing:
        pure=repeat(s,-LS,LS)
        common=next((i for i in range(LS) if textS[-i-1]!=pure[-i-1]),LS)
        print('UNAVAILABLE: no successful rotation for',a,'S below is exploratory, not a periodic control')
        print('EXP observed pre-slide L',LS,'suffix shared',common,'intact unit D %+.9f'%mark[LS].D,
              'actual D %+.9f'%success.D,'text',textS)
    else: check('success',success.D,mark[LS].D)
    print('CONTRAST',a,'S',mode,'after',n0,'matches/forced steps, r',jS,'L',LS,'vs F after',miss,'r',jF,'L',LF)
    if n0 is not None and n0<miss:
        # At the two identical cues, force a rolling window on each actual
        # pre-decision text. Larger than stock here means recalling discarded text.
        hist=[pre+''.join(t['chosen'] for t in trace[:b]) for b in (n0,miss)]
        assert hist[0][-LS:]==textS and hist[1][-LF:]==repeat(s,-LF,LF)
        same=0
        for L in LENS:
            assert hist[0][-L:]==hist[1][-L:]==repeat(s,-L,L)
            same+=1
        print('FIXED HISTORY',a,'actual decisions generated',*(len(t)+1-len(a) for t in hist),
              'identical suffix and grid row',f'{same}/{len(LENS)}','tested through',max(LENS))
    for cond,L in [('S',LS),('F',LF)]:
        text=textS if cond=='S' else repeat(s,(-L)%p,L); z,cp,prev,_,_=details(text,op)
        check('pair_detail',z.D,(success if cond=='S' else err).D)
        print(a,cond,'L',L,desc(z),'Vmark %.9f Vopener %.9f Cmark %.9f Copener %.9f'%(z.vt,z.vo,z.ct,z.co))
        print('COMPACT',a,cond,'L',L,'~ %.6f opener %.6f Vjoint %+.6f Cjoint %+.6f D %+.6f g %.6f v %+.6f c %+.6f'%
              (z.vt+z.ct,z.vo+z.co,z.vt-z.vo,z.ct-z.co,z.D,z.g,z.v,z.c))
        by=defaultdict(float); ct=Counter()
        for i,c in enumerate(text):
            if c not in ['~',op]: continue
            k=(text[i-1] if i else '∅')+'→'+c; by[k]+=cp[i].item(); ct[k]+=1
            slots.append(dict(prompt=a,condition=cond,L=L,offset=i,lag=L-1-i,pair=k,copy=float(cp[i]),prev_score=float(prev[i])))
        print('  predecessor:count:joint copy',' '.join(f'{k}:{ct[k]}:{by[k]:.9f}' for k in sorted(by)))
    print('HYBRIDS S->F; source order g,v,c; eligible pair margin D (not full winner)')
    for mask in itertools.product('SF',repeat=3):
        y=mix(*(dict(S=success,F=err)[k].triple[i] for i,k in enumerate(mask)))
        print(' ',''.join(mask),f'{y:+.9f}')
    V,C,G=deltas(success,err)
    print('CHANGE S->F',f'dD={err.D-success.D:+.9f} vocab={V:+.9f} copy_route={C:+.9f} copy_budget={G:+.9f}',
          f'joint_vocab={(err.vt-err.vo)-(success.vt-success.vo):+.9f} joint_copy={(err.ct-err.co)-(success.ct-success.co):+.9f}')
    print('ONLY c swap S->F %+.9f F->S %+.9f'%(mix(success.g,success.v,err.c),mix(err.g,err.v,success.c)))
    print('COMPACT mix',a,'vpart %+.6f cpart %+.6f gpart %+.6f total %+.6f c swaps %+.6f %+.6f'%
          (V,C,G,err.D-success.D,mix(success.g,success.v,err.c),mix(err.g,err.v,success.c)))
    print('SAME r as miss, L:D',fmt(f'{L}:{z.D:+.9f}' for L,z in mark.items() if (-L)%p==jF))
    # A perfect periodic cue at fixed L has one r only. Now make a seam.
    rescue=False
    for cond,L in [('F',LF),('S',LS)]:
        if cond=='S' and missing: continue
        text=repeat(s,(-L)%p,L); results=[]
        for delta in range(p):
            left=rot(text[:p],delta); new=left+text[p:]
            assert len(new)==len(text) and Counter(text)==Counter(new) and new[p:]==text[p:]
            z=details(new,op)[0]; results.append(z)
            if delta==0: check('intact',z.D,mark[L].D)
            if delta and cond=='F' and z.win=='~' and z.gap>TOL: rescue=True
            seams.append(dict(prompt=a,condition=cond,L=L,delta=delta,left=left,recent=text[p:],**z.fields()))
            print('SEAM',cond,'L',L,'shift',delta,'oldest',left,'|',new[p:p+4],desc(z))
        print('SEAM nonidentity',cond,'L',L,'~ wins',sum(z.win=='~' for z in results[1:]),'of',p-1,'opener wins',sum(z.win==op for z in results[1:]),
              'rescues/shifts winning ~',fmt(i for i,z in enumerate(results) if i and z.win=='~'))
    for L in list(LENS)[1:]:
        short,long=mark[L-1],mark[L]
        if short.win==long.win: continue
        text=repeat(s,(-L)%p,L); zl,cp,prev,no1,no2=details(text,op)
        assert text[1:]==repeat(s,(-(L-1))%p,L-1)
        print('BOUNDARY truncate L',L,'oldest',text[:4],f'long={zl.D:+.9f} drop_slot={no1.D:+.9f} also_zero_prev={no2.D:+.9f} actual_short={short.D:+.9f}',
              f'slot0={float(cp[0]):.9f} slot1={float(cp[1]):.9f} pred_score={float(prev[1]):+.9f}')
        dv,dc,dg=deltas(long,short)
        print('  short - long',f'{short.D-long.D:+.9f} vpart={dv:+.9f} cpart={dc:+.9f} gpart={dg:+.9f}')
        boundary_extras(text,op)
    A=(len(badr)==1 and badr==[jF] and all(z.win==z.want or (z.want=='~' and z.win==op) for z in gg.values()))
    C=(min(success.v,err.v)>TOL and mix(success.g,success.v,err.c)<-TOL and mix(err.g,err.v,success.c)>TOL)
    print('TESTS',a,'A single',A,'B rescue',rescue,'C routing',C if not missing else 'NA','v sign changes S:F',success.v*err.v<0,'c sign changes S:F',success.c*err.c<0)
    return A,rescue,C

@torch.no_grad()
def main():
    global m
    print('D138 | The false refrain after ~喚 | Daughter EIM-1 | D88 anchor | 2026-12-27')
    print('PREREG.md sha256',sha('PREREG.md'),'analyze.py sha256',sha('analyze.py'))
    original=Path('PREREG.md').read_bytes().split(b'\n### 2026-12-27 EST')[0]
    print('Original registration sha256',hashlib.sha256(original).hexdigest())
    assert hashlib.sha256(original).hexdigest()=='7a2720ca1a05a68d98e8037cdf4071284da51fffd8cce7ccd137e4fb9d8512e1'
    print('weights sha256 before',sha(WT)); assert sha(WT)==WSHA
    print('D88 openings.tsv sha256',sha(PRIOR)); assert sha(PRIOR)==PSHA
    m=load(threads=1); print('stock',m.embed.dtype,m.embed.device,'torch threads',torch.get_num_threads(),'vocab',len(m.vocab))
    assert m.embed.dtype==torch.float64 and m.embed.device.type=='cpu' and torch.get_num_threads()==1
    assert m.id['＊']==1 and m.encode(''.join(m.vocab))==list(range(384))
    assert blockseq(7,0)==list(range(7)) and blockseq(10,0)==[0,4,8,2,6]
    # Positive and negative unit tests for the phase traversal and first-miss rule.
    g={(r,L):Cell('~','~','我',.5,.2) for r in range(10) for L in LENS}
    g[4,68]=Cell('~','我','我',-.5,.2); assert first(g,10,0)==(67,4,68,'~','我') and first(g,10,1) is None
    print('GATE synthetic phase error and unreachable parity PASS')
    prior,pages,motifs=candidates()
    free={a:replay(a,s,prior[a],pages[a]) for a,s in APP.items()}
    save('free.tsv',(row for a in APP for row in free[a][0]))
    gg=grid_all(set(motifs.values())|{canon(v[2]) for v in free.values()})
    control_summary(gg,prior,pages,motifs)
    slots=[]; seams=[]; tests={}
    for a,s in APP.items():
        tr,n,true=free[a]
        tests[a]=diag(a,s,gg[s],which(s,pages[a]),tr,n,seams,slots,unpic(prior[a]['first_257_incl_prompt'])[:129])
        zz=gg[canon(true)]; print('TRUE CYCLE all-phase',a,true,'fails',sum(t.gap<0 for t in zz.values()),'of',len(zz),'min margin %.9f'%min(t.gap for t in zz.values()))
    save('slots.tsv',slots); save('seams.tsv',seams)
    for key in sorted(errors): print('GATE',key,'checks',checks[key],'max abs error',f'{errors[key]:.3e}')
    n=sum(tests['~喚']); print('D138 VERDICT',('REFUTED' if n==0 else 'SUPPORTED' if n==3 else 'PARTIALLY SUPPORTED'),f'{n}/3','A,B,C',tests['~喚'])
    Path('poem.txt').write_text(poem(m,seed=20261227)+'\n',encoding='utf8')
    print('poem.txt stock ritual seed 20261227 not analyzed')
    print('weights sha256 after',sha(WT)); assert sha(WT)==WSHA
    print('PREREG.md sha256 after',sha('PREREG.md'))
    print('GATES PASS')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8',buffering=1) as out, redirect_stdout(out): main()
