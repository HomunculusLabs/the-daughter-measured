"""Independent D104-v: stock teacher-forced seed verification and pointer replay.
The scored outputs below are calculated from stock states, NOT read from trials.tsv.
Run with campaign dpy from D104-v. No sibling code is imported/executed.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import random, csv, json, os, hashlib, math, re, time, importlib.util
from collections import Counter,defaultdict
from datetime import datetime
from copy import copy
from itertools import combinations
import torch as t
sys.path.insert(0,str(Path('../../tools').resolve()))
from common import load, WDIR
src=Path('../20261227-burn-D104')
weights=Path(WDIR)/'model.safetensors'
logfile=Path('replay.txt')
start=time.monotonic()
def log(*msg):
    print(*msg,flush=True)
    with logfile.open('a') as f: print(*msg,file=f)
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def now(): return datetime.now().astimezone().isoformat(timespec='seconds')
err=defaultdict(float)
def check(label,d,eps=1.e-9):
    e=float(d.abs().max()); assert e<=eps,(label,e)
    err[label]=max(err[label],e)

def receipts():
    out=(src/'output.txt').read_text(); saved=(src/'verify.txt').read_text()
    reg=(src/'PREREG.md').read_bytes()
    assert hashlib.sha256(reg).hexdigest()=='47f0cdc870c20f0be551f452d2fe30073f173d8c2f73e20e64848b8b8d93d350'
    assert digest(weights)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    for p in (weights,Path(WDIR)/'config.json',src/'PREREG.md',src/'analyze.py'):
        for stage in ('before','after'): assert f'{stage} {p.name} sha256 {digest(p)}' in out
    for name in ('screen.jsonl','trials.tsv','poem.txt','display.py'):
        assert name+' sha256 '+digest(src/name) in out
    for name in ('brief.md','index_line.txt','followups.json','output.txt'):
        assert digest(src/name) in saved
    log('D104 original registration and dated exception:')
    pre=reg.split(b'### 2026-12-27 11:17 EST')[0].rstrip()
    pref=[hashlib.sha256(pre+s).hexdigest() for s in (b'',b'\n',b'\n\n')]; prefix_ok=[s for s in pref if s.encode() in reg]
    log('pre-exception digest matching prefix variants:',prefix_ok,'NumPy importable:',importlib.util.find_spec('numpy') is not None)
    for name in ('PREREG.md','analyze.py','screen.jsonl','trials.tsv','poem.txt','display.py','output.txt','brief.md','index_line.txt','followups.json','check_receipts.py','verify.txt'):
        p=src/name; log('source',name,datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat(),digest(p))
    assert (src/'PREREG.md').stat().st_mtime < (src/'screen.jsonl').stat().st_mtime < (src/'trials.tsv').stat().st_mtime
    for name in ('brief.md','index_line.txt','followups.json'):
        txt=(src/name).read_text(); tokens=re.findall(r'D\d+|L\d+H\d+|[+-]?\d+(?:\.\d+)?(?:/\d+)?%?',txt)
        assert all(z in out for z in tokens)
        log('receipted literals',name,len(tokens),' '.join(tokens))
    assert re.findall('^## (.*)$',(src/'brief.md').read_text(),re.M)==['Verified','What it means','Open questions']
    assert (src/'brief.md').read_text().startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D104')
    assert len((src/'index_line.txt').read_text().splitlines())==1
    fu=json.loads((src/'followups.json').read_text()); assert len(fu)<=2
    for x in fu:
        assert set(x)=={'title','goal'} and all(type(y)==str and y.strip() for y in x.values()); log('follow-up',x['title'])
    for dn,key in [('D09-repl','without shifted half: 0.35862'),('D09-repl-v','hitNoShift: 0.35862')]:
        p=Path('../20261225-burn-'+dn); line=next(s for s in (p/'output.txt').read_text().splitlines() if key in s)
        log('prior, not reproduced in this card:',dn,line)
    assert '0.35862' in (Path('../20261225-burn-D09-repl-v')/'brief.md').read_text()

# Enumerate non-overlapping pairs by occupied slot sets, taking lexical order for RNG draws.
def choose(text,seed):
    def han(s): return 0x4e00<=ord(s)<=0x9fff
    cand={u:{u,u+1} for u in range(1,len(text)-11) if text.count(text[u])==1 and all(han(c) for c in text[u:u+2])}
    pairs=[(i,j) for i,j in combinations(cand,2) if cand[i].isdisjoint(cand[j])]
    targets=[(a,b) for a,b in pairs if text[a+1]==text[b+1] and b-a>=6]
    if not targets: return 'no_target',None
    valid={}
    for a,b in targets:
        exclude=cand[a]|cand[b]; bydist=defaultdict(list)
        for c,d in pairs:
            if (cand[c]|cand[d]) & exclude: continue
            if text[c+1] in (text[d+1],text[b+1]) or text[d+1]==text[b+1]: continue
            bydist[abs(c-a)+abs(d-b)].append((c,d))
        if bydist: valid[a,b]=bydist[min(bydist)]
    if not valid: return 'no_decoys',None
    rng=random.Random(seed+1040100)
    ab=rng.choice(sorted(valid)); cd=rng.choice(sorted(valid[ab]))
    return 'eligible',list(ab+cd)

def screening(m):
    screen=[json.loads(s) for s in (src/'screen.jsonl').read_text().splitlines()]
    with (src/'trials.tsv').open() as f: saved=list(csv.DictReader(f,delimiter='\t'))
    assert len(screen)<=6144
    rows=[]; counts=Counter(); orientation=Counter(); yr=Counter(); assign=random.Random(1040200)
    for ix,(seed,ids,tag,places) in enumerate(screen):
        assert len(rows)<1024 and seed==2710400000+ix and len(ids)==79 and ids[0]==0 and 1 not in ids
        assert all(0<=n<len(m.vocab) for n in ids)
        text=m.decode(ids); assert choose(text,seed)==(tag,places),(seed,tag)
        counts[tag]+=1
        if not places: continue
        i=len(rows)
        if i%4==0:
            block=[(True,True),(True,False),(False,True),(False,False)]; assign.shuffle(block)
        ab,cd=block[i%4]; orientation[ab,cd]+=1
        a,b,c,d=places; pos=list((a,b) if ab else (b,a))+list((c,d) if cd else (d,c))
        order=list('ABCD'); assign.shuffle(order)
        s=saved[i]
        assert int(s['seed'])==seed and [int(s['i'+z]) for z in 'ABCD']==pos and ''.join(order)==s['passOrder']
        assert [ids[p] for p in pos]==[int(s[z]) for z in 'ABCD']
        y=ids[a+1]; yr[m.vocab[y]]+=1
        assert y==ids[b+1]==int(s['y']) and ids.count(y)==int(s['ycount'])
        assert len(set([u+k for u in pos for k in (0,1)]))==8 and len(set(ids[u+1] for u in pos))==3
        rows.append((seed,ids,pos))
    assert len(rows)==1024==len(saved) and set(orientation.values())=={256}
    assert screen[-1][0]==rows[-1][0]
    log('rederived screen',len(screen),'seeds',screen[0][0],'..',screen[-1][0],counts,'selected and aligned',len(rows))
    log('allocation, pass shuffles all matched; 4-way block balance',orientation,'unique y',len(yr),yr.most_common(8))
    ages=t.tensor([[79-(i+1) for i in p] for sd,ids,p in rows],dtype=t.double)
    mis=(ages[:,:2].sort(dim=-1).values-ages[:,2:].sort(dim=-1).values).abs().mean()
    log('slots older than query min/max',int(ages[:,:2].min()),int(ages[:,:2].max()),'ages ABCD',*(f'{z:.5f}' for z in ages.mean(0)),'mean mismatch',f'{mis:.5f}','minimum separation',int((ages[:,0]-ages[:,1]).abs().min()))
    log('first seed',rows[0][0], 'ABCDy', ''.join(m.vocab[int(saved[0][z])] for z in 'ABCDy'), 'P Q',*(i+1 for i in rows[0][2][:2]))
    # Teacher forcing permits replay of every draw cheaply: stock is causal, no active dropout.
    matched=0
    for i in range(0,len(screen),32):
        items=screen[i:i+32]; x=t.tensor([row[1] for row in items]); lp=m.forward(x[:,:-1]); lp[:,:,1]=-t.inf
        probs=(lp/0.85).softmax(-1)
        for (seed,ids,_,_),dist in zip(items,probs):
            g=t.Generator().manual_seed(seed)
            draws=[int(t.multinomial(p,1,generator=g)) for p in dist]
            assert draws==ids[1:],seed
            matched+=len(draws)
    for seed,ids,_,_ in screen[:8]: assert m.generate('~',78,temperature=0.85,seed=seed)==m.decode(ids)
    assert m.generate('~',80,temperature=0.85,seed=20261227)==(src/'poem.txt').read_text()
    log('stock seeded causal draws identical',matched,'at temperature 0.85; first 8 also stock generate exact; poem seed 20261227 exact')
    return rows,saved

# The head inputs and final state are observed via a hook at the score call in the
# stock forward. Keep the attention layers unchanged. Return the unshifted-only
# pointer score to the normal softmax. Record stock scores from the same call.
def evaluate(m,rows):
    sequences=[]; cols=[]
    for seed,ids,spots in rows:
        a,b,c,d=spots
        for mapping in ((a,b,c,d),(c,d,a,b)):
            base=ids[:]; cues=[ids[j] for j in mapping]
            for dest,z in zip(spots,cues): base[dest]=z
            for switch in (False,True):
                if switch: base[a],base[b]=base[b],base[a]
                assert base[a+1]==base[b+1] and (base[a],base[b])==tuple(cues[:2][::-1] if switch else cues[:2])
                cols.append([a+1,b+1]); sequences.extend([base+[z] for z in cues])
    # Flat histories: page, arm, original/crossed. Fixed canonical cue order is
    # independent of the scrambled order recovered and checked in screening().
    x=t.tensor(sequences); col=t.tensor(cols); nh=len(cols); r=t.arange(nh)
    row=r[:,None]; slot=col; donor=r.bitwise_xor(1); w=m.W
    clean=copy(m); clean.W=w.copy(); clean.W['pointer.k']=w['pointer.k'].clone(); clean.W['pointer.k'][:64].zero_()
    obs={}; cache={}; probe=copy(m)
    def spy(h,name,index):
        if name.endswith('heads.0'):
            obs[name.split('.')[1]]=h[::4].clone()
        if name!='pointer': return m._scores(h,name,index)
        hist=h.reshape(nh,4,80,-1)
        check('future independence',hist[:,:,:-1]-hist[:,0:1,:-1])
        obs['query']=hist[:,:,-1].clone(); obs['hist']=h[::4].clone()
        obs['stock']=m._scores(h,name,index)[:,-1].reshape(nh,4,80).clone()
        return clean._scores(h,name,index)
    probe._scores=spy
    probe.forward(x,cache=cache)
    def slots(scores): return scores.gather(2,col[:,None,:].expand(nh,4,2))
    def gap(scores): return scores[...,0]-scores[...,1]
    # Log-ratio from original forward with first half of pointer.k physically zero.
    stock=gap(slots(obs['stock']))
    off=gap(slots(cache['copy'][:,-1].reshape(nh,4,80)).log())
    if rows[0][0]==2710400000:
        ck={}; m.forward(x,cache=ck)
        check('stock log ratios on first batch',stock-gap(slots(ck['copy'][:,-1].reshape(nh,4,80)).log()))
    bias=w['position.2'][79,col][:,None,:]
    q=obs['query']@w['pointer.q'].T/math.sqrt(m.c['width'])
    ykey=obs['hist'][row,slot]@w['pointer.k'][64:].T
    shifted=obs['hist'][row,slot-1]@w['pointer.k'][:64].T
    def score(key): return q[...,64:]@key.transpose(1,2)+bias
    off_pair=score(ykey); swapped_pair=score(ykey[donor]); swapped=gap(swapped_pair)
    check('zero-shift log ratios vs hand scores',off-gap(off_pair))
    check('full per-slot scores',slots(obs['stock'])-(off_pair+q[...,:64]@shifted.transpose(1,2)))
    def norm(v): return v*t.rsqrt(t.mean(v.square(),dim=-1,keepdim=True)+1.e-6)
    emb=m.embed[x[::4][row,slot]]
    static=gap(score(norm(emb)@w['pointer.k'][64:].T))
    check('bare-key recency only',static-gap(bias))
    # Explicit margin matrix [query history, key history] with both roles in parallel.
    def contrast(arr):
        return (arr[:,::2]-arr[:,1::2])*0.5
    def cross(arr): return (arr[::2]-arr[1::2])*0.5
    m00,m11=contrast(off)[0::2],contrast(off)[1::2]
    m10,m01=contrast(swapped)[1::2],contrast(swapped)[0::2]
    K=((m00-m01)+(m10-m11))/4; R=((m00-m10)+(m01-m11))/4
    check('K+R',K+R-cross(contrast(off)))
    isolated=(off_pair-swapped_pair)*t.tensor([1.,-1.])
    by_age=t.gather(isolated,2,col.argsort(1)[:,None,:].expand(nh,4,2))
    split=cross(contrast(by_age))/2
    check('earlier plus later',split.sum(2)-K)
    # Head interventions. Build one alternate for each slot independently, changing
    # the single value at its predecessor before applying attention and O.
    writes=[]; messages=[]
    for layer in '01':
        h=obs[layer]
        for hd in '01':
            lab='layers.'+layer+'.heads.'+hd
            att=cache[lab][::4][row,slot]; val=h@w[lab+'.v'].T
            writes.append((att@val)@w[lab+'.o'].T)
            only=[]
            for s in range(2):
                vv=val.clone(); prev=col[:,s]-1; vv[r,prev]=val[donor,prev]
                only.append((att[:,s:s+1]@vv).squeeze(1)@w[lab+'.o'].T)
            messages.append(t.stack(only,dim=1))
    def patched(work):
        xt=emb
        for l in (0,1):
            u=xt+work[2*l]+work[2*l+1]
            hidden=t.clamp_min(norm(u)@w[f'layers.{l}.first'].T,0)
            xt=u+hidden@w[f'layers.{l}.second'].T
        return norm(xt)@w['pointer.k'][64:].T
    def effect(key):
        # Half the directed change, averaged with orientation reversal for the other page.
        return cross(contrast(gap(off_pair-score(key))))/2
    pieces={}; values=[]
    for mask in range(16):
        key=patched([v[donor] if mask&(1<<j) else v for j,v in enumerate(writes)])
        if mask==0: check('empty patch keys',key-ykey)
        if mask==15: check('full patch keys',key-ykey[donor])
        pieces[mask]=effect(key)
    check('full patch transfer',pieces[15]-K); check('empty patch transfer',pieces[0])
    alloc=[]
    for j in range(4):
        patch=writes.copy(); patch[j]=messages[j]; values.append(effect(patched(patch)))
        # Marginal over subsets, inverse size-class frequency rather than permutation loop.
        alloc.append(sum((pieces[mask|(1<<j)]-pieces[mask])/(4*math.comb(3,mask.bit_count()))
                         for mask in range(16) if not mask&(1<<j)))
    check('Shapley sum',sum(alloc)-K)
    res={}; n=len(rows)
    for arm_id,arm in enumerate(('natural','traded')):
        for label,dvec in [('off',off),('stock',stock),('static',static),('swapped',swapped)]:
            z=dvec.reshape(n,2,2,4)[:,arm_id]
            for hist in (0,1):
                for k,cue in enumerate('ABCD'): res[f'{arm}.{label}.h{hist}.d{cue}']=z[:,hist,k]
        for label,vecs in [('K',[K]),('R',[R]),('split',split.unbind(2)),('transfer',list(pieces.values())),('phi',alloc),('value',values)]:
            for bit,vec in enumerate(vecs):
                for k,role in enumerate(('real','sham')): res[f'{arm}.{role}.{label}.{bit}']=vec.reshape(n,2,2)[:,arm_id,k]
    return res

@t.inference_mode()
def run():
    logfile.write_text(''); log(now(),'D104-v verifier registration',digest(Path('PREREG.md')),'replay.py',digest(Path('replay.py')))
    pins={p:digest(p) for p in [weights,Path('PREREG.md'),Path('replay.py'),*src.glob('*')] if p.is_file()}
    log('before weights',pins[weights]); receipts()
    try: m=load(threads=1)
    except Exception as e: log('blocked:',repr(e)); raise
    log(t.__version__,m.embed.device,m.embed.dtype,'threads',t.get_num_threads(),'nice',os.nice(0))
    assert t.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==t.float64 and os.nice(0)>=15
    assert (m.c['width'],m.c['vocab'],m.c['layers'],m.c['heads'])==(128,384,2,2)
    rows,saved=screening(m); parts=defaultdict(list)
    for ix in range(0,len(rows),8):
        batch=evaluate(m,rows[ix:ix+8]);
        for key,data in batch.items(): parts[key].append(data)
        if ix%128==0: print('finished batch at',ix,flush=True)
    computed={k:t.cat(v) for k,v in parts.items()}
    expected=set(saved[0])-{'seed','iA','iB','iC','iD','A','B','C','D','y','ycount','passOrder'}
    assert expected==set(computed)
    worst=(0.,None)
    for k,z in computed.items():
        old=t.tensor([float(a[k]) for a in saved],dtype=t.double); delta=z-old
        check('trial column '+k.split('.')[1],delta)
        if delta.abs().max().item()>worst[0]: worst=(delta.abs().max().item(),k)
    for label,e in sorted(err.items()): log('max absolute error',label,f'{e:.12g}')
    log('full independent rederivation',len(rows),'pages',len(rows)*16,'forced endings; stock log oracle subset',8*16,'all off oracle; trial fields',len(computed),'numeric cells',len(computed)*len(rows),'worst',*worst)
    # Write only verifier scalars, with rederived raw arms for independent statistics.
    target=Path('replayed.tsv')
    with target.open('w') as f:
        wr=csv.writer(f,delimiter='\t',lineterminator='\n'); wr.writerow(['seed','two_y','A_older',*computed])
        for (seed,ids,pos),vals in zip(rows,t.stack(list(computed.values()),dim=-1).tolist()):
            wr.writerow([seed,int(ids.count(ids[pos[0]+1])==2),int(pos[0]<pos[1]),*vals])
    log('replayed.tsv sha256',digest(target))
    assert all(digest(p)==s for p,s in pins.items())
    log('after weights',digest(weights),'all pins stable; independent trial replay PASS',now(),'seconds',round(time.monotonic()-start,2))
if __name__=='__main__': run()
