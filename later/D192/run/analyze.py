"""D192. From this directory: dispatcher/dpy analyze.py
No training or weight writes. output.txt, frames.tsv, frame_scores.tsv and poem.txt are local.
"""
import sys
sys.dont_write_bytecode = True
import csv, gzip, hashlib, itertools as it, json, math, random, re, time
from pathlib import Path
from collections import defaultdict
import torch as t
sys.path.insert(0, str(Path.cwd().parents[1] / 'tools'))
from common import load, WDIR, ROOT

t.set_grad_enabled(False)
t.set_default_dtype(t.float64)
START=time.monotonic()
R=320
BATCH=8
NBOOT=5000
CUES='我你愛的來是月花'
LEX=Path('../20261227-burn-D122/lexicon.tsv')
SOURCE=Path('../20261225-burn-D77/pages.jsonl.gz')
WEIGHT=Path(WDIR)/'model.safetensors'
EXPECTED={WEIGHT:'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
          Path(WDIR)/'config.json':'36905e2a909714a867c95c0b68c1d2563d7e7048c81532bddb2acd359bc80092',
          Path(ROOT)/'daughter.py':'f1afeb0d0acbd0552134c7456c0be9619642d320530636df6fdfe314b4d35dfb',
          Path('PREREG.md'):'cd50e87a1c5c845941aabc29e444c63f0c14aa51ffbc50f70e9dc8cb4f76a20c',
          LEX:'ca812bed74f03a36915636b733bc9c205f48732b386c9829697d707578ec7eb4',
          SOURCE:'d67f9ca3477ea9e719fdc9d0deb4d82d7556dbec20e192eedf181ad99125722c',
          Path('analyze.py'):None}
NAMES=('dot','hanSigns','hanWords')
ORDERS=('older.NS','older.SN','newer.NS','newer.SN')
COLS=('g','delay','follow','dist','share','cover','joint','wins')
SCALE=math.sqrt(128)
H='layers.1.heads.1'
CHECKS=defaultdict(float); COUNTS=defaultdict(int)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def line(*args): print(*args,file=out,flush=True)
def status(*args):
    msg=' '.join(map(str,args))+f' elapsed_s={time.monotonic()-START:.1f}'
    line(msg); print(msg,flush=True)
def identity(where):
    hashes=[]
    for p,expected in EXPECTED.items():
        got=sha(p); hashes.append(got); line(where,p.name,'sha256',got)
        assert expected is None or got==expected,(p,got)
    return hashes

def check(label,x,y=0.):
    e=float((x-y).abs().max()); assert e<1e-10,(label,e)
    CHECKS[label]=max(CHECKS[label],e); COUNTS[label]+=1

def encode(texts):
    assert all(len(s)==42 for s in texts)
    x=t.tensor([model.encode(s) for s in texts]); assert not (x==1).any()
    return x

def norm(x): return x/(x.square().mean(-1,keepdim=True)+1e-6).sqrt()
def linear(x,w): return x @ W[w].T
def shift(k):
    y=k.clone(); y[:,0,:64]=0; y[:,1:,:64]=k[:,:-1,:64]; return y

def mlp(x,i):
    h=linear(norm(x),f'layers.{i}.first').relu()
    return x+linear(h,f'layers.{i}.second')

def trace(ids,verify=False):
    # Score just the final row, keeping only the five necessary states for patches.
    b,T=ids.shape; assert T==42
    x=model.embed[ids]
    for layer in (0,1):
        v=norm(x); writes=[]
        for head in (0,1):
            p=f'layers.{layer}.heads.{head}'
            q=linear(v,p+'.q'); k=shift(linear(v,p+'.k'))
            att=((q @ k.transpose(1,2))/SCALE+W[f'position.{head}'][:T,:T]).masked_fill(FUTURE,-t.inf).softmax(2)
            writes.append(linear(att @ linear(v,p+'.v'),p+'.o'))
        if layer==0: x=mlp(x+(writes[0]+writes[1]),0)
    # Two readouts: stock and L1H1 write removed before the last MLP on both paths.
    rows=[]; values=[]
    for j,net in enumerate((model,mute)):
        y=norm(mlp(x+(writes[0]+writes[1] if not j else writes[0]),1))
        q=linear(y[:,-1],'pointer.q'); k=shift(linear(y,'pointer.k'))
        content=(q[:,None,:] @ k.transpose(1,2))[:,0]/SCALE
        score=content+DIST
        z=y[:,-1] @ model.unembed.T+W['bias'][T-1]
        soft=t.cat([z,score],dim=1).softmax(1); copied=soft[:,384:]
        gap=score[:,28]-score[:,35]
        halves=(q*(k[:,28]-k[:,35])).reshape(b,2,64).sum(2)/SCALE
        d=(DIST[28]-DIST[35]).expand(b)
        check('D+F+P',gap,halves.sum(1)+d)
        check('conditional_log_odds',gap,copied[:,28].log()-copied[:,35].log())
        joint=copied[:,28]+copied[:,35]
        check('share',gap.sigmoid(),copied[:,28]/joint)
        if verify:
            cache={}; lp=net.forward(ids,cache)[:,-1]
            p=soft[:,:384].scatter_add(1,ids,copied)
            ref=cache['copy'][:,-1]; tag=('stock','noL1H1')[j]
            check(tag+'_logp',p.log(),lp); check(tag+'_copy',copied,ref)
            check(tag+'_gap',gap,ref[:,28].log()-ref[:,35].log())
            check(tag+'_future',cache['copy'].triu(1)); COUNTS[tag+'_pages']+=b
        rows.append(y[:,[27,34,28,35,41]])
        values.append(t.stack((gap,halves[:,0],halves[:,1],d,gap.sigmoid(),joint/copied.sum(1),joint,(gap>0).double()+.5*(gap==0).double()),1))
    COUNTS['traced']+=b
    return t.stack(values,1),t.stack(rows,1)

def trace_list(texts,verify=False):
    packets=[trace(part,verify) for part in encode(texts).split(64)]
    return tuple(t.cat(x) for x in zip(*packets))

def bridge():
    with LEX.open() as h: lex=list(csv.DictReader(h,delimiter='\t'))
    assert len(lex)==256
    pages=[]
    for r in lex:
        cd=[r['C'],r['D']]; assert cd[0][-1]!=cd[1][-1]
        for signs,f,stem,last in it.product(('\n~','~\n'),range(2),range(2),range(2)):
            text='~'+r['pad']+r['inactive1']+r['inactive2']
            # 0 = matching older; 1 = matching newer, for each block independently.
            for slot in range(2): text+=cd[f^stem^slot][:4]+cd[f^last^slot][-1]+'。'+signs[slot]
            text+=cd[f]+'。'; pages.append(text)
    data,_=trace_list(pages,True)
    d=data.view(len(lex),2,2,2,2,2,len(COLS)).mean((1,2))
    line('D122 bridge: lexicon frames',len(lex),'pages',len(pages),'signs NS/SN, final C/D. Older minus newer match; split = stem vs last.')
    for j,tag in enumerate(('stock','noL1H1')):
        for col in (4,0):
            v=d[:,:,:,j,col]; full=v[:,0,0]-v[:,1,1]; cross=v[:,0,1]-v[:,1,0]
            stem=(full+cross)/2; last=(full-cross)/2
            line(f'bridge {tag} {COLS[col]} full={full.mean():+.5f} split={cross.mean():+.5f} stem={stem.mean():+.5f} last={last.mean():+.5f}')
            if col==4: assert f'{full.mean():+.5f}'==('+0.08684','+0.08614')[j]
    status('D122 crossed anchors 2/2 PASS')

def build_frames():
    stock=[]; rng=random.Random(19227)
    with gzip.open(SOURCE,'rt') as fp:
        for r in map(json.loads,fp):
            if r['arm']=='stock':
                assert r['seed']==7700000+len(stock) and len(r['text'])==81
                stock.append(r['text'])
            if len(stock)==R*4: break
    assert len(stock)==R*4
    for j,page in enumerate(stock[:4]): assert model.generate('~',80,temperature=.85,seed=7700000+j)==page
    status('D77 stock seed replay 4/4 PASS, 80 draws at 0.85')
    frames=[]; fallback=defaultdict(int)
    def han(s): return ''.join(re.findall('[一-鿿]',s))
    vocab=han(''.join(model.vocab))
    for i in range(R):
        bank=stock[4*i:4*i+4]; text=''.join(map(han,bank)); cue=CUES[i%len(CUES)]
        banned={cue}; strings=[]
        for label,runs in [('intact',[seq for s in bank for seq in re.findall('[一-鿿]+',s)]),('stripped',list(map(han,bank)))]:
            if len(strings)==3: break
            pool=[s[j:j+5] for s in runs for j in range(len(s)-4) if len(set(s[j:j+5]))==5 and cue not in s[j:j+5]]
            rng.shuffle(pool)
            for word in pool:
                if banned.isdisjoint(word):
                    strings.append((word,label)); banned.update(word); fallback[label]+=1
                    if len(strings)==3: break
        while len(strings)<3:
            alphabet=sorted(set(text)-banned); label='draw'
            if len(alphabet)<5: alphabet=sorted(set(vocab)-banned); label='vocab'
            word=''.join(rng.sample(alphabet,5)); strings.append((word,label)); banned.update(word); fallback[label]+=1
        rng.shuffle(strings); (a,b,c),kinds=zip(*strings)
        pool=sorted(set(text)-banned)
        if len(pool)<2: pool=sorted(set(vocab)-banned); fallback['extraFollower']+=1
        followers=''.join(rng.sample(pool,2)); banned.update(followers)
        rem=[ch for ch in text if ch not in banned]
        if len(rem)<21:
            fallback['fillerReplacement']+=1
            pad=''.join(rng.choices(rem or sorted(set(vocab)-banned),k=21))
        else: pad=''.join(rng.sample(rem,21))
        assert len(set(a+b+c+cue+followers))==18 and banned.isdisjoint(pad)
        frames.append((i,7700000+4*i,a,b,c,pad,cue,followers,','.join(kinds)))
    with open('frames.tsv','w') as fp:
        w=csv.writer(fp,delimiter='\t',lineterminator='\n'); w.writerow('frame firstSeed A B C pad hanCue hanFollowers leadSources'.split()); w.writerows(frames)
    line('D192 EIM-1, 5 Han before each cue; 4-Han stem x 1-Han last; 2 signs; 3 cues per 42 character page; copy slots 28,35; lag 13,6. Frame counts:',len(frames),'seeds',frames[0][1],'to',frames[-1][1]+3)
    line('D77 sources by phrase',[ (lab,fallback[lab]) for lab in ('intact','stripped','draw','vocab','extraFollower','fillerReplacement')])
    line('frames.tsv sha256',sha('frames.tsv'),'cue cycle',CUES,'frames per cue',R//len(CUES))
    return frames

# Templates are pairs of length-five tuples indexing the ten unique characters of A+B.
AB=(tuple(range(5)),tuple(range(5,10)))
CORE=[x[:4]+y[4:] for x,y in it.product(AB,repeat=2)]

def make_design(mode):
    pairs=list(it.product(CORE,repeat=2)); contrasts={}
    def register(name,groups):
        cells=[]
        for pair in groups:
            for t0,f0 in it.product(pair,repeat=2):
                if (t0,f0) not in pairs: pairs.append((t0,f0))
                cells.append(pairs.index((t0,f0)))
        contrasts[name]=cells
    if mode=='dot':
        for dist in range(1,6):
            j=5-dist
            register('site'+str(dist),[(x,x[:j]+(y[j],)+x[j+1:]) for x,y in [AB,AB[::-1]]])
    for n in ((4,3,2) if mode=='dot' else (4,)):
        register('reverse'+str(n),[(x,x[:n][::-1]+x[n:]) for x in AB])
    assert len(pairs)==(58 if mode=='dot' else 22)
    return pairs,contrasts

def build_pages(frames,pairs,mode):
    texts=[]
    for j,(u,v) in enumerate(pairs):
        for swap,flip in it.product(range(2),repeat=2):
            for _,_,a,b,c,pad,han,followers,_ in frames:
                test=''.join((a+b)[i] for i in u); final=''.join((a+b)[i] for i in v)
                if j<16:
                    same=(j//4)^(j%4)
                    assert len(set(test)&set(final))==5-4*bool(same&2)-bool(same&1)
                assert set(c).isdisjoint(test+final) and len(set(test))==len(set(final))==5
                cue='。' if mode=='dot' else han
                signs=followers if mode=='hanWords' else '\n~'
                if flip: signs=signs[::-1]
                xy=(c,test) if swap else (test,c)
                s='~'+pad+xy[0]+cue+signs[0]+xy[1]+cue+signs[1]+final+cue
                assert s.count(cue)==3 and s[27::7]==cue*3 and s[28:36:7]==signs
                assert s[22+7*swap:27+7*swap]==test and s[36:41]==final
                texts.append(s)
    return texts

def aligned(v,rows):
    # [template, order, frame, version, ...]. Old - new becomes T - C.
    x=v.clone(); y=rows.clone()
    x[:,2:,...,:4]*=-1
    for col in (4,7): x[:,2:,...,col]=1-x[:,2:,...,col]
    y[:,2:]=rows[:,2:,...,[1,0,3,2,4],:]
    return x,y

def score_components(states):
    # states [...,5,128]: earlier T cue, C cue, T follower, C follower, current cue.
    q=linear(states[...,4,:],'pointer.q')
    key=linear(states[...,:4,:],'pointer.k')
    return q,key

def terms(q,key):
    d=q[...,:64].unsqueeze(-2); f=q[...,64:].unsqueeze(-2)
    left=(d*key[...,:2,:64]).sum(-1)/SCALE; right=(f*key[...,2:,64:]).sum(-1)/SCALE
    return t.stack([left[...,0],-left[...,1],right[...,0],-right[...,1]],-1)

def intervention(values,rows,verify):
    # Shape in first two dims H=(test stem,last), F=(final stem,last).
    y=rows[:16].unflatten(0,(4,4)); z=values[:16].unflatten(0,(4,4))
    idx=t.arange(4); opp=idx^2
    check('no_future_on_keys',y[:,:1,...,:4,:],y[...,:4,:])
    pos=z[idx,idx,...,3]; neg=z[opp,idx,...,3]; check('distance_match',pos,neg)
    plus=y[idx,idx]; minus=y[opp,idx]
    check('earlier_foil_constant',plus[:,2:,...,[1,3],:],minus[:,2:,...,[1,3],:])
    qp,kp=score_components(plus); qm,km=score_components(minus)
    pp=terms(qp,kp); pm=terms(qp,km); mp=terms(qm,kp); mm=terms(qm,km)
    check('restored_all',pp.sum(-1)+pos,z[idx,idx,...,0]); check('none',mm.sum(-1)+pos,z[opp,idx,...,0])
    before=mp-mm; after=pp-pm
    stats={}
    for suffix,key_gain,q_gain in [('fromMinus',before,(pm-mm).sum(-1)),('toPlus',after,(pp-mp).sum(-1)),('sym',(before+after)/2,((pm-mm)+(pp-mp)).sum(-1)/2)]:
        stats[suffix+'_T']=key_gain[...,0]; stats[suffix+'_C']=key_gain[...,1]
        stats[suffix+'_cues']=key_gain[...,:2].sum(-1); stats[suffix+'_signs']=key_gain[...,2:].sum(-1)
        stats[suffix+'_Qhistory']=q_gain
    stats['recovered']=(pp-mm).sum(-1)
    stats['majority']=stats['sym_cues']-.5*stats['recovered']
    check('symmetric_split',stats['sym_cues']+stats['sym_signs']+stats['sym_Qhistory'],stats['recovered'])
    check('split_alternate_path',stats['fromMinus_cues']+stats['fromMinus_signs']+stats['toPlus_Qhistory'],stats['recovered'])
    if verify:
        # Directly project a full hybrid cue/follower state array; no score differences inserted.
        def direct(hybrid):
            kk=linear(hybrid[...,:4,:],'pointer.k'); qq=linear(hybrid[...,4,:],'pointer.q')
            two=t.cat((kk[...,:2,:64],kk[...,2:,64:]),-1)
            g=(qq.unsqueeze(-2) @ two.transpose(-1,-2)).squeeze(-2)/SCALE
            return g[...,0]-g[...,1]+pos
        for name,selector in [('T',[0]),('C',[1]),('cues',[0,1]),('signs',[2,3]),('Qhistory',[4]),('all',[0,1,2,3,4]),('identity',[])]:
            for tag,start,end,sgn in [('fromMinus',minus,plus,1),('toPlus',plus,minus,-1)]:
                h=start.clone(); h[...,selector,:]=end[...,selector,:]
                got=sgn*(direct(h)-direct(start))
                want=stats['recovered'] if name=='all' else (0 if not selector else stats[tag+'_'+name])
                check('hybrid_'+name,got,want)
    # Compare H=F with H!=F using original labels after crossing donor states.
    for name,hflip,fflip,kflip in [('base',0,0,0),('otherCues',0,0,1),('otherFinalQ',0,1,0),('both',0,1,1),('sameFinalOtherHistoryQ',1,0,0)]:
        def hybrid(h):
            donor=y[h^(2*hflip),idx^(2*fflip)]
            original=y[h,idx]; swapped=y[h^(2*kflip),idx]
            key=t.cat((swapped[...,:2,:],original[...,2:4,:]),dim=-2)
            q=linear(donor[...,4,:],'pointer.q'); k=linear(key,'pointer.k')
            return terms(q,k).sum(-1)+pos
        stats['remain_'+name]=hybrid(idx)-hybrid(opp)
    check('no_op',stats['remain_base'],stats['recovered'])
    check('Q_final_flip_by_construction',stats['remain_otherFinalQ'].mean(0),-stats['recovered'].mean(0))
    # Marginalize final wording and the four order/signal cells. Keep frame and version.
    return {k:x.mean((0,1)) for k,x in stats.items()}

def panel(frames,mode):
    pairs,contrasts=make_design(mode); all_values=[]; all_stats=defaultdict(list); n=len(pairs)
    line('\nPANEL',mode,'T/F templates',n,'x orders',4,'x frames',len(frames),'prefixes',n*4*len(frames))
    for i in range(0,len(frames),BATCH):
        batch=frames[i:i+BATCH]; b=len(batch)
        texts=build_pages(batch,pairs,mode)
        if i==0:
            for j in (0,1,2,3): line('T=A, final varies',mode,'frame=0',texts[j*4*b].replace('\n','⏎'))
        scores,rows=trace_list(texts,i==0)
        v,y=aligned(scores.view(n,4,b,2,len(COLS)),rows.view(n,4,b,2,5,128))
        for key,x in intervention(v,y,i==0).items(): all_stats[key].append(x)
        all_values.append(v.permute(2,0,1,3,4).contiguous())
        if (i+b)%80==0: status(mode,'frames',i+b)
    values=t.cat(all_values); patches={k:t.cat(x) for k,x in all_stats.items()}
    assert values.shape==(R,n,4,2,len(COLS)) and values.isfinite().all()
    return values,patches,contrasts

def sample_weights(n,rounds,seed):
    gen=t.Generator().manual_seed(seed)
    index=t.randint(n,(rounds,n),generator=gen)
    return t.zeros(rounds,n).scatter_add_(1,index,t.ones(rounds,n))/n

def intervals(data,weights):
    x=t.stack(list(data.values()),1); assert x.ndim==2 and x.isfinite().all()
    vals=weights @ x
    rows=t.cat([x.mean(0,keepdim=True),t.quantile(vals,t.tensor([.025,.975,.005,.995]),0),x.std(0,keepdim=True)],0).T
    return dict(zip(data,rows.tolist()))

def formatted(a):
    m,l,h,lo,hi,sd=a
    return f'{m:+.6f}   95% [{l:+.6f}, {h:+.6f}]   99% [{lo:+.6f}, {hi:+.6f}]   SD={sd:.6f}'

def four_cells(x):
    # x [frame,template,...] -> pooled cells indexed by identity of E and L.
    j=t.arange(4)
    return {key:x[:,4*(j^flip)+j].mean(1) for key,flip in [('none',3),('last',2),('stem',1),('all',0)]}

def effects(c):
    return {'B':c['all']-c['last'],'L':c['last']-c['none'],'E':c['stem']-c['none'],
            'lastMinusStem':c['last']-c['stem'],'allMinusNone':c['all']-c['none'],
            'interaction':c['all']-c['last']-c['stem']+c['none']}

def report(mode,result,weights):
    values,patches,contrasts=result
    summaries={}
    for j,tag in enumerate(('stock','noL1H1')):
        v=values[:,:,:,j]; pooled=v.mean(2)
        line('\n',mode,tag,'T vs C; bars for copy routing only. D=delay, F=follower, P=position; cover=(two slots | any copy); joint=(two slots in joint softmax)')
        line('cell/contrast',' '.join(COLS))
        cells=four_cells(pooled); eff=effects(cells)
        stats={}
        for k,x in (cells|eff).items():
            line(k,' '.join(f'{s:+.6f}' for s in x.mean(0).tolist()))
            stats[k]=x[:,0]
            if k in ('none','last','stem','all','B','L','allMinusNone'):
                for dim in (1,2,4,5,6,7): stats[k+'_'+COLS[dim]]=x[:,dim]
        for k,x in eff.items(): check('distance_control',x[:,3])
        for label,idxs in contrasts.items():
            # Base A and base B; within base, both variants are used in both roles.
            g=pooled[:,idxs,0].reshape(R,2,2,2)
            agree=.5*(g[:,:,0,0]+g[:,:,1,1]); disagree=.5*(g[:,:,0,1]+g[:,:,1,0])
            stats[label]=(agree-disagree).mean(1)
            stats[label+'_aligned']=agree.mean(1); stats[label+'_crossed']=disagree.mean(1)
        byorder=effects(four_cells(v[...,0]))
        for k in ('B','L','E','allMinusNone'):
            for idx,name in enumerate(ORDERS): stats[k+'_'+name]=byorder[k][:,idx]
        for label,x in patches.items(): stats['patch_'+label]=x[:,j]
        check('bridge_B',stats['B'],stats['patch_recovered'])
        stats['B_minus_reverse4']=stats['B']-stats['reverse4']
        if j==1: stats['B_stock_minus_off']=summaries['stock'][0]['B']-stats['B']
        bounds=intervals(stats,weights)
        line('Frame means and paired percentile intervals (nats unless noted); whole frame is sampling unit')
        for k,a in bounds.items(): line(mode,tag,k,formatted(a))
        if tag=='stock':
            line(mode,'Cue blocks: descriptive means only. For dot this is the assigned transfer cue, not present on the dot pages.')
            for ci,cue in enumerate(CUES):
                line('block',mode,cue,' '.join(f'{k}={stats[k][ci::len(CUES)].mean():+.6f}' for k in ('B','L','E','reverse4','all_cover','all_joint')))
        summaries[tag]=stats,bounds
    return summaries

def controls(result,stats):
    v=result[0][:,:16,:,:,3]  # position alone
    i=t.arange(16); diff=(i%4)^(i//4)
    bonus=(diff&1==0).double()*.2; exact=(diff==0).double()*.02
    for name,adjust,expect in [('distance',bonus*0,0.),('last_only',bonus,0.),('last_plus_extra',bonus+exact,.02)]:
        x=v+adjust[None,:,None,None]; e=effects(four_cells(x))
        check('inject_'+name+'_B',e['B'],expect); check('inject_'+name+'_L',e['L'],.0 if name=='distance' else .2)
        line(f'control {name} L={e["L"].mean():+.6f} B={e["B"].mean():+.6f}')
    gen=t.Generator().manual_seed(19229); s=2*t.randint(2,(NBOOT,R),generator=gen)-1
    vals=s.double()@stats['B']/R
    q=t.quantile(vals,t.tensor([.005,.995])); gt=int((vals>=stats['B'].mean()).sum())
    line(f'dot B random sign check, {NBOOT} relabelings, central 99% [{q[0]:+.6f}, {q[1]:+.6f}], at least actual={gt}, plus-one upper-tail fraction={(gt+1)/(NBOOT+1):.6f}')

def verdict(reports):
    line('\nDECISION using 99% interval lower bounds. Positive means gain to target. Natural logs.')
    dot=reports['dot']['stock'][1]
    def yes(k,kind='dot'): return reports[kind]['stock'][1][k][3]>0
    votes=[yes('L') and yes('lastMinusStem'),yes('B'),yes('reverse4'),yes('B') and yes('patch_majority'),all(yes('B',mode) for mode in NAMES)]
    for i,(msg,ok) in enumerate(zip(('last_dominance','more_than_last','order','earlier_cues_majority','Han_transfer'),votes),1):
        line('vote',i,msg,'PASS' if ok else 'MISS')
    label='SUPPORTED' if all(votes) else ('REFUTED' if not any(votes) else 'PARTIALLY SUPPORTED')
    line('D192',label,f'{sum(votes)}/5')
    line('dot B below +0.02 upper bound?',dot['B'][4]<.02,'positive single-site lags (Han before dot)',[i for i in range(1,6) if yes('site'+str(i))])
    line('dot B observed 99% half-width',f"{(dot['B'][4]-dot['B'][3])/2:.6f}")
    for label in ('B','L','E','allMinusNone','reverse4','reverse3','reverse2','site1','site2','site3','site4','site5'):
        line('odds ratio exp(mean gap change)',label,f'{math.exp(dot[label][0]):.6f}')
    for tag in ('stock','noL1H1'):
        x=reports['dot'][tag][0]
        line(tag,'dot B frame positive',int((x['B']>0).sum()),'of',R,'stem-only positive',int((x['E']>0).sum()),'of',R)
    for mode in NAMES:
        x=reports[mode]['stock'][0]
        line('transfer diagnostic',mode,'positive B block means',sum(float(x['B'][i::len(CUES)].mean())>0 for i in range(len(CUES))),'of',len(CUES))

def main():
    global model,mute,W,FUTURE,DIST
    line('D192 | Daughter EIM-1 | preregistered synthetic pointer challenge, 2026-12-27')
    h=identity('start')
    model=load(threads=1); mute=load(threads=1); mute.W[H+'.o'].zero_(); W=model.W
    assert model.embed.device.type=='cpu' and model.embed.dtype==t.float64 and t.get_num_threads()==1
    assert W[H+'.o'].abs().max()>0
    FUTURE=t.ones(42,42,dtype=t.bool).triu(1); DIST=W['position.2'][41,:42]
    line('CPU threads',t.get_num_threads(),'torch',t.__version__,model.embed.dtype,'L1H1 off by zeroing only its O on a separate in-memory instance for stock validation')
    bridge(); frames=build_frames()
    weights=sample_weights(R,NBOOT,1922026); line('Bootstrap',NBOOT,'draws; seed 1922026; 95% and 99% intervals; 99% for decisions')
    reports={}
    for mode in NAMES:
        res=panel(frames,mode); reports[mode]=report(mode,res,weights)
        if mode=='dot': controls(res,reports[mode]['stock'][0])
        del res
    merged={name+'.'+ver+'.'+key:x for name,arms in reports.items() for ver,(stats,_) in arms.items() for key,x in stats.items()}
    with open('frame_scores.tsv','w') as fp:
        w=csv.writer(fp,delimiter='\t',lineterminator='\n'); w.writerow(['frame',*merged])
        for i,row in enumerate(t.stack(list(merged.values()),1).tolist()): w.writerow([i,*row])
    line('frame_scores.tsv',len(merged),'statistics per frame sha256',sha('frame_scores.tsv'))
    verdict(reports)
    ritual=model.generate('~',80,temperature=.85,seed=20261227)
    Path('poem.txt').write_text(ritual+'\n')
    line('poem.txt: ritual stock seed 20261227 sha256',sha('poem.txt'))
    for key in sorted(CHECKS): line('check',key,'PASS',COUNTS[key],'calls, worst',f'{CHECKS[key]:.3e}')
    line('traced',COUNTS['traced'],'stock_API_pages',COUNTS['stock_pages'],'noL1H1_API_pages',COUNTS['noL1H1_pages'],'worst check',f'{max(CHECKS.values()):.3e}')
    assert identity('end')==h
    status('GATES PASS hashes unchanged; D192 completed.')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8') as out, t.inference_mode(): main()
