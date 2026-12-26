"""D78 preregistered analyses, applied to the signed intervention sums.
No model calls. The only inputs to report() are the saved measurements.
"""
from collections import Counter
from pathlib import Path
import csv, hashlib, math, torch

F=torch.float64
H,V=128,384
G=lambda seed: torch.Generator().manual_seed(seed)
RCLASS=['silent','detector','undersampled','context','multi','broad']
WCLASS=['inert','single','few','broad']
W=lambda i:WCLASS[int(i)]
gauss=slice(1,21); borrow=slice(21,29)
cols={'own':slice(0,1),'Gaussian':gauss,'borrowed':borrow}
def rate(x): return float(x.double().mean()) if x.numel() else float('nan')
def pct(v): return f'{100*float(v):.1f}%'
def frac(x): return f'{int(x.sum())}/{x.numel()} ({pct(rate(x))})'
def rat(a,b): return f'{a}/{b} ({pct(a/b)})' if b else '0/0 (NA)'
def counts(x): return ' '.join(f'{k}={x.count(k)}' for k in RCLASS)
def wc(c): return ' '.join(f'{k}={int((c==i).sum())}' for i,k in enumerate(WCLASS))
def vline(x): return ' '.join(str(v) for v in x)
def mask(seq,s): return torch.tensor([a==s for a in seq])
def showfloat(x): return f'{float(x):.9g}' if math.isfinite(float(x)) else 'NA'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def table(filename,header,rows,expected):
    with open(filename,'w',encoding='utf8',newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n',quoting=csv.QUOTE_NONE)
        w.writerow(header); n=0
        for row in rows:
            assert len(row)==len(header),(filename,len(row),len(header))
            w.writerow(row); n+=1
    assert n==expected
    print(f'{filename}: {n} rows x {len(header)} columns, sha256 {sha(filename)}')

def read(A,c,mx=None):
    # One row per hidden unit, columns represent the vocabulary where applicable.
    n,h=A.shape
    count=torch.bincount(c,minlength=V); nlev=int((count>0).sum())
    maximum=A.amax(0); thr=0.10*(mx if mx is not None else maximum)
    k=torch.zeros(V,h,dtype=F).index_add_(0,c,(A>thr).to(F)); fires=k.sum(0)
    sums=torch.zeros_like(k).index_add_(0,c,A); avg=sums/count.clamp_min(1)[:,None]
    top=k.argmax(0); topn=k.amax(0); rec=topn/count[top].clamp_min(1)
    prop=topn/fires.clamp_min(1); pref=avg.masked_fill(count[:,None]<5,-1).argmax(0)
    k90=(k.sort(0,descending=True).values.cumsum(0)<.9*fires-1.e-9).sum(0)+(fires>0)
    w=((A-avg[c])**2).sum(0); t=((A-A.mean(0))**2).sum(0)
    eps=1-(w/(n-nlev))/(t/(n-1)).clamp_min(1.e-30)
    eps[t==0]=float('nan'); labels=[]
    for j in range(h):
        one,hit=bool(prop[j]>=.9),bool(rec[j]>=.9); enough=int(count[top[j]])>=5
        labels.append('silent' if maximum[j]==0 else 'detector' if one and hit and enough and pref[j]==top[j] else
            'undersampled' if one and hit and not enough else 'context' if eps[j]<.50 or (one and not hit) else
            'multi' if k90[j]<=10 else 'broad')
    return dict(labels=labels,k=k.T,rate=(fires/n),fires=fires,count=count,avg=avg.T,rec=rec,prop=prop,eps=eps,
                top=top,k90=k90,pref=pref,maximum=maximum,mean=A.mean(0),thr=thr)

def writ(d):
    pos=d.clamp_min(0); M=pos.sum(-1)
    largest,top=pos.max(-1); s1=largest/M.clamp_min(1.e-30)
    z=pos.sort(-1,descending=True).values.cumsum(-1)
    w90=(z < (M*(.90-1.e-12))[...,None]).sum(-1)+(M>0)
    cls=torch.full_like(top,3); cls[w90<=10]=2; cls[s1>=.50]=1; cls[M<.001]=0
    return dict(M=M,S1=s1,W90=w90,y=top,c=cls,narrow=(cls==1)|(cls==2))

def test(flag,g,expose=True):
    I=flag.to(F); n,k=I.shape
    ours=float(I[:,0].mean()); controls=float(I[:,1:].mean()); diff=I[:,0]-I[:,1:].mean(1)
    perm=I.T[torch.randint(k,(10000,n),generator=g),torch.arange(n)].mean(1)
    p=(1+int((perm>=ours-1.e-12).sum()))/10001
    b=diff[torch.randint(n,(10000,n),generator=g)].mean(1)
    lo,hi=b.quantile(torch.tensor([.025,.975],dtype=F)).tolist()
    out=f'{frac(flag[:,0])} vs {frac(flag[:,1:])}; gap {100*(ours-controls):+.1f} pp [{100*lo:+.1f}, {100*hi:+.1f}], p={p:.4f}'
    return out,(ours>=.25,p<.01 and lo>.10)

def read_control(d,A,c):
    g=G(78011); pre=d['pre'].reshape(-1,H); weights=d['first']
    u=pre.mean(0); u=u/u.norm(); axial=(weights@u)[:,None]*u
    radii=(weights-axial).norm(dim=-1,keepdim=True)
    shuffled=read(A,c[torch.randperm(len(c),generator=g)])
    labs=[]; eps=[]; k90=[]; aux=[]; maxerr=0
    for i in range(8):
        r=torch.randn(H,H,dtype=F,generator=g); r=r-(r@u)[:,None]*u
        r=axial+r/r.norm(dim=-1,keepdim=True)*radii
        maxerr=max(maxerr,float((r.norm(dim=1)-weights.norm(dim=1)).abs().max()),float(((r-weights)@u).abs().max()))
        ctl=read((pre@r.T).relu(),c); labs.extend(ctl['labels']); eps.append(ctl['eps']); k90.append(ctl['k90'])
        aux.extend((j,i,ctl['labels'][j],int(ctl['k90'][j]),showfloat(ctl['eps'][j]),showfloat(ctl['rate'][j])) for j in range(H))
    assert maxerr < 1.e-12
    print(f'Read controls seed 78011; matched direction norm/mean-projection max discrepancy {maxerr:.2g}')
    print(f'matched 8 x 128 = {len(labs)} '+counts(labs)+f" | median K90 {int(torch.cat(k90).median())}, eps2 {float(torch.cat(eps).nanmedian()):.4f}, broad {pct(labs.count('broad')/len(labs))}")
    print('shuffled labels '+counts(shuffled['labels'])+f" | median eps2 {float(shuffled['eps'].nanmedian()):.4f}")
    aux.extend((j,'shuffle',shuffled['labels'][j],int(shuffled['k90'][j]),showfloat(shuffled['eps'][j]),showfloat(shuffled['rate'][j])) for j in range(H))
    table('read_controls.tsv','neuron draw read K90 eps2 fire_rate'.split(),aux,H*9)

def calibration(c):
    # Constructed test cases, not observations or model outputs.
    a=torch.stack([(c==c.bincount().argmax()).to(F),torch.zeros_like(c,dtype=F)],1)
    assert read(a,c)['labels']==['detector','silent']
    x=torch.zeros(4,V,dtype=F); x[0,0]=.0008; x[1,0]=.02; x[2,:4]=.01; x[3,:30]=.01; x[:,-1]=-x.sum(1)
    assert writ(x)['c'].tolist()==list(range(4))
    print('Classifier fixtures (constructed, not observations): detector, silent; inert, single, few, broad PASS')

def split_eval(d,split,sign):
    # Index s = discovery set. Recompute in other slice minus precisely that s-selected input.
    y=split['y']; conf=split['narrow']&split['narrow'].flip(1)&(y==y.flip(1))
    lost=d['fire'].flip(1).gather(2,d['cue']); rem=d['n'].flip(1)[:,:,None]-lost
    held=(d['tot'].flip(1)-d['omit'])/rem.clamp_min(1)[...,None]
    result=writ(held); valid=rem>=50
    survives=conf&valid&result['narrow']&(result['y']==y)
    null=writ(d['null']/rem[:,0,:1].clamp_min(1)[:,:,None]); yy=y[:,0,:1]
    rates=(null['narrow']&(null['y']==yy)).double().mean(1)
    assert torch.equal(d['cue_y'].argmax(-1),d['cue'][:,:,0]); assert torch.equal(d['fire'].sum(-1),d['n'])
    assert torch.allclose(d['test_y'].sum(2),d['tot'].flip(1)[:,:,0].gather(2,y[:,:,:1]).squeeze(2),atol=1.e-10,rtol=0)
    assert torch.allclose(d['test_y'].gather(2,d['cue'][:,:,:1]),d['omit'][:,:,0].gather(2,y[:,:,:1]),atol=1.e-10,rtol=0)
    print('\nSECONDARY: exclude discovery set’s leading input cue on the other half (all L0).')
    print('Confirmed = narrow and same top y in both halves. Eligible = >= 50 moments after dropping that cue. Transfer = still narrow with y first.')
    print('A→B matched deletion: average of 100 random same-count deletions per eligible confirmed real writer, seed 78071. No power call under 5 eligible confirmed.')
    for s,name in enumerate(('A→B','B→A')):
        for kind,z in cols.items():
            for group,grp in [('all',torch.ones_like(conf)),('word',~sign[y]),('structure',sign[y])]:
                which=grp[:,s,z]; ok=(conf&grp)[:,s,z]; enough=(conf&grp&valid)[:,s,z]; keep=(survives&grp)[:,s,z]
                n=int(enough.sum()); k=int(keep.sum()); txt=''
                if kind=='own' and s==0:
                    pred='n/a' if group=='all' else ('LOW SUPPORT' if n<5 else str((k/n<.5) if group=='word' else (k/n>=.5)))
                    txt=f'; random deletion {pct(rate(rates[enough[:,0]]))}; secondary prediction {pred}'
                print(f'{name} {kind} {group}: discovered {int((split["narrow"][:,s,z]&which).sum())}, confirmed {int(ok.sum())}, low support {int(ok.sum())-n}; transfer {rat(k,n)} eligible; {rat(k,ok.numel())} all directions{txt}')
    return dict(confirmed=conf,valid=valid,survives=survives,lost=lost,rem=rem,held=held,result=result,rates=rates)

def resample(d,B,nn):
    print('\nPaired poem blocks: same blocks for every neuron, 10 poems per block, 1000 draws seed 78061, 95% percentile range.')
    g=G(78061); blocks=d['blocks']; num=blocks.shape[1]; nt=d['bn']; assert torch.equal(nt.sum(1),d['n'].sum(1))
    draws=[]
    for _ in range(50):
        z=torch.randint(num,(20,num),generator=g)
        freq=torch.zeros(20,num,dtype=F).scatter_add_(1,z,torch.ones_like(z,dtype=F))
        e=torch.einsum('db,nbv->dnv',freq,blocks)/(freq@nt.T).clamp_min(1)[...,None]
        draws.append(writ(e)['narrow'])
    sampled=torch.cat(draws).double(); boot=sampled.mean(0)
    for group,grp in [('D02 broad',B),('all',torch.ones_like(B))]:
        values=sampled[:,grp].mean(1)
        print(f'{group} own narrow {frac(nn[grp])}, block interval [{pct(values.quantile(.025))}, {pct(values.quantile(.975))}], >=95% stable narrow {int((boot[grp]>=.95).sum())}, >5% to <95% ambiguous {int(((boot[grp]>.05)&(boot[grp]<.95)).sum())}')
    print('Borderline in block resampling: '+', '.join(f'n{j} {pct(b)}' for j,b in enumerate(boot) if .05<b<.95))
    return boot

def primary(d,B,fresh,A,Bhalf,P,Q,sign):
    print('\nPRIMARY D31 gates: P1 >=25% narrow. P2 p<0.01 AND lower 95% limit >+10 pp. D02 broad only.')
    print('Within-neuron label test, 10000 permutations one-sided, +1 correction; paired neuron bootstrap 10000 draws, percentile interval, seed 78051.')
    g=G(78051); passed=[]
    for name,r in [('A',A),('B',Bhalf),('pooled',P)]:
        txt,ok=test(r['narrow'][B,:21],g); passed.append(ok)
        print(f'D02 broad {name}: own vs Gaussian {txt}; P1={ok[0]} P2={ok[1]}')
    verdict='SUPPORTED' if all(passed[0]) and all(passed[1]) else 'PARTIALLY SUPPORTED' if any(passed[2]) else 'REFUTED'
    print('D78 registered verdict: '+verdict)
    print('\nDescriptive controls. Word/structure denominators include every member, not just narrow writers. Borrowed p values are reference values only.')
    for name,grp,r in [('all',torch.ones_like(B),P),('D02 broad',B,P),('fresh broad',fresh,P),('D02 broad top quarter',B,Q),('all top quarter',torch.ones_like(B),Q)]:
        n=r['narrow']; struct=sign[r['y']]
        print(f'{name} S1 strictly above all 20 stand-ins: {frac((r["S1"][grp,:1]>r["S1"][grp,gauss]).all(1))}')
        for label,z in cols.items():
            print(f'  {name} {label}: '+wc(r['c'][grp,z])+f"; median M {float(r['M'][grp,z].median()):.5f}, S1 {float(r['S1'][grp,z].median()):.4f}")
        for typ,x in [('narrow',n),('word',n&~struct),('structure',n&struct)]:
            for tag,z in [('Gaussian',gauss),('borrowed',borrow)]:
                txt,_=test(torch.cat([x[grp,:1],x[grp,z]],1),g)
                print(f'{name} {typ} own vs {tag}: {txt}')
        txt,ok=test(n[grp,gauss],g); print(f'{name} placebo Gaussian #1 vs others: {txt}; P1={ok[0]} P2={ok[1]}')
    return verdict

def stable(d,P,split,words,vocab):
    old=d['oldwrite']; oclass=torch.tensor([WCLASS.index(r['own_class']) for r in old]); otop=torch.tensor([vocab.index(r['top_char']) for r in old])
    for name,a,b,y,z in [('D31 vs D78',oclass,P['c'][:,0],otop,P['y'][:,0]),('A vs B',split['c'][:,0,0],split['c'][:,1,0],split['y'][:,0,0],split['y'][:,1,0])]:
        la=(a==1)|(a==2); lb=(b==1)|(b==2); both=la&lb
        print(f'{name}: same class {frac(a==b)}, same narrow status {frac(la==lb)}, narrow retained {frac(lb[la])}, same top on both narrow {frac((y==z)[both])}, same top overall {frac(y==z)}')
        print('  lost narrow: '+vline(f'n{j}' for j in (la&~lb).nonzero().flatten().tolist())+'; gained narrow: '+vline(f'n{j}' for j in (~la&lb).nonzero().flatten().tolist()))
    for name,ok in [('all',torch.ones(H,dtype=torch.bool)),('D02 broad',mask(d['labels'],'broad'))]:
        nar=P['narrow'][:,0]&ok; word=words[:,0]&ok
        print(f'{name} narrow outputs: words={int(word.sum())}, structure={int((nar&~word).sum())}; '+vline(f'{vocab[i]}:{n}' for i,n in Counter(P['y'][nar,0].tolist()).most_common()))
        print(f'{name} word writers: '+', '.join(f'n{j} {vocab[P["y"][j,0]]} {pct(P["S1"][j,0])}' for j in word.nonzero().flatten().tolist()))

def write_tables(d,rs,delta,P,split,loss,Q,cue,boot,sign):
    raw,fr,ra,rb=rs; v=d['vocab']; fmt=lambda k:v[int(k)]; n=d['n'].sum(1); old=d['oldwrite']
    sortedshares=lambda row: ' '.join(f'{fmt(i)}:{pct(row[i]/row.sum())}' for i in row.argsort(descending=True,stable=True)[:5] if row[i]>0)
    def group(j):
        y=int(P['y'][j,0]); return 'structure' if sign[y] else 'word'
    def census():
        for j in range(H):
            y=int(P['y'][j,0]); c=cue['result']; x=int(d['cue'][j,0,0]); a=int(split['y'][j,0,0])
            z=d['test_y'][j,0]; share=float(z[x]/z.sum()) if z.sum() else float('nan')
            yield [0,j,d['labels'][j],raw['labels'][j],ra['labels'][j],rb['labels'][j],fr['labels'][j],
                   int(raw['fires'][j]),int(raw['k90'][j]),fmt(raw['top'][j]),int(raw['count'][raw['top'][j]]),showfloat(raw['prop'][j]),showfloat(raw['rec'][j]),fmt(raw['pref'][j]),
                   showfloat(raw['eps'][j]),showfloat(raw['mean'][j]),showfloat(raw['maximum'][j]),showfloat(d['maxima'][j]),
                   int(n[j]),int(fr['k90'][j]),showfloat(fr['rate'][j]),sortedshares(fr['k'][j]),
                   W(P['c'][j,0]),fmt(y),group(j),showfloat(P['M'][j,0]),showfloat(P['S1'][j,0]),int(P['W90'][j,0]),
                   sortedshares(delta[j,0].clamp_min(0)),sortedshares((-delta[j,0]).clamp_min(0)),
                   W(loss['c'][j]),fmt(loss['y'][j]),showfloat(loss['S1'][j]),int(loss['W90'][j]),
                   showfloat(d['off'][j,:,y].sum()/n[j]),showfloat(delta[j,0,y]),
                   int(P['narrow'][j,gauss].sum()),int(P['narrow'][j,borrow].sum()),int((P['S1'][j,gauss]>P['S1'][j,0]).sum())+1,
                   W(split['c'][j,0,0]),W(split['c'][j,1,0]),old[j]['own_class'],old[j]['top_char'],W(Q['c'][j,0]),showfloat(boot[j]),
                   int(d['n'][j,0]),int(d['n'][j,1]),fmt(a),fmt(split['y'][j,1,0]),fmt(x),showfloat(cue['lost'][j,0,0]/d['n'][j,1]),showfloat(share),
                   int(cue['rem'][j,0,0]),int(cue['confirmed'][j,0,0]),W(c['c'][j,0,0]),fmt(c['y'][j,0,0]),showfloat(c['M'][j,0,0]),showfloat(c['S1'][j,0,0]),int(c['W90'][j,0,0]),
                   int(cue['survives'][j,0,0]),showfloat(cue['rates'][j]),int(cue['survives'][j,1,0])]
    head='layer neuron D02_read read read_A read_B read_frozen fresh_fires fresh_K90 top_read top_support top_share recall max_mean_char eps2 act_mean act_max D21_max own_moments own_K90 fire_rate fires_on write top_write kind M S1 W90 adds takes loss_class loss_top loss_S1 loss_W90 P_off_top delta_top gaussian_narrow_of_20 borrowed_narrow_of_8 S1_rank_of_21 write_A write_B D31_write D31_top strongest_quarter_write block_narrow_rate n_A n_B top_A top_B cue_A B_cue_fraction B_net_topA_fraction_from_cue B_remaining confirmed B_rest_write B_rest_top B_rest_M B_rest_S1 B_rest_W90 transfer_AB B_random_deletion_rate transfer_BA'.split()
    table('census.tsv',head,census(),H)
    def bychar():
        for j in range(H):
            # One input profile and one next-symbol effect at each vocabulary id. No diagonal conditioning.
            for i in range(V):
                cnt=int(raw['count'][i]); f=int(fr['k'][j,i]); off=float(d['off'][j,:,i].sum()/n[j]); push=float(delta[j,0,i])
                yield [j,i,fmt(i),cnt,showfloat(raw['avg'][j,i]) if cnt else 'NA',int(raw['k'][j,i]),f,
                       showfloat(f/n[j]),showfloat(f/cnt) if cnt else 'NA',showfloat(off),showfloat(off+push),showfloat(push),
                       showfloat(max(push,0)/float(P['M'][j,0])) if P['M'][j,0] else 'NA',
                       int(d['fire'][j,0,i]),int(d['fire'][j,1,i]),fmt(split['y'][j,0,0]),showfloat(d['cue_y'][j,0,i]),
                       showfloat(d['test_y'][j,0,i]),showfloat(d['baseline_y'][j,0,i]),fmt(split['y'][j,1,0]),
                       showfloat(d['cue_y'][j,1,i]),showfloat(d['test_y'][j,1,i])]
    table('by_char.tsv','neuron vocab_id char input_count input_mean_act fresh_fires frozen_fires frozen_share frozen_recall output_Poff output_Pon output_delta output_added_share n_A n_B target_A A_sum_delta_on_target_A_by_input B_sum_delta_on_target_A_by_input B_sum_off_on_target_A_by_input target_B B_sum_delta_on_target_B_by_input A_sum_delta_on_target_B_by_input'.split(),bychar(),H*V)
    def eachdir():
        for j in range(H):
            for l in range(29):
                rec=[j,l,'own' if l==0 else 'Gaussian' if l<=20 else 'borrowed',int(d['donors'][j,l-21]) if l>20 else '-',W(P['c'][j,l]),fmt(P['y'][j,l]),showfloat(P['S1'][j,l]),int(P['W90'][j,l]),showfloat(P['M'][j,l]),W(Q['c'][j,l]),int(cue['confirmed'][j,0,l])]
                for s in (0,1):
                    k=j,s,l; z=cue['result']
                    rec.extend([W(split['c'][k]),fmt(split['y'][k]),fmt(d['cue'][k]),int(cue['rem'][k]),W(z['c'][k]),fmt(z['y'][k]),showfloat(z['S1'][k]),int(z['W90'][k]),showfloat(z['M'][k]),int(cue['survives'][k])])
                yield rec
    table('directions.tsv','neuron dir_id source donor write top S1 W90 M strongest_quarter_write confirmed'.split()+[s+'_'+k for s in ['AB','BA'] for k in 'discovery_class target cue test_remaining rest_class rest_top rest_S1 rest_W90 rest_M transfers'.split()],eachdir(),H*29)
    print('\nL0 CARDS: per-neuron fresh read class, K90, top 5 frozen firing inputs; pooled write, top gains & losses as fractions of net added/removed mass; controls narrow.')
    for row in census():
        a=dict(zip(head,row)); j=a['neuron']
        print(f"n{j} {a['read']} K90={a['fresh_K90']} eps2={float(a['eps2']):.4f} mean-favourite={a['max_mean_char']}; {a['own_moments']} moments: {a['fires_on']} -> {a['write']} M={float(a['M']):.5f} S1={pct(a['S1'])} W90={a['W90']} +[{a['adds']}] −[{a['takes']}] Gaussian {a['gaussian_narrow_of_20']}/20 borrowed {a['borrowed_narrow_of_8']}/8")
    print('\nCUE SPLIT A→B, confirmed real writers. Signed share may exceed 100% when other inputs oppose the push. Rates after random deletion require narrow and same target; low support flagged separately.')
    for j in cue['confirmed'][:,0,0].nonzero().flatten().tolist():
        y=int(split['y'][j,0,0]); x=int(d['cue'][j,0,0]); b=d['test_y'][j,0]; off=d['baseline_y'][j,0]; c=cue['result']
        removed=cue['lost'][j,0,0]; rem=cue['rem'][j,0,0]; z=(j,0,0)
        print(f"n{j} {fmt(x)}→{fmt(y)} cue {int(removed)}/{int(d['n'][j,1])} ({pct(removed/d['n'][j,1])}) of moments, {pct(b[x]/b.sum())} net Δ on {fmt(y)}; all B S1 {pct(split['S1'][j,1,0])}, W90 {int(split['W90'][j,1,0])}; remaining {int(rem)} {W(c['c'][z])} {fmt(c['y'][z])} S1 {pct(c['S1'][z])}, W90 {int(c['W90'][z])}, M {float(c['M'][z]):.5f}; transfer {bool(cue['survives'][z])}, random {pct(cue['rates'][j])}, reverse {bool(cue['survives'][j,1,0])}")
        if removed and rem:
            print(f"  n{j} B P({fmt(y)}) off→on | cue {100*float(off[x]/removed):.3f}%→{100*float((off[x]+b[x])/removed):.3f}% ({100*float(b[x]/removed):+.3f} pp); elsewhere {100*float((off.sum()-off[x])/rem):.3f}%→{100*float((off.sum()-off[x]+b.sum()-b[x])/rem):.3f}% ({100*float((b.sum()-b[x])/rem):+.3f} pp)")

def report(d):
    print('\n'.join(d['checks'])); v=d['vocab']; assert len(set(v))==V
    sign=torch.tensor([c in '。~，？！⏎␣' for c in v]); assert sign.sum()==7
    print('D78 | 128 L0 units, 384 output characters. ⏎ newline, ␣ space. Structure: 。~，？！⏎␣. Word: other characters.')
    print('D02 read: >0.10 × maximum; K90 covers 90% of firing inputs. Detector: >=90% share and recall, top by mean, support >=5. Context eps2 <0.50 or gated. Multi K90 <=10, broad >10 among remaining.')
    print('D31 write: fixed D21 threshold, mean signed (natural minus off here) from full sampler with copying and id 1 masked. M = positive mass of mean, S1 = largest share, W90 = number for 90%.')
    print('M <0.001 inert, else S1 >=0.50 (50%) single, else W90 <=10 few, else broad. Single or few = narrow. 20 Gaussian and 8 borrowed matched in norm, moments, strengths.')
    A=d['act'].reshape(-1,H); c=d['ids'].flatten(); half=len(c)//2
    calibration(c)
    rr=read(A,c); fr=read(A,c,d['maxima']); ra=read(A[:half],c[:half]); rb=read(A[half:],c[half:]); rs=rr,fr,ra,rb
    assert torch.equal(fr['k'],d['fire'].sum(1)); n=d['n'].sum(1)
    print('\nREAD: D02 replication labels '+counts(d['labels']))
    for name,r in zip(('fresh pooled','frozen pooled','fresh A','fresh B'),rs):
        print(name+' '+counts(r['labels'])+f" | broad {pct(r['labels'].count('broad')/H)}, median K90 {int(r['k90'].median())}, median eps2 {float(r['eps'].median()):.4f}")
    for a,b,x,y in [('A','B',ra['labels'],rb['labels']),('D02','fresh',d['labels'],rr['labels']),('fresh','frozen',rr['labels'],fr['labels'])]:
        changes=[f'n{j} {i}→{k}' for j,(i,k) in enumerate(zip(x,y)) if i!=k]
        print(f'{a} vs {b} same read class {H-len(changes)}/{H}; changes: '+', '.join(changes))
    print(f'{int((rr["count"]>0).sum())} observed input characters; frozen moments min/median/max {int(n.min())}/{int(n.median())}/{int(n.max())}; no missing neurons: {bool(n.min()>0)}')
    read_control(d,A,c)
    delta=d['tot'].sum(1)/n[:,None,None]; P=writ(delta); loss=writ(-delta[:,0]); split=writ(d['tot']/d['n'][:,:,None,None]); Q=writ(d['qtot']/d['nq'][:,None,None]);
    assert torch.isfinite(delta).all() and torch.allclose(P['M'][:,0],loss['M'],atol=1.e-11,rtol=0)
    broad=mask(d['labels'],'broad'); fresh=mask(rr['labels'],'broad'); words=P['narrow']&~sign[P['y']]
    verdict=primary(d,broad,fresh,*[{k:z[:,s] for k,z in split.items()} for s in (0,1)],P,Q,sign)
    print('\nRead × write pooled (inert single few broad):')
    for source,r in [('D02',d['labels']),('fresh',rr['labels']),('frozen',fr['labels'])]:
        for label in RCLASS:
            grp=mask(r,label); x=P['c'][grp,0]
            if len(x):print(f'{source} {label}: {wc(x)}, narrow {frac(P["narrow"][grp,0])}')
    print('Loss side, all: '+wc(loss['c'])+', narrow '+frac(loss['narrow']))
    stable(d,P,split,words,v)
    boot=resample(d,broad,P['narrow'][:,0]); cue=split_eval(d,split,sign)
    write_tables(d,rs,delta,P,split,loss,Q,cue,boot,sign)
    print(f'\nD78 FINAL {verdict}; all 128 L0 neurons; automatic gates PASS. Secondary findings do not change the verdict.')
