"""Read-only D156-v: independently regenerate raw inputs to the 2 statistics.
Only external code: tools.common stock loader, cut1's specified poem sampler and constants.
No D156 code imported. Save a stratified small input set plus every retry for separate V fit.
"""
import sys
sys.dont_write_bytecode=True
from common_v import *
import torch, random, itertools, gzip, ast, bisect, io
from collections import Counter,defaultdict
bins=list(range(4,18,2)); idx=range(384)

def qscore(x):
    # Enumerate pairs by left endpoint, not distance
    a=x[-256:]; assert len(a)==256
    terms=sorted((v-z)**2/(v+z or 1) for j,v in enumerate(a) for z in a[j+1:j+4]); assert len(terms)==762
    return math.fsum(terms[:381])/381

def check_witness(t,vocab):
    table=tsv(A/'witness.tsv');assert len(table)==2*len(t)
    s=t[:2]+[max(t[j:]) for j in range(2,len(t))]; assert s[2:]==sorted(s[2:],reverse=True) and min(s)>0
    touched={i for i in idx if t[i]!=s[i]}; gross=[]
    for k,qty in [('8.5',4873),('12.29',7045)]:
        u=[a for a in table if a['target']==k]; assert [int(a['id']) for a in u]==list(idx)
        assert [ast.literal_eval(a['sign']) for a in u]==list(vocab)
        z,tt,ss,b,c=([int(a[n]) for a in u] for n in ('shared','T','S','B','C'))
        assert tt==t and ss==s and min(z+b+c)>=0
        assert all(t[j]-b[j]==s[j]-c[j]==z[j] for j in idx)
        assert {j for j in idx if b[j]+c[j]!=0}==touched
        g=sum(b+c);assert g==qty and round(100*g/N,len(k.split('.')[1]))==float(k)
        gross.append(g);print('Witness',k+'%', 'T',sum(t),'S',sum(s),'shared',sum(z),'B',sum(b),'C',sum(c),'gross',g,'touched',len(touched),'L1',sum(s)-sum(t))
    assert len(touched)==282 and sum(s)-sum(t)==2673 and min(gross)<max(gross)

def setup_d(m,t,han):
    with gzip.open(corpus,'rt',encoding='utf8') as f:
        fragments=['~'+b for a in f for b in a.strip('\n').replace('⏎','\n').split('~') if b]
    assert len(fragments)==19100
    M=torch.zeros(len(fragments),384,dtype=torch.float32)
    for j,b in enumerate(fragments):
        for ch,n in Counter(b).items():M[j,m.id[ch]]=n
    lengths=M.sum(1);sheet=(home.parent/'20261224-wave2-D15/sheet.tsv').read_text().splitlines()[1:]
    tags=[]
    for tag in range(96):
        chars=[j for j in han if t[j]<150 and str(tag) in sheet[j].split('\t')[2].split(',')]
        if len(chars)>=3:tags.append(M[:,chars].amax(1)>0)
    assert len(tags)==90
    def stream(seed,archive):
        rng=torch.Generator().manual_seed(seed)
        while True:
            u=torch.rand(6,generator=rng,dtype=torch.float64)
            src,sup,tr,themed,size,nt=u.tolist()
            frac=0.0 if archive and sup<.5 else tr*.08
            themes=torch.randint(90,(int(1+nt*3),),generator=rng).tolist() if themed>=.25 and size>0 else []
            order=torch.randperm(len(fragments),generator=rng)
            def split(seq,num):
                if not num:return seq[:0],seq
                cum=lengths[seq].cumsum(0)
                k=int(torch.searchsorted(cum,torch.tensor(num,dtype=torch.float32)))+1
                return seq[:k],seq[k:]
            # length of earlier prefixes matters for original float32 threshold rounding
            cum=lengths[order].cumsum(0)
            cuts=[0]
            for fraction in (1-frac,frac,.08*src):
                target=(float(cum[cuts[-1]-1]) if cuts[-1] else 0)+N*fraction
                cuts.append(int(torch.searchsorted(cum,torch.tensor(target,dtype=torch.float32)))+1)
            _,i,j,k=cuts
            extra=[order[j:k]];rem=order[k:]
            for theme in themes:
                hit=tags[theme][rem]; pick,more=split(rem[hit],size*5000/len(themes));extra.append(pick)
                rem=torch.cat([rem[~hit],more])
            hist=lambda seq:M[seq].sum(0).long().tolist()
            tie=torch.rand(384,generator=rng,dtype=torch.float64).tolist()
            yield hist(order[:j]),hist(order[i:j]),hist(torch.cat(extra)),tie
    return stream

def setup_p(m,t,han):
    sys.path.insert(0,str(P));import fresh,worlds
    assert Path(fresh.__file__)==P/'fresh.py' and Path(worlds.__file__)==P/'worlds.py'
    buff=io.StringIO()
    with contextlib.redirect_stdout(buff):bank=fresh.generate(m)
    print(buff.getvalue(),end='');assert '0b30e5c97efe1c27c15aaffaee8879b3e37f6a04cf6077f973b6b73ad8e4f607' in buff.getvalue()
    dl=tsv(D/'displacement.tsv');assert [a['character'] for a in dl]==[m.vocab[i] for i in han]
    assert {a['character']:int(a['place_suggests']) for a in dl if a['call']=='too rare'}==worlds.EXPECTED
    assert {a['character']:int(a['training_count'])-int(a['place_suggests']) for a in dl if a['call']=='too common'}==worlds.REMOVALS
    print('verified P fixtures',len(worlds.EXPECTED),'up',len(worlds.REMOVALS),'down; U positive supports',t.count(0))
    def stream(seed,plant):
        rng=random.Random(seed)
        drop={m.id[k]:v for k,v in worlds.REMOVALS.items()} if plant else {}
        inc={m.id[k]:v-t[m.id[k]] for k,v in worlds.EXPECTED.items()} if plant else {j:1 for j in han if not t[j]}
        free=sum(inc.values())+sum(drop.values())
        pool=list(itertools.chain.from_iterable(itertools.repeat(j,t[j]-drop.get(j,0)) for j in idx))
        while True:
            remaining=round(rng.uniform(.02,.20)*N)-free
            rem=rng.randrange(remaining+1);b=Counter(drop);b.update(rng.sample(pool,rem))
            plus=[]
            while len(plus)<remaining-rem:plus.extend(rng.choice(bank))
            c=Counter(inc);c.update(plus)
            if any(t[i]+c[i]<=b[i] for i in han):continue
            yield t,[b[j] for j in idx],[c[j] for j in idx],[rng.random() for _ in idx]
    return stream

def stress(t,b,c,coins,han,seed):
    # Solve the integer maximum independently via projected center interval & budget distance
    u=[a+z for a,z in zip(b,c)];n=sum(b);L=[0]*384; R=list(map(min,t,u))
    for j in han:
        if t[j]-b[j]+c[j]:R[j]=min(R[j],(t[j]+u[j]-1)//2)
        else:L[j]=R[j]=b[j]
    assert all(L[i]<=b[i]<=R[i] for i in idx)
    left=[min(R[j],max(L[j],u[j]//2)) for j in idx]
    right=[min(R[j],max(L[j],(u[j]+1)//2)) for j in idx]
    optimum=sum(min(a,k-a) for a,k in zip(left,u))-max(0,sum(left)-n,n-sum(right))
    perm=list(idx);random.Random(seed).shuffle(perm)
    for label,ceilings in [('low',[R]),('high',[left,right,R])]:
        out=L[:]; room=n-sum(L)
        for limits in ceilings:
            for j in perm:
                if not room:break
                delta=min(room,limits[j]-out[j]);room-=delta;out[j]+=delta
        cc=[a-z for a,z in zip(u,out)];assert room==0 and min(cc)>=0
        if label=='high':assert sum(map(min,cc,out))==optimum
        yield label,(t,out,cc,coins)

def vec_hash(a):return sha256(str(a).encode()).hexdigest()
@torch.inference_mode()
def main():
    m,t=load1(); han=[j for j in idx if j>=2 and m.vocab[j] not in '。，？！\n '];assert len(han)==376
    ob=json.loads((A/'observed.json').read_text());x=[t[j] for j in han]
    print('Observed Q',qscore(x),'tail 256');assert qscore(x)==ob['obs'][1];check_witness(t,m.vocab)
    todo=[('actual',x,ob['obs'][0],None)]
    def rank(tt,b,c,coins):
        s=[y-z+a for y,z,a in zip(tt,b,c)]
        order=sorted((i for i in han if s[i]),key=lambda i: coins[i]-s[i]);return [tt[i] for i in order],s
    bank=setup_d(m,t,han); old=json.loads((D/'fake-pairs.json').read_text());assert len(old)==400
    near=[]
    for j,(row,w) in enumerate(zip(old,bank(20261224+42,True))):
        tt,b,c,_=w;order,s=rank(*w);assert sum(b)==row['own'] and sum(c)==row['missing'] and (sum(b)==0)==row['sup']
        assert row['gone']==max([0]+[s[i] for i in han if tt[i]==0]);
        if j<20 or j%40==0:todo.append(('anchorD-'+str(j),order,row['v'],row['ll']))
        if not row['sup'] and 1/1.2<row['v']/ob['obs'][0]<1.2:near.append(100*(sum(c)+sum(b))/N)
    dmed=st.median(near);print(f'D36 exact B,C, gone and sup {len(old)}/400; two-sided hits {len(near)}, median {dmed:.6f}% -> {dmed:.1f}%')
    assert len(near)==51
    stream=setup_p(m,t,han)
    tab=[a for a in tsv(P/'scale.tsv') if a['bank']=='planted'];assert len(tab)==4000
    qrows=[]
    for j,(row,w) in enumerate(zip(tab,stream(36012505,True))):
        tt,b,c,_=w;q=qscore(rank(*w)[0]);assert (q,sum(b),sum(c),j)==(float(row['Q']),int(row['T_only']),int(row['S_only']),int(row['world']))
        g=100*(sum(b)+sum(c))/N;assert g==float(row['private_pct_of_T']);qrows.append((q,g))
    def invert(a):
        z=sorted(qrows[:3000],key=lambda kv:abs(a-kv[0]))[:150];return st.quantiles([u for _,u in z],n=40,method='inclusive')
    pmed=invert(qscore(x))[19]; successes=0
    for q,g in qrows[3000:]:
        r=invert(q);successes+=r[0]<=g<=r[-1]
    print(f'cut1 P exact Q, B, C, G {len(tab)}/4000, nearest 150/3000 median {pmed:.6f}% -> {pmed:.2f}% holdout {successes}/1000. Archive gap {pmed-dmed:+.2f}')
    assert successes==958 and abs(pmed-dmed-ob['gap'])<1e-10
    records=tsv(A/'worlds.tsv');first=tsv(A/'attempt1.tsv');assert all(all(y[k]==v for k,v in z.items()) for y,z in zip(records,first))
    print(f'All first {len(first)} successes: max V change {max(abs(float(a["V"])-float(z["V"])) for a,z in zip(first,records))}')
    l=0;shared_relax=Counter(); ext=Counter(); maxmass=Counter(); maxdelta=Counter(); triples=0
    for f,split,rngseed in [('D','fit',1562700),('D','test',1562701),('P','fit',1562710),('P','test',1562711),('U','test',1562721)]:
        supply=bank(rngseed,False) if f=='D' else stream(rngseed,f=='P')
        limit=80 if split=='test' else 96
        count=Counter();draws=0
        for w in supply:
            draws+=1;tt,b,c,_=w; gross=sum(b+c); g=gross*100/N; k=2*math.floor(g/2)
            if k not in bins or count[k]>=limit:continue
            j=count[k];count[k]+=1; arms=[('natural',w)]
            if f!='U' and split=='test' and j<40:
                arms.extend(stress(*w,han,1563000+10000*('DPU'.index(f))+100*k+j));triples+=1
            for label,actual in arms:
                tt,b,c,coins=actual;row=records[l];l+=1
                assert (row['family'],row['split'],int(row['bin']),int(row['rep']),row['arm'])==(f,split,k,j,label)
                a,s=rank(*actual); u=[v+z for v,z in zip(b,c)]; assert min(tt+b+c+s)>=0 and all(bb<=y for y,bb in zip(tt,b))
                if label=='natural':ss=s
                elif [bool(x) for x in ss]!=[bool(x) for x in s]:shared_relax[f]+=1
                assert [bool(ss[i]) for i in han]==[bool(s[i]) for i in han]
                assert (sum(tt),sum(b),sum(c),len(a),sum(bool(val) for val in u))==tuple(int(row[field]) for field in ('T','B','C','Han','types'))
                assert g==float(row['G']) and abs(1-sum(abs(y-v) for y,v in zip(tt,s))/gross-float(row['r']))<1e-14
                assert (vec_hash(a),vec_hash(u),vec_hash(tt))==(row['order_counts_hash'],row['union_hash'],row['T_hash'])
                assert qscore(a)==float(row['Q'])
                if l==len(first)+1:
                    assert a==json.loads((A/'failure_x.json').read_text());ii=m.id['侯'];print('Failed prefix next row: 侯',tt[ii],s[ii],row['extended'],'retries');assert (tt[ii],s[ii])==(65,5)
                if int(row['extended']):ext[label]+=1
                if int(row['extended']) or (j==0 and k==10) or (label=='natural' and k in (4,16) and j==1):
                    todo.append(('-'.join([f,split,str(k),str(j),label])+('-retry' if int(row['extended']) else ''),a,float(row['V']),None))
            if sum(count.values())==limit*len(bins):break
        print(f,split,rngseed,'draws',draws,'retained',sum(count.values()),sorted(count.items()))
    assert l==len(records); assert ext=={'natural':8}
    print('Recreated all',l,'rows. Q, private lengths, G, r, Han, type counts, ranks/T/u hashes matched. Extended marker',ext,'of',sum(a['arm']=='natural' for a in records))
    print('All',triples,'pairs max cancellation optimal by budget distance; non-Han support changes',dict(shared_relax))
    print('V sample',len(todo),'incl archived',sum(name.startswith('anchor') for name,*_ in todo))
    Path('vinputs.json').write_text(json.dumps(todo))
if __name__=='__main__':save('replay.txt',main)
