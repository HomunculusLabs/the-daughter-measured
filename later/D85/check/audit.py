"""Re-tabulate from verifier replay, generated text and locked marks, via dpy audit.py.
No original analysis or sampling code imported. All file targets inside this run.
"""
import sys, math, random, hashlib, csv, json, statistics, re
from pathlib import Path
sys.dont_write_bytecode=True
import torch as t
t.set_num_threads(1)
t.set_grad_enabled(False)
t.set_default_dtype(t.float64)
origin=Path('../20261225-burn-D85')
weights=Path('~/Projects/daughter-eim1/weights/daughter-eim1')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
source=(origin/'output.txt').read_text().splitlines()
orig=Path('receipts.txt').read_text(); replay=Path('replay.txt').read_text()
assert 'D85-v model checks PASS' in replay
assert sha(Path('PREREG.md')) in orig and sha(Path('derived.pt')) in replay
assert 'PASS 24 stock slide comparisons, both arms checked, max metric error 4.44e-14' in replay
for file in ('output.txt','brief.md','index_line.txt','ratings.txt','key.tsv','stream.py','PREREG.md','sheet.txt','analyze.py','checks.py','cache.json'):
    assert sha(origin/file) in orig
f=Path('output.txt').open('w',buffering=1)
f.write(orig+'\n'+replay+'\nIndependent re-tabulation. Original line numbers in [brackets].\n')
def say(*x): print(*x,file=f);print(*x,flush=True)
def check(n,part):
    if part not in source[n-1]: raise ValueError((n,part,source[n-1]))
    say(f'[{n}]',part)
def dt(x):return x.double() if isinstance(x,t.Tensor) else t.tensor(x,dtype=t.float64)
def num(x,s=False):
    a=float(x)
    if abs(a)<1e-11:a=0.
    return format(a,'+.5f' if s else '.5f')
def show(vals):return ' '.join(num(x) for x in vals)
# Independent averages of raw resampled observations, not original frequency matrices.
cache={}
def boot(n,independent=False,alternate=False):
    k=(n,independent,alternate)
    if k not in cache:
        if alternate:
            cache[k]=t.randint(n,(6000,n),generator=t.Generator().manual_seed(853221+int(independent)+n))
        else:
            path=f'draws-{n}-{int(independent)}.bin'
            cache[k]=t.from_file(path,shared=False,size=n*6000,dtype=t.int16).long().reshape(6000,n)
    return cache[k]
def bounds(a,b=None,ratio=False,alternate=False):
    a=dt(a);mu=a.mean();samples=a[boot(len(a),False,alternate)].mean(1)
    if b is not None:
        b=dt(b);bs=b[boot(len(b),not ratio,alternate)].mean(1)
        if ratio:mu=mu/b.mean();samples=samples/bs
        else:mu-=b.mean();samples-=bs
    assert t.isfinite(samples).all()
    lo,hi=t.quantile(samples,t.tensor([0.025,0.975]))
    return [float(mu),float(lo),float(hi)]
def ci(n,x,y=None,ratio=False,fresh=False):
    est,lo,hi=bounds(x,y,ratio)
    key=source[n-1].split(':')[0]
    check(n,f'{key}: {num(est,not ratio)} [{num(lo,not ratio)}, {num(hi,not ratio)}]')
    if fresh:
        _,u,v=bounds(x,y,ratio,True)
        say('fresh resample',key,'CI',num(u),num(v))
    return est,lo,hi
# Vocab and the original observed texts, not any original R, categories or aggregates.
vocab=json.loads((weights/'config.json').read_text())['vocab']
assert {c for c in vocab if not '\u3400'<=c<='\u9fff'}==set('~＊\n 。，？！')
manifest=json.loads((origin/'cache.json').read_text());chunks=[];roll={}
for i in range(0,576,24):
    name=f'blocks/rows-{i:03}.pt';path=origin/name
    assert sha(path)==manifest[name]
    q=t.load(path,weights_only=True,map_location='cpu');chunks.append(q['ids']);roll.update(q['roll'])
ids=t.cat(chunks,1)
text=[[''.join(vocab[i] for i in seq) for seq in arm] for arm in ids.tolist()]
assert all(x[0]=='~' and len(x)==641 and '＊' not in x for a in text for x in a)
score=t.load('derived.pt',weights_only=True,map_location='cpu')
C,H,V=score['tracks'].unbind(-1)
# Direct substring matching: 4-gram starting i exists in prior 32 starts iff in s[i-32:i+3].
def echoes(s):
    return [False]*3+[s[i:i+4] in s[max(0,i-32):i+3] for i in range(len(s)-3)]
R=dt([[echoes(seq[1:]) for seq in arm] for arm in text])
assert R.shape==H.shape==(2,576,640)
lex_ones=[0]*10;lex_den=[0]*10
for seq in text[0]:
    seq=seq[1:]; content=[i for i,c in enumerate(seq) if 0x3400<=ord(c)<=0x9fff]
    repeated=echoes(''.join(seq[i] for i in content))
    for j,r in zip(content,repeated,strict=True):lex_den[j//64]+=1;lex_ones[j//64]+=int(r)
lex=[a/b for a,b in zip(lex_ones,lex_den)];check(61,show(lex))
# For all primary and cited secondary contrasts the seed, not a step, is the unit.
def avg(a):return a.reshape(2,576,10,64).mean(-1)
def age(a):
    y=avg(a);return y[:,:,-1]-y[:,:,1]
for a,name,offset in [(0,'ON',50),(1,'OFF',144)]:
    severe=(avg(R)[a]>=.5).sum(0).tolist();say(name,'C H R by block, pooled opportunities:')
    for j in range(10):
        o=source[offset+j-1].split()
        vals=show([avg(x)[a,:,j].mean() for x in [C,H,R]])
        assert vals==' '.join(o[k] for k in (1,2,8))
        say(f'[{offset+j}]',f'{j*64+1}..{j*64+64}',vals,'R>=0.50',severe[j])
    check(122+94*a,'severe R>=0.50 blocks 1..10 counts '+' '.join(map(str,severe)))
for k in [1,9]:
    val=t.quantile(avg(R)[0,:,k],.50);n=88+int(k==9)
    assert source[n-1].split()[6]==num(val);say('ON median R block',k+1,num(val))
for k in [1,9]:
    j=k*64;previous=R[0,:,j-1:j+63]
    for yes in [0,1]:
        mask=previous==yes
        values=[mask.double().mean()]+[x[0,:,j:j+64][mask].mean() for x in [H,C,R,V]]
        check(125+(2 if k==9 else 0)+yes,f'R {k+1} {yes} {int(mask.sum())} '+show(values))
ci(63,age(C)[0]);h=ci(64,age(H)[0],fresh=True);ci(66,age(V)[0]);ci(67,age(H-V)[0]);r=ci(70,age(R)[0],fresh=True)
hoff=ci(158,age(H)[1]);roff=ci(164,age(R)[1]);ci(238,age(H)[0]-age(H)[1]);ci(239,age(R)[0]-age(R)[1])
p_age=h[0]<=-.08 and h[2]<0 and r[0]>=.03 and r[1]>0 and -hoff[0]<-h[0]/2 and roff[0]<r[0]/2
def edge(x):
    y=x[0,:,128:].reshape(576,8,64)
    return (y[:,:,56:]-y[:,:,:8]).mean((1,2))
fC=ci(101,edge(C),fresh=True);fH=ci(102,edge(H),fresh=True)
p_ref=fC[0]>=.04 and fC[1]>0 and fH[0]<=-.03 and fH[2]<0
# Reproduction of the direct decomposition and matched interventions.
S=score['slides']; assert S.shape==(576,8,8)
assert t.equal(S[:,:,2],C[0,:,128::64]) and t.equal(S[:,:,5],H[0,:,128::64])
say('Slides',S.shape[0]*S.shape[1],'at',list(range(129,641,64)),'FULL=128, PRUNE removes 63 slots, CUT=65 (retained 64 plus latest)')
for line,vector in zip([262,263,264,265,266,267,268,279],S.mean(1).T):ci(line,vector)
cf,cp,cc,hf,hp,hc,hfix,same=S.mean(1).T
cutC=ci(282,cc-cf);ratio=ci(285,cf-cp,cf-cc,ratio=True,fresh=True);cutH=ci(287,hc-hf,fresh=True)
ci(291,hfix-hf);ci(292,hp-hfix);ci(293,hc-hp)
assert t.allclose((hfix-hf)+(hp-hfix)+(hc-hp),hc-hf)
p_cut=cutH[0]>=.02 and cutH[1]>0 and cutC[0]<0 and ratio[0]>=.5
assert score['phase'].shape==(96,8,4) and score['phase'][:,:,-1].abs().max()<1e-10
for j,d in enumerate([0,7,31,63]):
    check(306+j,f'{d} {d+65} '+num(score['phase'][:,:,j].mean(),True))
# Reconstruct the reading sheet in the preselected order using the documented random stream.
# Roll excerpts were independently regenerated from stock forward and the RNG in rerun.py.
labels=['early','first','old','cross','roll','disrupted']; starts=[17,97,609,561,561,97]
rand=random.Random(851077);order=list(range(540));rand.shuffle(order)
conditions=[];marks=[]
for row in (origin/'ratings.txt').read_text().splitlines():
    start,*triples=row.split();assert int(start)==len(marks)+1 and len(triples)==9 and all(len(x)==3 for x in triples)
    marks.extend(''.join(triples))
    section=list(range(5))*5+[5,5];rand.shuffle(section);conditions.extend(section)
assert len(marks)==540 and set(marks)==set('012X')
printed=(origin/'sheet.txt').read_text().splitlines()
with (origin/'key.tsv').open() as inp:key=list(csv.DictReader(inp,delimiter='\t'))
assert len(set(x['seed'] for x in key))==len(key)==len(printed)==540
groups={k:[] for k in labels};changed=0;half=[[],[]];seen_roll=set()
for idx,(u,a,mark,display,k) in enumerate(zip(order,conditions,marks,printed,key,strict=True)):
    cat=labels[a];pos=starts[a];s=text[0][u][pos:pos+32];assert len(s)==32
    if cat=='roll':
        assert s[:16]==roll[u][:16];seen_roll.add(u);changed+=int(s!=roll[u]);s=roll[u]
    if cat=='disrupted':
        indices=[j for j,c in enumerate(s) if 0x3400<=ord(c)<=0x9fff]
        shuffled=[s[j] for j in indices]; random.Random(6002001+u).shuffle(shuffled)
        tmp=list(s)
        for j,c in zip(reversed(indices),shuffled):tmp[j]=c
        assert sorted(s)==sorted(tmp);s=''.join(tmp)
    assert display==f'{idx+1:03} '+s.replace('\n','⏎')
    ready=int(mark=='2');stuck=int(mark=='X');ordinal=int(mark) if not stuck else 0
    rep=sum(echoes(s))/29
    expected=[str(idx+1),str(850001+u),cat,mark,str(ready),num(rep),display[4:]]
    assert list(k.values())==expected
    if not groups[cat] and cat=='old':check(363,f'old {mark} {display}')
    groups[cat].append([ready,ordinal,stuck,rep])
    if a!=5:half[idx//270].append([ready,ordinal])
assert seen_roll==set(roll)
say('PASS 540 distinct seeds, ordered randomized assignments, 20 balanced sets of 27, 32 chars from specified positions, disruptions, masked sheet, locked marks and key exactly replayed.')
for j,name in enumerate(labels):
    z=t.tensor(groups[name]).T;groups[name]=z;n=z.shape[1];a,b,c,d=z
    check(321+j,f'{name} {n} {int(a.sum())}/{n} {int((b==1).sum())} {int((b==0).sum())} {int(c.sum())} {num(b.mean())} {num(d.mean())} {int(a[:n//2].sum())} {int(a[n//2:].sum())}')
check(327,f'roll twin text changed vs its unshown stock twin, 16 post-cut draws: {changed} of {len(roll)}')
sens=ci(331,groups['first'][1],groups['disrupted'][1],fresh=True)
old=ci(335,groups['old'][0],groups['early'][0],fresh=True)
ci(338,groups['old'][2],groups['early'][2]);ci(343,groups['old'][2],groups['first'][2])
cross=ci(350,groups['cross'][0],groups['roll'][0],fresh=True)
auc=statistics.mean(float(a>b)+.5*(a==b) for a in groups['old'][3].tolist() for b in groups['early'][3].tolist())
check(367,'repeat-only arm AUC (higher in first named) old early '+num(auc))
say('Verifier technical note 2026-12-25: first audit.py run stopped at drift mean on integer counts; recast to double and reran the tabulation. No change of data, estimands or gates. Prereg deviations: none.')
drift=dt(half[1]).mean(0)-dt(half[0]).mean(0)
check(328,'real rows second half minus first half score: '+num(drift[1],True))
check(329,'real rows second half minus first half ready: '+num(drift[0],True))
power_gate=sens[0]>=.40 and sens[1]>0
read_age=old[0]<=-.10 and old[2]<0;read_cut=cross[1]>-.20
p_read=power_gate and read_age and read_cut
say('Read sensitivity',power_gate,'aged loss',read_age,'crossing lower bound',read_cut)
outcomes=[p_ref,p_cut,p_age,p_read];check(373,'Registered P1 REFILL, P2 CUT, P3 AGE, P4 READ: '+str(outcomes));check(374,f'D85 PARTIALLY SUPPORTED {sum(outcomes)}/4')
# Extra power diagnostic. Not a model result or a change to the original rule.
# Enumerate independent binomial counts at a hypothetical early .20 vs late .10;
# for each, use the exact conditional infinite-resample percentile bootstrap.
def pmf(p):return [math.comb(100,k)*p**k*(1-p)**(100-k) for k in range(101)]
earlyP=pmf(.20);lateP=pmf(.10);distributions=[pmf(k/100) for k in range(101)]
# q(old - early < 0) = sum_j p(early=j) p(old<j)
import itertools
lt=[[0.]+list(itertools.accumulate(pm))[:-1] for pm in distributions]
pass_prob=detect=0.
for early_n,pe in enumerate(earlyP):
    for late_n,pl in enumerate(lateP):
        if sum(a*b for a,b in zip(distributions[early_n],lt[late_n]))>.975:
            detect+=pe*pl
            if early_n-late_n>=10:pass_prob+=pe*pl
say('Verifier power illustration only, independent binomial 100 per arm with true ready .20 -> .10, exact percentile limit: P(upper CI below zero)',num(detect),'P(also point loss >=0.10)',num(pass_prob))
say('This hypothetical calculation does not model reader dependence. Large-disruption sensitivity is not validation for subtle losses. Observed +0.04000 [-0.07000, +0.15000] is not equivalence. Stuck is a secondary local result, not a global coherence rating.')
say('Controls: equal visible length, matched seeds with/without pointer, same-prefix rolling/pruning and matched endpoint, independent-seed balanced readings with disruption and drift checks. Does not test a lifetime of rolling or whole-poem sense.')
assert sha(Path('PREREG.md')) in orig
wd=sha(weights/'model.safetensors');assert wd in replay
say('D85-v verification PASS; weight sha256 unchanged',wd)
f.close()
