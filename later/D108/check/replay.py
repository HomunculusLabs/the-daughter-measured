"""D108-v read-only replay, no worker imports. Run via campaign dpy from this directory."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import hashlib, csv, json, collections
base = Path.cwd()
assert base.name=='20261227-burn-D108-v' and __debug__
d=base.with_name('20261227-burn-D108'); old=base.with_name('20261224-wave3-D24'); prev=base.with_name('20261225-burn-D24-reread')
sys.path.insert(0,str(base.parents[1]/'tools'))
from common import load, WDIR
import torch

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def get(p): return json.loads(p.read_text())
def ledger(p): return list(csv.DictReader(p.read_text().splitlines(),delimiter='\t'))
w=Path(WDIR)/'model.safetensors'; expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
meta=get(d/'manifest.json')
print('D108-v weights at start',sha(w),flush=True)
assert sha(w)==expected==meta['weights_start']==meta['weights_end']
m=load(threads=1); assert torch.get_num_threads()==meta['threads']==1 and m.embed.device.type==meta['device']=='cpu'
print('cpu threads=1, torch',torch.__version__, 'prior',meta['torch'],flush=True)

# Do NOT change _scores. Independently reconstruct pre-copy logits from cached
# attention and MLP activations on each prefix. Compare full stock probabilities
# to the mixture of this vocabulary-only distribution with the stock copy mass.
@torch.inference_mode()
def both(ids):
    c={}; stock=m.forward(ids,cache=c); x=m.embed[ids]
    norm=lambda z: torch.rsqrt((z*z).mean(dim=-1,keepdim=True)+1.e-6)*z
    for l in range(m.c['layers']):
        u=norm(x); block=f'layers.{l}.'
        for i in range(m.c['heads']):
            h=block+f'heads.{i}'
            x=x+((c[h]@u)@(m.W[h+'.v'].T@m.W[h+'.o'].T))
        x=x+c[block+'mlp']@m.W[block+'second'].T
    raw=norm(x)@m.unembed.T+m.W['bias'][:ids.shape[1]]
    mass=c['copy']; direct=raw.softmax(-1)*(1-mass.sum(-1,keepdim=True))
    total=torch.scatter_add(direct,2,ids.unsqueeze(1).expand_as(mass),mass)
    return stock,raw,mass,(total-stock.exp()).abs().max().item(),len(c)-1

def show(t): return t.replace('\n','⏎')
def draw(logits,g,temp=.85):
    z=logits/temp; z[1]=-torch.inf
    return torch.multinomial(z.softmax(-1),1,generator=g).item()

def actual(seed,arm):
    if arm=='ON': return show(m.generate('~',80,temperature=.85,seed=seed))
    ids=m.encode('~'); gen=torch.Generator().manual_seed(seed)
    for _ in range(80):
        raw=both(torch.tensor([ids]))[1]; ids.append(draw(raw[0,-1],gen))
    return show(m.decode(ids))

s,raw,mass,e,prior=both(torch.tensor([m.encode('~我愛你。我愛你。')]))
assert mass.sum().item()==meta['check']['stock_copy']>0 and prior==meta['check']['equal_cached_prior']
assert meta['check']['off_copy']==0.0
print('Stock cache control',mass.sum().item(),'prior channels',prior, 'OFF uses only vocabulary logits, no copy mass. Mixture error',e)

# Known sequence replay: the exact RNG choice from every prefix must be the
# following archived character. Causality gives equality of the entire draw by
# induction. Also run free generation from scratch on control, endpoints, poem.
worst=0.; checks=collections.Counter()
def replay(seed,arm,txt,group):
    global worst
    ids=m.encode(txt.replace('⏎','\n'))
    assert len(ids)==81 and ids[0]==m.id['~'] and 1 not in ids and show(m.decode(ids))==txt
    on,off,_,err,_=both(torch.tensor([ids[:-1]])); worst=max(worst,err)
    gen=torch.Generator().manual_seed(seed)
    for j,row in enumerate((on if arm=='ON' else off)[0]):
        val=draw(row,gen)
        assert val==ids[j+1], (group,seed,arm,j,val,ids[j+1])
        checks[group,arm]+=1
    if seed in [240001,810812001,810812120]: assert actual(seed,arm)==txt

fresh=get(d/'texts.json')
assert sorted(map(int,fresh))==list(range(810812001,810812121))
for key,row in fresh.items():
    assert set(row)=={'ON','OFF'}
    for a,t in row.items(): replay(int(key),a,t,'fresh')
assert checks['fresh','OFF']==checks['fresh','ON']==120*80
print('D108 fresh T=0.85 bare ~ + 80 each; seeds 810812001..810812120. Exact prefix RNG matches ON and OFF:',checks,'= 240/240 poems. Free generation at both endpoints also exact.',flush=True)
assert m.generate('~',80,temperature=.85,seed=20261227)+'\n'==(d/'poem.txt').read_text()
print('Date poem 20261227 stock exact',sha(d/'poem.txt'))

# Reconstruct the historical crossed benchmark from two sets of *raw* ballots.
# Identify old sides by their letter tags and their order, and match Astra by
# exact text, not by its saved key. Drop heat comparisons before counting.
assert sha(old/'sheet1.txt')==meta['D24_anchor']['source']
gen=torch.Generator().manual_seed(240024)
order=(240001+torch.randperm(180,generator=gen)).tolist(); off_first=torch.randint(2,(180,),generator=gen).tolist()
orig={}; bytext={}; matches={}; op_grades={}; op_votes={}
for j,block in enumerate((old/'sheet1.txt').read_text().rstrip('\n').split('\n\n')):
    num,*rows=block.splitlines(); assert num=='#'+str(j+1)
    seed=order[j]; orig[seed]=j+1
    if seed>240120: continue
    pair={}
    for side,row in enumerate(rows):
        tag,t=row.split('  ',1); a='OFF' if side!=off_first[j] else 'ON'
        replay(seed,a,t,'D24'); assert t not in bytext; bytext[t]=(seed,a); pair[tag]=a
    matches[j+1]=(seed,pair)
assert len(bytext)==240 and not set(bytext).intersection(t for pair in fresh.values() for t in pair.values())
assert orig[240001]==meta['D24_anchor']['pair']==5 and meta['D24_anchor']['seed']==240001 and meta['D24_anchor']['exact']==2
assert worst<1e-12
print('D24 main paired sheet matched from weights',len(bytext),'of 240; no D108 hits. Seed 240001 original pair 5: both sides also matched free generation. Max stock mixture abs error',worst)
for line in (old/'ratings1.txt').read_text().splitlines():
    n,win,a,b,reason=line.split(); key=int(n)
    if key not in matches: continue
    s,tags=matches[key]; op_votes[s]=tags[win]
    for arm,score in zip(tags.values(),[a,b],strict=True): op_grades[s,arm]=score
single={}; pair={}; as_grades={}; as_votes={}
for row in (prev/'singles.txt').read_text().splitlines():
    n,t=row.split(' ',1)
    if t in bytext: single[n]=bytext[t]
for row in (prev/'pairs.txt').read_text().splitlines():
    n,side,t=row.split(' ',2)
    if t in bytext: pair[n,side]=bytext[t]
assert len(single)==len(pair)==240
for k in range(1,13):
    for row in (prev/f's{k:02}.txt').read_text().splitlines():
        n,grade,cue=row.split()
        if n in single: as_grades[single[n]]=grade
    for row in (prev/f'p{k:02}.txt').read_text().splitlines():
        n,vote,*_=row.split()
        if (n,vote) in pair:
            s,a=pair[n,vote]; as_votes[s]=a
assert len(op_grades)==len(as_grades)==240 and len(op_votes)==len(as_votes)==120
hist=prev/'ledger.tsv'; assert sha(hist) in (d/'output.txt').read_text()
rows=[r for r in ledger(hist) if r['other']=='ON']
assert len(rows)==len({r['seed'] for r in rows})==120
for r in rows:
    seed=int(r['seed']); assert orig[seed]==int(r['orig'])
    for grades,votes,engine in [(op_grades,op_votes,'o'),(as_grades,as_votes,'n')]:
        assert r[engine+'grade']==grades[seed,'OFF']+grades[seed,'ON'] and r[engine+'c']==votes[seed]
print('D24 reread ledger main rows match raw source grades and votes:',len(rows),sha(hist))
out=(d/'output.txt').read_text()
for g,v,desc in [(op_grades,op_votes,'Opus paired'),(as_grades,as_votes,'Astra singleton grades then direct choice')]:
    good=sum(q=='2' for q in g.values()); votes=list(v.values()).count('OFF'); total=f'{desc} grade 2 {good}/240 ({good/240:.2%})'
    for a in ['OFF','ON']:
        count=sum(s=='2' for (_,x),s in g.items() if x==a); total+=f' {a} {count}/120 ({count/120:.2%})'
    total+=f' direct OFF {votes}/120 ({votes/120:.2%})'
    print(total); assert total in out
net=list(op_grades.values()).count('2')-list(as_grades.values()).count('2')
line=f'Historical crossed grade-2 difference = {net}/240 = {net*100/240:+.2f} pp; both readers picked same poem {sum(v==as_votes[s] for s,v in op_votes.items())}/120'
print(line); assert line in out
assert sha(w)==expected
print('D108-v after replay',sha(w),'unchanged. Model and archive checks PASS')
