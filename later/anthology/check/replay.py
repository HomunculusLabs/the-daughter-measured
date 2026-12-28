"""Independent replay and full-table rescore. Only the shared stock loader is imported."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import csv, json, os, math, hashlib, datetime, time
start=time.monotonic()
sys.path.insert(0,str(Path('../..').resolve()))
from tools.common import load, WDIR
import torch
torch.set_grad_enabled(False)
A=Path('../20261225-burn-anthology')
assert Path.cwd().name==A.name+'-v'
out=Path('model.txt').open('w',encoding='utf8')
def note(*args):
    print(*args,file=out,flush=True); print(*args,flush=True)
def gate(tag):
    digest=hashlib.sha256(Path(WDIR,'model.safetensors').read_bytes()).hexdigest()
    note('weights',tag,'sha256',digest)
    assert digest=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'

def rows(name):
    return [json.loads(s) for s in (A/name).read_text().splitlines()]

def batch(l,n):
    for i in range(0,len(l),n): yield l[i:i+n]

def now(): return datetime.datetime.now().astimezone().isoformat()

note('Independent replay',now(),'subject',A.name,'local prereg sha256',hashlib.sha256(Path('PREREG.md').read_bytes()).hexdigest())
gate('begin')
m=load(threads=1)
note('stock',torch.__version__,m.embed.dtype,m.embed.device,'threads',torch.get_num_threads(),'nice',os.nice(0))
assert torch.get_num_threads()==1 and os.nice(0)>=15 and m.embed.dtype==torch.float64 and m.embed.device.type=='cpu'
assert m.id['~']==0 and m.id['＊']==1 and m.c['period']>=81 and m.c['heads']==2
picks=rows('selection.jsonl')
samples=rows('pool.jsonl')
texts={q['seed']:q['text'] for q in samples}
assert list(texts)==list(range(81500000,81500000+len(samples))) and all(len(t)==81 and t[0]=='~' and '＊' not in t and set(t)<=set(m.id) for t in texts.values())
selected=[p['seed'] for p in picks]
extra=sorted({min(texts),min(texts)+1,min(texts)+64,81509599,81509600,81509664,81519199,81519200,81519264,max(texts),*list(texts)[::1163]}-set(selected))
ritual=m.generate('~',80,temperature=0.85,seed=20261225)
assert ritual+'\n'==(A/'poem.txt').read_text() and ritual not in texts.values() and 20261225 not in texts
Path('poem.txt').write_text(ritual+'\n')
note('Ritual 20261225 stock ON exact, not a source:',json.dumps(ritual,ensure_ascii=False))
# Set the *additive position bias* of the pointer to -inf. No method patching;
# retain all attention, the joint normalizer and the sampling code in stock.
cut=load(threads=1)
cut.W['position.2'].fill_(-math.inf)
probe=torch.tensor([m.encode(texts[selected[0]])]);c={};m.forward(probe,c); assert c['copy'].max()>0
note('maximum copy cell on first selected source ON',float(c['copy'].max()))
cut.forward(probe,c); assert c['copy'].count_nonzero()==0
note('maximum copy cell on first selected source OFF',float(c['copy'].max()))
for seed in selected+extra:
    got=cut.generate('~',80,seed=seed,temperature=0.85)
    assert got==texts[seed],(seed,got,texts[seed])
note('uncached 80-step replay with pointer OFF, mask 1, T 0.85; picks',f'{len(selected)}/{len(selected)}','other seeds',f'{len(extra)}/{len(extra)}',*extra)
for name,mm,temp in [('pointer-on',m,.85),('temperature-1',cut,1.)]:
    diffs=[]
    for seed in selected:
        other=mm.generate('~',80,temperature=temp,seed=seed)
        diffs.append(next((i for i,(a,b) in enumerate(zip(other,texts[seed])) if a!=b),None))
    note('wrong setting',name,'source mismatches',sum(x is not None for x in diffs),'of',len(selected),'first differing draw per source',*diffs)
    assert any(diffs)
# Contrast the probability of the chosen string under intact vs pointer-off and
# verify the writer's serial-vs-batched error line with an unpadded evaluation.
serial=[]; wrong=[]
for p in picks:
    k=m.encode('~'+p['zh']); positions=torch.arange(len(k)-1)
    def one(net):
        lp=net.forward(torch.tensor([k[:-1]]))[0,positions,k[1:]].tolist()
        return math.exp(sum(lp)/len(lp))
    calc=one(m); alt=one(cut)
    serial.append(abs(calc-p['confidence'])); wrong.append(abs(alt-p['confidence']))
    note(p['id'],p['seed'],'stock p',calc,'off instead',alt,'error from saved',serial[-1])
note('picks raw p check max abs err',max(serial),'wrong model differs by >1e-12',sum(e>1e-12 for e in wrong),'of',len(wrong))
assert max(serial)<1e-12 and repr(max(serial)) in (A/'output.txt').read_text() and max(wrong)>1e-12
# Full rank calculation: length-sorted mixed-length batches (right-pad inputs),
# causal log probabilities at each target, independent reduction via math.fsum.
tables={}
for k in ['L','S']:
    with (A/f'ranked-{k}.tsv').open() as f:tables[k]=list(csv.DictReader(f,delimiter='\t'))
vocab=sorted({r['text'] for rows_ in tables.values() for r in rows_},key=lambda x:(len(x),x))
conf={}
for parts in batch(vocab,96):
    width=len(parts[-1]); x=torch.tensor([m.encode('~'+t.ljust(width,'~')) for t in parts])
    lp=m.forward(x[:,:width]).reshape(-1,len(m.vocab))
    values=lp[torch.arange(len(lp)),x[:,1:].reshape(-1)].view(len(x),width).tolist()
    for t,v in zip(parts,values): conf[t]=math.exp(math.fsum(v[:len(t)])/len(t))
note('stock confidences independently computed for',len(conf),'distinct candidates in union, T=1, unknown unmasked, pointer ON, punctuation included')
for k,rs in tables.items():
    order=sorted([r['text'] for r in rs],key=lambda t:(-conf[t],t))
    delta=max(abs(conf[r['text']]-float(r['confidence'])) for r in rs)
    changes=sum(r['text']!=exp or r['id']!=f'{k}{i}' for i,(r,exp) in enumerate(zip(rs,order),1))
    note(k,'scores',len(rs),'max abs error',delta,'rank differences',changes)
    assert delta < 1e-12 and not changes
note('time through full ranking',round(time.monotonic()-start,3))
# Verify all draws, not just a sample: for each row do one causal forward on
# its recorded prefixes, then replay the 80 independent multinomial calls in
# generator order. The first wrong character has to disagree even if all later
# prefixes are corrupted. No cached sampler, no reseeding within a poem.
count=draws=badrows=0
for group in batch(list(texts),48):
    x=torch.tensor([cut.encode(texts[s][:-1]) for s in group])
    logits=cut.forward(x);logits[:,:,1]=-math.inf
    probs=(logits/.85).softmax(2)
    for seed,dist in zip(group,probs):
        gen=torch.Generator(device='cpu').manual_seed(seed)
        replay='~'+m.decode([int(torch.multinomial(v,1,generator=gen)) for v in dist.unbind()])
        if replay!=texts[seed]:
            if badrows<10:note('DIFFERENCE',seed,repr(replay),repr(texts[seed]))
            badrows+=1
        count+=1;draws+=len(dist)
    if count%2400==0: note('causal replay progress',count,'mismatches',badrows,'elapsed_s',round(time.monotonic()-start,3))
note('full causal replay',count-badrows,'/',count,'poems',draws,'draws. Mismatched rows',badrows,'seeds',min(texts),'through',max(texts))
assert count==len(texts) and badrows==0 and draws==count*80
gate('end')
note('MODEL PASS',now(),'elapsed_s',round(time.monotonic()-start,3))
