"""Extract small display records and verify their probability accounting. Run with dpy."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import hashlib, json, math, os, unicodedata
from collections import Counter

ROOT = Path(__file__).resolve().parent
assert ROOT == Path.cwd()
sys.path.insert(0, str(ROOT.parents[1] / 'tools'))
from common import load, WDIR
import torch

D15 = ROOT.parent / '20261224-wave2-D15'
PIN = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
FILE = Path(WDIR) / 'model.safetensors'
SEEDS = range(20261225, 20261231)
N, TEMP, EPS = 80, .85, 1e-9

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(o): return json.dumps(o, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
def save(k, s): (ROOT / k).write_text(s, encoding='utf8')
def show(c): return {'\n':'⏎',' ':'␣'}.get(c, c)
def table(name):
    return [line.split('\t') for line in (D15 / name).read_text(encoding='utf8').splitlines() if line and not line.startswith('#')]

def dictionary(m):
    V, W = m.vocab, m.W
    assert len(set(V)) == len(V) == 384 and all(len(c)==1 for c in V)
    assert V[:2]==['~', '＊'] and m.c['layers']==2
    bias = W['bias']
    assert torch.equal(bias, bias[0:1].expand_as(bias))
    # Scale by the least frequent bin, independently of D17's total. One added count.
    entry = (bias[0] - bias.min()).exp()
    miss = float((entry - entry.round()).abs().max())
    assert miss < .01
    counts = (entry.round().long()-1).tolist()
    zeros = [c for c,n in zip(V,counts) if not n]
    print('EIM-1 | layers',m.c['layers'],'| vocabulary',len(V),'bias rows',len(bias),'identical')
    print('D17 | exp(b − min b) rounded, minus 1 | max integer residual',miss)
    print(f'census {sum(counts):,} | ~ {counts[0]:,} | ＊ {counts[1]:,} | zero {len(zeros)}:', *zeros)
    assert sum(counts)==57330 and counts[0]==1689 and set(zeros)=={'貓','幸'}
    themes = {int(i):s for i,s in table('themes.tsv')}
    assert sorted(themes)==list(range(96))
    themes.update({24:'speech and knowledge',48:'names and associated images',63:'suffixes and particles',83:'frequent words, often about time (?)',84:'modern speech (?)',89:'home, household and street',94:'core lyric words (?)'})
    pinyin = {ch:[py]+alt.split() for ch,py,alt in table('pinyin.tsv')}
    assert set(pinyin)=={c for c in V if unicodedata.name(c, '').startswith('CJK UNIFIED')}
    D = W['descriptors']
    ON = D[:96] > .3
    assert bool(ON.any(1).all())
    ref = table('sheet.tsv')
    assert len(ref)==len(V)
    print(f'D15 + D29 | on > 0.3 | {len(themes)} tag rows | {int(ON.sum()):,} marks | {len(pinyin)} Han | {len(V)-len(pinyin)} other signs')
    print('D15 reference hashes:', *[f'{n}={sha(D15/n)}' for n in ('sheet.tsv','themes.tsv','pinyin.tsv')])
    for i in range(len(themes)):
        print('TAG', i, themes[i], ''.join(show(c) for j,c in enumerate(V) if ON[i,j]))
    # Both spaces are searched across ALL other tokens; not restricted to Han.
    def nearest(space):
        z = torch.nn.functional.normalize(space, dim=1)
        cos = z @ z.T
        out=[]
        for i in range(len(V)):
            ranked=sorted((j for j in range(len(V)) if i!=j), key=lambda j:(-round(float(cos[i,j]),12), j))
            out.append([[j, round(float(cos[i,j]), 5)] for j in ranked[:6]])
        return out
    combined, fixed = nearest(m.embed), nearest(D.T)
    out=[]
    for i,c in enumerate(V):
        tags=torch.where(ON[:,i])[0].tolist()
        rc, rn, rt, _ = ref[i]
        assert (rc,int(rn)-1,rt)==(show(c),counts[i],','.join(map(str,tags))), (c,ref[i])
        out.append(dict(c=c,n=counts[i],tags=tags,py=pinyin.get(c,[]),near=combined[i],fixed=fixed[i]))
    print(f'Census + on/off tags crosscheck with D15 sheet (−1): {len(out)}/{len(V)} PASS')
    return out, [themes[i] for i in range(len(themes))]

# Second calculation: no stock forward, _scores or scatter_add. Recompute the
# hidden state on all prefixes in one causal pass, then normalize each channel
# against a shared partition and reduce positions by one-hot matrix product.
def readout(m, ids):
    W, T = m.W, len(ids)
    word = W['input.word'].T[ids] + W['descriptors'].T[ids] @ W['input.meaning'].T
    def norm(a): return a * torch.rsqrt((a*a).mean(1,keepdim=True)+1e-6)
    def scores(a, key, h):
        q,k = a@W[key+'.q'].T, a@W[key+'.k'].T
        half = k.shape[1]//2
        delayed = torch.zeros_like(k)
        delayed[1:,:half] = k[:-1,:half]
        delayed[:,half:] = k[:,half:]
        s = q @ delayed.T / math.sqrt(k.shape[1]) + W['position.'+str(h)][:T,:T]
        return s.masked_fill(torch.ones_like(s,dtype=torch.bool).triu(1),-torch.inf)
    for layer in range(m.c['layers']):
        a = norm(word)
        base=f'layers.{layer}.'
        for h in range(m.c['heads']):
            key=base+f'heads.{h}'
            A = scores(a,key,h).softmax(1)
            word = word + (A @ (a @ W[key+'.v'].T)) @ W[key+'.o'].T
        word = word + (norm(word)@W[base+'first'].T).clamp_min(0) @ W[base+'second'].T
    a=norm(word)
    V=a@W['output.word'] + (a@W['output.meaning'])@W['descriptors']+W['bias'][:T]
    S=scores(a,'pointer',m.c['heads'])
    Z=torch.logaddexp(V.logsumexp(1), S.logsumexp(1))[:,None]
    base, pointer=(V-Z).exp(),(S-Z).exp()
    return base,pointer,base+pointer @ torch.nn.functional.one_hot(ids,len(m.vocab)).to(a.dtype)

@torch.inference_mode()
def main():
    print('Walk through her | card explainer | 2026-12-25 | runs/'+ROOT.name)
    print('weights SHA-256 start',sha(FILE),flush=True)
    assert sha(FILE)==PIN
    m=load(threads=1)
    print('stock load | torch',torch.__version__,'| threads',torch.get_num_threads(),'| device',m.embed.device,'|',m.embed.dtype,'| nice',os.nice(0))
    assert torch.get_num_threads()==1 and m.embed.device.type=='cpu'
    cards, themes=dictionary(m)
    poems=[]
    errors=Counter(); targets=Counter(); repeated=[]; nfirst=0; nsrc=0
    def err(k, v):
        v=abs(float(v)); assert math.isfinite(v) and v<EPS,(k,v)
        errors[k]=max(errors[k],v)
    print(f'{len(SEEDS)} bare ~ samples | temperature {TEMP} | {N} draws each | seeds {SEEDS[0]}–{SEEDS[-1]} | prompt step 0 (unscored)')
    for seed in SEEDS:
        text=m.generate('~',N,temperature=TEMP,seed=seed)
        assert len(text)==N+1 and text.startswith('~') and '＊' not in text
        ids=torch.tensor(m.encode(text))
        assert m.decode(ids.tolist())==text
        print('VERBATIM seed',seed,dump(text),flush=True)
        if seed==SEEDS[0]: save('poem.txt',text)
        direct, positions, total=readout(m,ids[:-1])
        assert float(positions.triu(1).sum())==0
        g=torch.Generator().manual_seed(seed)
        steps=[None]
        for t in range(1,N+1):
            # Only symbols 0..t-1 are fed to this call, including the prompt.
            prefix=ids[:t]; y=int(ids[t]); ch=text[t]
            cache={}; lp=m.forward(prefix[None],cache=cache)[0,-1]
            p=lp.exp(); copy=cache['copy'][0,-1]
            err('all probabilities', (p-total[t-1]).abs().max())
            err('position probabilities', (copy-positions[t-1,:t]).abs().max())
            err('sum to one', p.sum()-1)
            sources=sorted([[j,float(copy[j])] for j in range(t) if text[j]==ch], key=lambda pair:-pair[1])
            nsrc+=len(sources)
            cy=math.fsum(v for _,v in sources); py=float(p[y]); vy=float(direct[t-1,y]); gate=float(copy.sum()); share=cy/py
            assert 0<=share<=1 and 0<=cy<=gate+EPS<=1+EPS and py>0 and vy>0
            err('vocab + matching copies',vy+cy-py)
            err('sources by id',cy-copy[prefix==y].sum())
            if not sources:
                assert share==0 and ch not in text[:t]
                nfirst+=1
            elif cards[y]['py']:
                repeated.append((share,seed,t,ch))
            # The draw is on merged character probabilities, not the positions.
            lp[1]=-torch.inf
            sampling=(lp/TEMP).softmax(0)
            assert int(torch.multinomial(sampling,1,generator=g))==y
            j=int(copy.argmax())
            steps.append(dict(id=y,p=py,v=vy,k=cy,share=share,budget=gate,draw=float(sampling[y]),src=sources,peak=[j,float(copy[j])]))
            targets[ch]+=1
        high=max((t for t in range(1,N+1) if steps[t]['src'] and cards[steps[t]['id']]['py']),key=lambda t:steps[t]['share'],default=1)
        low=min((t for t in range(1,N+1) if steps[t]['src'] and cards[steps[t]['id']]['py']),key=lambda t:steps[t]['share'],default=1)
        for label,t in [('strongest',high),('weakest',low)]:
            s=steps[t]
            print(f'{seed} {label} repeated Han step {t} {text[t]} | share {100*s["share"]:.1f}% | all-pointer budget {100*s["budget"]:.1f}% | raw P {100*s["p"]:.2f}% | vocabulary {100*s["v"]:.2f}% | matching copy {100*s["k"]:.2f}% | draw {100*s["draw"]:.2f}% | sources',*[j for j,_ in s['src']])
        poems.append(dict(text=text,seed=seed,steps=steps,high=high,low=low))
    for i,card in enumerate(cards):
        card['sample']=targets[card['c']]
        print('CARD',i,show(card['c']),f'{card["n"]:,}',dump(card))
    for poem in poems:
        for t,s in enumerate(poem['steps'][1:],1):
            print('STEP',poem['seed'],t,show(poem['text'][t]),f'share {100*s["share"]:.1f}% budget {100*s["budget"]:.1f}%',dump(s))
    print(f'Stock replay {len(poems)}/{len(SEEDS)} exact | {sum(targets.values())} generated positions | {nfirst} first appearances with share 0 | {nsrc:,} matching sources | {len(targets)} distinct emitted tokens')
    print('independent readout and conservation max absolute error, limit',EPS)
    for k,v in errors.items(): print(k,format(v,'.12g'))
    print('repeated Han',len(repeated),'| >50%',sum(s>.5 for s,*_ in repeated),'| <10%',sum(s<.1 for s,*_ in repeated))
    print('contrast prediction:', 'SUPPORTED' if any(s>.5 for s,*_ in repeated) and any(s<.1 for s,*_ in repeated) else 'NOT MET')
    print('weights SHA-256 end',sha(FILE))
    assert sha(FILE)==PIN
    save('data.json',dump(dict(cards=cards,themes=themes,poems=poems,temp=TEMP)))
    print('data.json SHA-256',sha(ROOT/'data.json'))
    print('MODEL GATES PASS | weights unchanged')

if __name__=='__main__':
    with (ROOT/'model.log').open('w', encoding='utf8') as f:
        from contextlib import redirect_stdout
        with redirect_stdout(f): main()
    print('model.log + data.json + poem.txt ready; validated')
