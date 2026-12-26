"""Optional stimulus audit. No upstream scripts executed. Run using the supplied dpy wrapper."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import ast, gzip, hashlib, json, math, re
from collections import defaultdict
import torch
sys.path.insert(0, str(Path('../..').resolve()))
from tools.common import load, WDIR

old = Path('../20261224-wave4-D35')
d23 = Path('../20261224-wave3-D23')
d11 = Path('../20261224-wave2-D11')
reread = Path('../20261225-burn-D35-reread')
W = Path(WDIR, 'model.safetensors')
expected = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
log = []
def record(*args):
    line = ' '.join(map(str, args))
    print(line,flush=True); log.append(line)

def literal(src, key):
    nodes = ast.parse(src.read_text()).body
    return next(ast.literal_eval(node.value) for node in nodes if isinstance(node,ast.Assign) and getattr(node.targets[0],'id',None) == key)

def readgz(p):
    record('input',p,sha(p))
    with gzip.open(p,'rt', encoding='utf8') as f:
        return json.load(f)

# Reconstruct from closed lines. Only delimiters on the *first* line survive as commas.
closed = re.compile(r'([^~。，？！ \n]+)([~。，？！ \n])')
def extract(texts):
    pool = set()
    for poem in texts:
        spans=list(closed.finditer(poem))
        for i,j in zip(spans, spans[1:]):
            left,right = i[1],j[1]
            if '~' in poem[i.end(1):j.start()] or len(left)!=len(right) or not 4 <= len(right) <= 7: continue
            if len(set(left+right)) < 2*len(left): continue
            pool.add(left+(i[2] if i[2] in '？！，' else '。')+right+(j[2] if j[2] in '？！' else '。'))
    return pool

theme_src=old/'themes.py'
assert sha(theme_src) == 'c91b6b825a9410f5d368872cf8ef74f5e20ece30e867ddd9938ff996d5c54140'
first=literal(theme_src,'D23_THEMES'); last=literal(theme_src,'NEW_THEMES'); lex=first|last
exceptions=literal(theme_src,'NOT_THEME')
assert [(x,k[0],k[2]) for x,k in first.items()] == [(x,k[0],k[-1]) for x,k in literal(d23/'openings.py','THEMES').items()]

def targets(s):
    # Reject both character positions inside listed non-theme bigrams, independently of other words.
    drop = {j for i in range(len(s)-1) if s[i:i+2] in exceptions for j in (i,i+1)}
    cs = {c for i,c in enumerate(s) if i not in drop}
    return {name for name,(glyphs,_,_) in lex.items() if cs.intersection(glyphs)}

def score_all(m,cands):
    bylen = defaultdict(list)
    for c in cands: bylen[len(c)].append(c)
    score = {}
    for n,vs in sorted(bylen.items()):
        vs.sort()
        for off in range(0,len(vs),96):
            block = vs[off:off+96]
            ix = torch.tensor([[m.id[x] for x in '~'+v] for v in block])
            lp = m.forward(ix[:,:n])
            totals = lp[torch.arange(len(block))[:,None],torch.arange(n),ix[:,1:]].sum(dim=-1).tolist()
            score.update({s:math.exp(z/n) for z,s in zip(totals,block,strict=True)})
    assert all(0<v<1 for v in score.values()) and len(score)==len(cands)
    return score

def select(pool, groups, blocklist, scores, flags):
    out = {}; taken=set(blocklist)
    ordered = sorted(pool,key=lambda s:(-scores[s],s))
    parts={s: set(re.findall(r'[^，。？！]+',s)) for s in ordered}
    def stream(theme):
        for s in ordered:
            if theme in flags[s] and not parts[s].intersection(taken):
                taken.update(parts[s]); yield s
    for themes in groups:
        it = {t:stream(t) for t in themes}
        for i in range(1,21):
            for name,itr in it.items(): out[name,i]=next(itr,None)
    return out

def earlier(p, token, n):
    rows = (p/'output.txt').read_text().split(token,1)[1].splitlines()[2:2+n]
    return [s.split()[-1] for s in rows]

@torch.inference_mode()
def run():
    record('D35-reread-v | OPTIONAL UPSTREAM AUDIT | archived stimuli, not a new read or yield experiment')
    record('before model.safetensors',sha(W)); assert sha(W)==expected
    m=load(threads=1)
    assert torch.get_num_threads()==1 and all(t.device.type=='cpu' for t in m.W.values())
    record('CPU, torch threads',torch.get_num_threads())
    assert m.generate('~',80,temperature=.85,seed=20261225)+'\n'==(reread/'poem.txt').read_text()
    record('Ritual 20261225 reproduced, sha256',sha(reread/'poem.txt'))
    a=readgz(d23/'poems2.json.gz')
    corp={'ON':a['bare'], 'OFF':readgz(old/'poems-off.json.gz')['off']}
    corp['R1']=readgz(old/'poems2-on-0.json.gz')['texts']
    for k in range(4): corp[f'R3.{k}']=readgz(old/f'poems2-off-{k}.json.gz')['texts']
    # Restore archived seed settings for first and last poem per corpus. Locally mask only pointer scores.
    orig = m._scores
    def no_copy(x,name,index):
        u=orig(x,name,index)
        return torch.full_like(u,-torch.inf) if name=='pointer' else u
    for name,poems in corp.items():
        assert len(poems)==9600 and all(p.startswith('~') and len(p)==81 for p in poems)
        seed0 = 260000 if name in ('ON','OFF') else 300000+(int(name[-1])*9600 if '.' in name else 0)
        on=name in ('ON','R1')
        try:
            if not on: m._scores=no_copy
            for i in [0,len(poems)-1]: assert m.generate('~',80,temperature=.85,seed=seed0+i)==poems[i],(name,i)
        finally:
            if '_scores' in m.__dict__: del m._scores
        record(name,'pointer',('on' if on else 'off'),'poems',len(poems),'first/last regenerated OK',seed0,seed0+i)
    Op=literal(d23/'openings.py','OPENINGS')
    starts=['~'+x for sub in Op.values() for xs in sub.values() for x in xs for _ in range(80)]
    banned=set()
    for prompt,p in zip(starts,a['steered'],strict=True):
        assert p.startswith(prompt)
        banned.update(x[1] for x in closed.finditer(p) if x.start()<len(prompt))
    record('D23 blocked lines',len(banned));assert len(banned)==2154
    big=sum([corp[f'R3.{k}'] for k in range(4)],[])
    corp['R2']=corp['R3.0']; corp['R3']=big; corp['HALF']=corp['OFF'][:4800]
    assert len(big)==38400 and big[:9600]==corp['R2']
    record('R1 on',len(corp['R1']),'R2 off',len(corp['R2']),'R3 off',len(big),'R2 exact prefix')
    book=earlier(d11,'THE FRESH BOOK',60)
    raw={k:extract(corp[k]) for k in ['ON','OFF','HALF','R1','R2','R3']}
    flags={s:targets(s) for s in set.union(*raw.values())}
    pools={k:{c for c in v if flags[c]} for k,v in raw.items()}
    for k,v in pools.items(): record(k,'candidates by theme',*[sum(t in flags[c] for c in v) for t in lex])
    scores=score_all(m,set.union(set(book),*pools.values()))
    record('Distinct candidates scored with intact model including BOOK',len(scores))
    got={}
    for name,pool in pools.items():
        sections=[first,last] if name in ('ON','OFF') else [first] if name=='HALF' else [lex]
        picks=select(pool,sections,banned if name in ('ON','OFF','HALF') else set(),scores,flags)
        for (t,j),c in picks.items():
            arm=name if name.startswith('R') else name+('6' if t in first else '5')
            got[arm,t,j]=c
    for j,c in enumerate(book,1): got['BOOK','any',j]=c
    assert [got['ON6',t,j] for t in first for j in range(1,21)]==earlier(d23,'ALL PICKS — FW',120)
    out=(old/'output.txt').read_text(); printed={}
    for sec in out.split('ALL PICKS — ')[1:]:
        name=sec.split(',')[0]
        for line in sec.splitlines()[2:]:
            if not line.strip(): break
            t,rest=re.split(' +(?=\\d)',line.strip(),maxsplit=1)
            parts=rest.split()
            if parts[-1]=='empty':
                for j in range(int(parts[0]),int(parts[2])+1): printed[name,t,j]=None
            else:
                j=int(parts[0]); c=parts[4]; printed[name,t,j]=c
                assert parts[3]==f'{scores[c]:.3f}',(name,t,j,parts[3],scores[c])
    assert got.keys()==printed.keys() and len(got)==1280
    diff=[(k,got[k],v) for k,v in printed.items() if got[k]!=v]
    assert not diff,diff[:5]
    record('All ranked slots reproduced:',len(got),'including',sum(x is None for x in got.values()),'empty; D11 printed BOOK 60 in order, D23 original ON6 120 in order, all reported confidence scores match')
    for s,file,seed in [(1,'sheet.txt',35),(2,'sheet2.txt',135)]:
        texts=sorted({c for (arm,t,j),c in got.items() if c and arm.startswith('R')==(s==2)})
        perm=torch.randperm(len(texts),generator=torch.Generator().manual_seed(seed)).tolist()
        assert [f'{k} {texts[i]}' for k,i in enumerate(perm,1)]==[v for v in (old/file).read_text().splitlines() if v]
        record(file,len(texts),'reproduced incl order')
    assert sha(W)==expected
    record('after model.safetensors',sha(W),'unchanged')
    Path('upstream.txt').write_text('\n'.join(log)+'\n')

if __name__=='__main__': run()
