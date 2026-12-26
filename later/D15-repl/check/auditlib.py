"""Shared definitions of the independent verifier. No worker code imported."""
from pathlib import Path
import sys, gzip, hashlib, os, re, datetime
from collections import Counter
from itertools import pairwise
sys.dont_write_bytecode=True
root=Path(__file__).resolve().parent
assert root==Path.cwd()
ref=root.parent/'20261224-wave2-D15'
rep=root.parent/'20261225-burn-D15-repl'
home=Path('~/Projects/daughter-eim1')
weight=home/'weights/daughter-eim1/model.safetensors'
log=(rep/'output.txt').read_text()
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
startsha='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
mysha='5097f77435ef5202b36acd4feda324884205104bc1a793469805522cd82f60df'
def gate(stage):
    print(stage,datetime.datetime.now().astimezone().isoformat(),'weights sha256',sha(weight),'review PREREG sha256',sha(root/'PREREG.md'),flush=True)
    assert sha(weight)==startsha and sha(root/'PREREG.md')==mysha

def begin():
    gate('pre')
    sys.path.insert(0,str(root.parents[1]/'tools'))
    import torch
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.set_grad_enabled(False)
    from common import load
    try: model=load(threads=1)
    except Exception as exc:
        print('blocked:',exc,flush=True); raise
    print('load stock CPU',model.embed.device,model.embed.dtype,'threads',torch.get_num_threads(),'nice',os.getpriority(os.PRIO_PROCESS,0),flush=True)
    assert model.embed.device.type=='cpu' and model.embed.dtype==torch.float64 and torch.get_num_threads()==1
    return model

def read_corpus(which):
    if which=='new': data=gzip.decompress((rep/'fresh.txt.gz').read_bytes())
    else: data=(ref/which).read_bytes()
    fingerprint=hashlib.sha256(data).hexdigest()
    poems=data.decode().replace('⏎','\r').split('\n')
    assert poems.pop()==''
    poems=[s.replace('\r','\n') for s in poems]
    assert all(s.startswith('~') and len(s)==81 and '＊' not in s for s in poems)
    assert fingerprint in log
    print('corpus',which,len(poems),'bytes',len(data),'sha256',fingerprint,flush=True)
    return poems

# Classify by spelling suffix and exceptions, not by taking apart and reassembling medials.
def labels(s):
    form=s.lower().replace('ü','v').rstrip('12345')
    tone=int(s[-1]) if s[-1].isdigit() else 5
    cons=re.match('^[csz]h|^[bpmfdtnlgkhjqxrzcsh]',form)
    initial=cons.group() if cons else ''
    if form in {'ri','zhi','chi','shi','zi','ci','si'}: grp='tip'
    elif form in {'yu','ju','qu','xu'} or form.endswith('v'): grp='v'
    elif form=='ye' or form.endswith(('ie','ue','ve')): grp='ie'
    else:
        suffix=next(sfx for sfx in ('ang','eng','ing','ong','er','ai','ei','ui','ou','iu','ao','en','an','in','un','vn','a','o','e','i','u') if form.endswith(sfx))
        grp={'ui':'ei','iu':'ou','in':'en','un':'en','vn':'en','ing':'eng'}.get(suffix,suffix)
    return form,initial,tone,grp

def read_labels(m,icu=False):
    han=[c for c in m.vocab if '\u4e00'<=c<='\u9fff']
    if icu:
        import subprocess
        out=subprocess.run(['uconv','-x','Han-Latin; Latin-NumericPinyin'],input='\n'.join(han),text=True,capture_output=True,check=True)
        py=dict(zip(han,out.stdout.splitlines(),strict=True))
    else:
        py={c:s for c,s,more in (line.split('\t') for line in (ref/'pinyin.tsv').read_text().splitlines() if line and not line.startswith('#'))}
    assert set(py)==set(han) and len(han)==376
    parsed=[labels(py[c]) if c in py else (None,)*4 for c in m.vocab]
    import torch
    def code(vals):
        enc={v:i for i,v in enumerate(sorted(set(vals)-{None}))}
        return torch.tensor([enc.get(x,-1) for x in vals])
    codes=[code(p) for p in zip(*parsed)]
    assert codes[-1].max()==17
    return py,codes

def lines(m,poems):
    # Look up intervals between delimiters, ignore commas and blanks. Use
    # absolute indices throughout. First raw link is the U2 slot, even for repeats.
    ends=Counter(); raw=[]; keep=[]; pages=[]
    for num,s in enumerate(poems):
        spans=[]; per_poem={}; slots=[]
        for segment in re.finditer('[^~。？！\n]*[~。？！\n]',s):
            chars=[segment.start()+x.start() for x in re.finditer('[\u4e00-\u9fff]',segment[0])]
            if chars:
                ends[m.id[s[chars[-1]]]]+=1
                spans.append(chars)
            if segment[0][-1]=='~':
                slots.extend(pairwise(spans)); spans=[]
        slots.extend(pairwise(spans))
        for left,right in slots:
            a,b=m.id[s[left[-1]]],m.id[s[right[-1]]]
            raw.append((num,a,b))
            if a!=b: per_poem.setdefault(tuple(sorted([a,b])),(num,a,b))
        keep.extend(per_poem.values())
        if slots:
            left,right=slots[0]
            pages.append((m.encode(s[:right[-1]]),left[-1],right[-2] if len(right)>1 else None))
    print('parsed lines',ends.total(),'raw',len(raw),'distinct unequal',len(keep),'U2 pages',len(pages),flush=True)
    return ends,raw,keep,pages

def rng(seed):
    import torch
    return torch.Generator(device='cpu').manual_seed(seed)

def comp(s):
    print(s,'MATCH' if s in log else 'CHECK',flush=True)
    if s not in log: mismatches.append(s)
mismatches=[]
