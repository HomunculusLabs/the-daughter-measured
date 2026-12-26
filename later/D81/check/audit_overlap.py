"""D81-v: detect any actual recycled seeds or records; inspect adjacent conditioning. Run via dpy."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import gzip,json,hashlib,itertools,re,os,time
from collections import defaultdict,Counter
sys.path.insert(0,str(Path.cwd().parents[1]))
log=Path('overlap.log').open('w',buffering=1)
def report(*s):print(*s,file=log);print(*s,flush=True)
try:
    from tools.common import load,WDIR,torch
    w=Path(WDIR)/'model.safetensors'; before=hashlib.sha256(w.read_bytes()).hexdigest()
    assert before=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    model=load(threads=1)
except Exception as exc:
    report('blocked:',exc);raise
assert torch.get_num_threads()==1 and os.nice(0)==15
report('Seed-collision audit stock start',before)
base=Path('..');d42=base/'20261224-wave5-D42'; d51=base/'20261225-wave7-D51'; child=base/'20261225-burn-D81'
old=defaultdict(list); new=defaultdict(list)
for dst,f,first in [(old,d42/'poems-on.jsonl.gz',4200001),(old,d42/'poems-fresh-on.jsonl.gz',4210001),(old,d51/'poems-fresh.jsonl.gz',5100001),(new,child/'stock.jsonl.gz',81000001)]:
    with gzip.open(f,'rt') as input_file:
        for i,string in enumerate(input_file):dst[json.loads(string)].append(first+i)
oldseeds=set(itertools.chain.from_iterable(old.values()));newseeds=set(itertools.chain.from_iterable(new.values()))
report('Discovery vs D81 seeds',len(oldseeds),len(newseeds),'intersect',len(oldseeds&newseeds),'unique texts',len(old),len(new));assert not oldseeds&newseeds
same=sorted(set(old)&set(new));report('Exact common texts',len(same))
row=set('音君心新今金盡雲琴親信尋'); punctuation=re.compile(r'[。？！\n]'); remove=str.maketrans('','','， ')
def adjacent(text):
    stanzas=text.translate(remove).split('~')[1:]
    for ix,stanza in enumerate(stanzas):
        fields=punctuation.split(stanza)
        if ix==len(stanzas)-1:fields.pop()
        for a,b in itertools.pairwise(q[-1] for q in fields if q):yield a,b
for text in same:
    for seed in old[text]+new[text]:assert model.generate('~',80,.85,seed)==text
    keep={frozenset([a,b]) for a,b in adjacent(text) if a!=b}
    report('Independent exact stock replays for collision',old[text],new[text],repr(text),'kept dyads',len(keep),'row 108 hits',sum(g<=row for g in keep))
counts=Counter()
for text,keys in new.items():
    n=len(keys)
    for a,b in adjacent(text):
        if a not in row:continue
        counts['all']+=n
        if a==b:counts['self']+=n
        elif b in row:counts['hit']+=n
report('Extra denominator check: before filtering, among all within-stanza adjacent pairs starting in 108',dict(counts),f"other member {100*counts['hit']/counts['all']:.3f}%; among non-identical ones {100*counts['hit']/(counts['all']-counts['self']):.3f}%. Brief rate instead uses retained alternative-eligible anchors.")
assert counts['all']-counts['self']==28317 and counts['hit']==831
assert hashlib.sha256(w.read_bytes()).hexdigest()==before
report('Overlap check PASS; stock unchanged',before,time.strftime('%F %T %Z'))
