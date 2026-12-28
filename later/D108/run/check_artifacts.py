"""Mechanical receipt check. No session calls, no credentials, no model loads or self-awarded review verdicts.
Use the campaign dpy. Parse displayed text (not key.json) and the ballots, compare to ledger and quoted numbers.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import csv, json, re, hashlib, datetime, subprocess
from collections import Counter, defaultdict
from itertools import product

assert __debug__ and Path.cwd()==Path(__file__).resolve().parent
out=Path('output.txt').read_text()
assert hashlib.sha256(out.encode()).hexdigest()=='c0b4bfd4c5b1aa2abc929e694e4c611cb5991bb3da8b6ef77f34878f44540769'
with Path('ledger.tsv').open() as f: ledger=list(csv.DictReader(f,delimiter='\t'))
lookup={(r['session'],int(r['id']),r['side']):r for r in ledger}
assert len(lookup)==len(ledger)==960
text=json.loads(Path('texts.json').read_text())
loc={poem:(s,k) for s,pair in text.items() for k,poem in pair.items()}
assert len(loc)==240
n=Counter(); good=Counter(); seen=defaultdict(set); votes={}; first=Counter(); checks=0
for path in sorted(Path('.').glob('r*/votes.txt')):
    directory=path.parent; ses=directory.name
    assert sorted(f.name for f in directory.iterdir())==['BRIEF.md','poems.txt','votes.txt']
    brief=(directory/'BRIEF.md').read_text()
    assert not re.search(r'\b(?:D108|D24|pointer|Opus|Astra|OFF|ON|prior rate|earlier score)\b',brief)
    cal='C' if 'Scored examples' in brief else 'U'
    paired='60 pairs' in brief
    cond=('P' if paired else 'S')+cal
    lines=(directory/'poems.txt').read_text().splitlines(); raw=path.read_text().splitlines()
    assert len(lines)==120 and len(raw)==(60 if paired else 120)
    groups=defaultdict(list)
    for line in lines:
        prefix,body=line.split('  ',1); ident,*tag=prefix.split(); item=int(ident)
        side=tag[0] if tag else '-'; s,a=loc[body]
        r=lookup[ses,item,side]; words=raw[item-1].split()
        col=int(side=='B'); mark=words[1+col]; cue=words[(4 if paired else 2)+col]
        assert (r['seed'],r['arm'],r['grade'],r['cue'],r['calibration'])==(s,a,mark,cue,cal)
        assert cue in body and words[0]==ident and r['book'][0]==cond[0]
        assert (s,a) not in seen[cond]; seen[cond].add((s,a)); groups[s].append(item)
        n[cond,mark,a]+=1; good[cond]+=mark=='2'; checks+=1
        if paired and side==words[3]:
            assert r['picked_arm']==a and (cal,s) not in votes
            votes[cal,s]=a; first[cal]+=side=='A'
    assert len(groups)==len(raw) and all(len(set(w))==1 and len(w)==(2 if paired else 1) for w in groups.values())
assert len(votes)==240 and all(len(v)==240 for v in seen.values()) and checks==960
print('Fresh grade rows checked by verbatim poem-to-text matching, no key:',checks)
for d in ('SU','PU','SC','PC'):
    h=[n[d,'0',a] for a in ['OFF','ON']]; z=good[d]
    print(d,'2s',z,'zeros OFF, ON',h)
    assert f'Cell {d} Astra: 0 broken, 1 almost, 2 reads well. All grade 2 {z}/240' in out
    cell=out.split('Cell '+d+' Astra:')[1].split('\n\n')[0]
    for a in ('OFF','ON'): assert f'{a} {[n[d,m,a] for m in "012"]}' in cell
for c in 'UC':
    y=sum(votes[c,s]=='OFF' for s in text); print(c,'OFF wins',y)
    assert f'{c} OFF {y}/120' in out
    diff=100*(good['P'+c]-good['S'+c])/240
    assert re.search(rf'H\[{c}\]\s+{re.escape(f"{diff:+.2f}")} ',out)
agr=sum(votes['U',s]==votes['C',s] for s in text); print('Same picks',agr)
assert f'Same choice U/C {agr}/120' in out
assert len(Path('index_line.txt').read_text().splitlines())==1
md=Path('brief.md').read_text()
assert md.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D108')
assert re.findall('^## .+$',md,flags=re.M)==['## Verified','## What it means','## Open questions']
assert len(json.loads(Path('followups.json').read_text()))<=2
for f in ('brief.md','index_line.txt','followups.json'):
    tokens=set(re.findall(r'D\d+|[+-]?\d+(?:\.\d+)?(?:/\d+|%)?',Path(f).read_text()))
    missing=[x for x in tokens if x not in out]
    print(f,'numeric tokens',len(tokens),'absent',missing)
    assert not missing
proc=subprocess.run(['sha256sum','~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'],capture_output=True,text=True,check=True)
assert proc.stdout.split()[0]=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
print('Model file unchanged. Mechanical checks complete.')
