"""Final text-only checker. Validates numeric coverage and that every anchor resolves."""
from pathlib import Path
import re,hashlib,datetime
H=Path.cwd();X=H.parent/'20261225-wave7-D49';V=Path('~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1'); N=V/'Briefs/D49 - steering her into rhyme.md'
W=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
log=(H/'output.txt').read_text(); brief=(H/'brief.md').read_text(); idx=(H/'index_line.txt').read_text()
assert sha(N) in log and sha(X/'output.txt') in log and sha(H/'PREREG.md') in log and sha(W) in log
assert 'PASS numerical reconstruction' in log and 'P1=False P2=True P3-as-coded=True P3-ABC=True: PARTIALLY SUPPORTED 2 of 3' in log
assert len(idx.splitlines())==1 and 'PARTIALLY SUPPORTED' in idx and N.stem in idx
paths={'N':N,'O':X/'output.txt','P':X/'PREREG.md','queue.md':H.parent.parent/'queue.md'}
for f in ('reading','curve','streak','replay','sensitivity','provenance'):
    p=H/(f+'.txt');paths[f]=p;assert sha(p) in log and all(f'{p.name}:{i} {x}' in log for i,x in enumerate(p.read_text().splitlines(),1))
for f in ['analyze.py','extra.py','report.py','steer.py','crosscheck2.py','output-first-unblinding.txt','crosscheck.txt','crosscheck2.txt']:paths[f]=X/f
refs=re.compile(r'(?<!\w)('+'|'.join(map(re.escape,paths))+r'):(\d+(?:[–,]\d+)*)'); anchors=[]
for a in refs.finditer(brief):
    p=paths[a[1]]; maxline=len(p.read_text().splitlines())
    for pair in a[2].split(','):
        u=pair.split('–'); assert 1<=int(u[0])<=int(u[-1])<=maxline,a[0]
        assert all(i in log for i in u)
    anchors.append(a[0])
pat=re.compile(r'[+-]?\d+(?:,\d{3})*(?:\.\d+)?(?:e[+-]\d+)?%?')
def tokens(t):return pat.findall(re.sub(r'(?<=\d)(?:-|\.\.)(?=\d)',' ',t))
have=set(tokens(log));have|={x.lstrip('+-') for x in have};have|={x.rstrip('%') for x in have}
res=[datetime.datetime.now().astimezone().isoformat(),'Main source fingerprints and embedded component logs match; final live model sha256 '+sha(W),'References checked: '+str(len(anchors))+' '+', '.join(anchors)]
for name,t in [('brief.md',brief),('index_line.txt',idx)]:
    # exempt section IDs, linked path, date and file names, check references above
    cleaned=re.sub(r'\[\[.*?\]\]|20261225-(burn-D49-audit|wave7-D49)|2026-12-25|\b(?:D|P|E|S)\d+\b|crosscheck2\.py','',refs.sub('',t))
    nums=tokens(cleaned);missing=sorted(set(nums)-have); literal=[x for x in nums if x not in log]
    res.append(f'{name}: numeric occurrences {len(nums)}, distinct {len(set(nums))}, missing tokens {missing}, missing literals {literal}');assert not missing and not literal,res[-1]
res.append('PASS: traceability, link, anchors and one-line index; not a certification of masking or semantic quality.')
(H/'verify.txt').write_text('\n'.join(res)+'\n');print(*res,sep='\n')
