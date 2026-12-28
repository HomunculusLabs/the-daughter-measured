"""D175-v static audit. Read-only, no worker imports or execution."""
from pathlib import Path
import re, json, hashlib

ROOT=Path(__file__).resolve().parent
A=ROOT.parent/'20261227-burn-D175'
D=ROOT.parent/'20261227-burn-D106'
MODEL=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
PIN='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
REG='c0d86db674406b69c7a7d10b91fa7fd174f36717372d22814c7f7692b0437120'
log=(A/'output.txt').read_text().splitlines()
old=(D/'output.txt').read_text().splitlines()
def row(i): return log[i-1]
def sha(b): return hashlib.sha256(b).hexdigest()
def digest(p): return sha(p.read_bytes())
def snapshot(): return {p.name:digest(p) for p in sorted(A.iterdir()) if p.is_file()}

def check():
    assert Path.cwd()==ROOT and digest(ROOT/'PREREG.md')==REG
    print('D175-v same-model checker, separate implementation | PREREG.md sha256',REG)
    print('D175 source file snapshot before verification:')
    snap=snapshot()
    for name,h in snap.items(): print(name,h)
    print('weights start sha256',digest(MODEL));assert digest(MODEL)==PIN
    print('D106 leads',digest(D/'leads.jsonl'),'stock daughter.py',digest(MODEL.parents[2]/'daughter.py'))
    for fn,ixs in [(MODEL,[2,275]),(D/'leads.jsonl',[3,276]),(A/'PREREG.md',[4,277]),(A/'analyze.py',[5,278]),(A/'leads.jsonl',[26]),(A/'poem.txt',[274])]:
        assert all(digest(fn) in row(i) for i in ixs)
    assert digest(D/'leads.jsonl') in old[19] and '+0.014056' in old[176] and '+0.603443' in old[176]
    print('D106',old[176])
    assert (A/'PREREG.md').stat().st_mtime < (A/'analyze.py').stat().st_mtime < (A/'leads.jsonl').stat().st_mtime < (A/'output.txt').stat().st_mtime < (A/'brief.md').stat().st_mtime
    # Recover pins from before fixture repair, not just the final digest.
    probe=(A/'probe-before-fix.txt').read_text().splitlines()
    raw=(A/'PREREG.md').read_text().split('## 2026-12-27 13:04')[0].rstrip()
    prefix=next((raw+'\n'*i for i in range(4) if sha((raw+'\n'*i).encode())==probe[3].split()[-1]),None)
    assert prefix
    print('Pre-note registration matches failed probe pin exactly:',sha(prefix.encode()))
    src=(A/'analyze.py').read_text();before=src.replace(snap['PREREG.md'],probe[3].split()[-1])
    found=False
    for oldexpect in ['.875','0.875','7/8']:
        back=before.replace('(0,.875,1,0)',f'(0,.875,{oldexpect},0)')
        if sha(back.encode())==probe[4].split()[-1]:
            print('Pre-note program matches after undoing only prereg pin and local59 expected H:',oldexpect,'-> 1',sha(back.encode())); found=True
    if not found: print('Pre-note program bytes not recovered; failed probe line:',probe[-1])
    print('Dated fixture note verified against chronology within archived files (not an external timestamp).')
    brief=(A/'brief.md').read_text(); index=(A/'index_line.txt').read_text(); extras=json.loads((A/'followups.json').read_text())
    assert re.match(r'---\ntags: \[daughter-eim1, brief, runner-astra\]\n---\n# D175',brief)
    assert re.findall('^## (.*)$',brief,re.M)==['Verified','What it means','Open questions']
    assert len(index.splitlines())==1 and len(extras)<=2 and all(set(e)=={'goal','title'} for e in extras)
    # Curated, per-claim evidence rows rather than a search for arbitrary substrings.
    links={'brief.md':{2:[1],4:[1],10:[10,11,12,13,26],14:[1,25,39,63,97,98,99],16:[12],18:[67,69,99],19:[68,70,100],21:[101,102,218,222],25:[12],27:[105],28:[107],29:[109],30:[111],32:[106,115,117,121,134,136,142,150],34:[12,13,211,212,213,215,226,228,280],36:[13,250,254,255,260,261,267,12],38:[12,34,48,54,55,56,57],40:[1,25,27,272],44:[37],48:[261]},'index_line.txt':{1:[1,54,99,101,115,117,255,280]},'followups.json':{2:[1,12,54,55,56,57],3:[1,12,13,235,261]}}
    tokens=r'D\d+|[+-]?\d+(?:\.\d+)?(?:e-?\d+)?(?:/\d+)?%?'
    total=0
    for f,bindings in links.items():
        count=0
        for ln,txt in enumerate((A/f).read_text().splitlines(),1):
            nums=re.findall(tokens,txt)
            if not nums: continue
            pool=bindings[ln]; observed=[]
            for token in nums:
                # Nonnegative values may be given unsigned in prose. Preserve all explicit signs.
                pattern=r'(?<![\d.])'+re.escape(token)+r'(?![\d.])'
                where=[i for i in pool if re.search(pattern,row(i))]
                assert where,(f,ln,token,pool)
                observed.append(token+'@'+','.join(map(str,where)))
            print(f+':'+str(ln),' '.join(observed)); count+=len(observed)
        total+=count;print('Mapped numeric occurrences (including IDs)',f,count)
    print('Total numeric occurrences mapped to D175/output.txt:',total,'missing 0')
    print('D175 registered cutoffs:',row(280));print(row(281))
    return snap

if __name__=='__main__': check()
