"""Provenance and line-specific receipt checks. Run via dpy after stock.py and analyze.py."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib,re,json
p=Path('../20261225-burn-D27-repl'); old=Path('../20261224-wave4-D27')
def sha(q): return hashlib.sha256(q.read_bytes()).hexdigest()
def file(q): return q.read_text(encoding='utf8')
o=file(p/'output.txt'); lines=['']+o.splitlines(); up=['']+file(old/'output.txt').splitlines()
report=[]
def log(*x): report.append(' '.join(map(str,x)))
log('D27-repl-v | independent audit | 2026-12-25 | candidate',p.name,'upstream',old.name)
for name in ['PREREG.md','SUPPLEMENT.md','brief.md','output.txt','index_line.txt','analyze.py','poem.txt']:
    digest=sha(p/name)
    assert digest in file(p/'verify.txt')
    log('candidate',name,digest)
for name in ['PREREG.md','stock.py','analyze.py','audit.py']:
    log('verifier',name,sha(Path(name)))
assert (p/'PREREG.md').stat().st_mtime_ns<(p/'replay.log').stat().st_mtime_ns<(p/'anchor.log').stat().st_mtime_ns<(p/'SUPPLEMENT.md').stat().st_mtime_ns<(p/'new-on.pt').stat().st_mtime_ns<(p/'fresh.log').stat().st_mtime_ns<(p/'results.log').stat().st_mtime_ns<(p/'delete.log').stat().st_mtime_ns
for name in ['replay','anchor','fresh','results','delete']:
    path=p/(name+'.log'); assert file(path) in o and sha(path) in o
    log('exact log in candidate output',name,sha(path))
for name in ['support.py','replay.py','fresh.py','analyze.py','collect.py','rotate.py','supplement.py','PREREG.md','SUPPLEMENT.md']:
    assert sha(p/name) in o
for path in sorted(p.glob('*.pt')):
    assert sha(path) in o
    log('saved tensor verified',path.name,sha(path))
for path in [old/'output.txt']+[old/('corpus-'+mode+'.txt.gz') for mode in ['on','off','free','held']]:
    assert sha(path) in o
    log('input verified',path.name,sha(path))
log('mtime order: PREREG < replay end < anchor end < SUPPLEMENT < new-on.pt < fresh end < results end < deletion end.')
log('Target: anchor PASS before fresh. Optional joint skipped: primary end',lines[326],'; cutoff from SUPPLEMENT.md 22:33 EST.')
log('Target: preliminary import failure was before model load; see import-error.log and DEVIATIONS.md.')
# Read through the output by field. A datum must occur on the specified lines with its own sign and precision.
num=re.compile(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?')
refs={2:[1,4],4:[1],8:[160,324,255,256,320],12:[1,17,50,80,93],14:[173,222,243],16:[324],18:[3],22:[244,255,256,259],23:[244,257,258,260],25:[267,266,264,261],27:[269,268,3,265,244,276,277],29:[324],31:[274,273,253,248],33:[280,281],34:[284,285,286,287],35:[290,291],39:[237],43:[315,345],44:[316,317],45:[318,319],46:[320,321],48:[322,319,321,237,341],50:[346,347,348,350],52:[324],54:[300,301,302,303,306,311,304],56:[1,298,124]}
indexref={1:[1,160,324,255,256,267,320]}
for fname,mp in [('brief.md',refs),('index_line.txt',indexref)]:
    raw=file(p/fname); count=0; grep=0
    assert ('REPLICATED' in raw and 'verdict: REPLICATED' in o)
    if fname=='index_line.txt': assert len(raw.splitlines())==1
    for i,l in enumerate(raw.splitlines(),1):
        nums=num.findall(l)
        if not nums: continue
        assert i in mp,(i,l)
        # Also audit numerical tokens in ids such as D27, wave4, H1 etc.
        trace=[]
        for x in nums:
            hits=[k for k in mp[i] if x in num.findall(lines[k])]
            assert hits,(i,x,l,mp[i])
            trace.append(x+':'+','.join(str(k) for k in hits)); count+=1
            grep+=int(x in o)
        log(fname,'line',i,'value:target_output_line',' '.join(trace))
    log(fname,'all numeric occurrences incl IDs',count,'greppable',grep,'contextual source match',count)
    assert grep==count
# Match the upstream D27 output for all anchor groups, independently of the embedded target strings.
uprefs=[[25],[25],[35],[35],[56],[58],[35],[53,52],[40],[212],[69],[72,71],[80],[89,90,91],[98,99],[117],[120,121,122,123],[124],[242,243]]
for i,idx in enumerate(uprefs,141):
    mine,theirs=lines[i].split(' | '); name,estimate=mine.split(' ',1)
    assert estimate+' MATCH'==theirs
    for value in estimate.split():
        assert any(value in num.findall(up[j]) for j in idx),(i,value)
    log('anchor',name,estimate,'D27-repl output',i,'D27 output',*idx)
log('anchor groups',str(len(uprefs))+'/'+str(len(uprefs)),'match upstream at declared precision')
log('Reported sample sizes: target old full replay',lines[50]); log('fresh engine stock check',lines[222]);log('worker rotation precision',lines[237],lines[341])
log('The following is independent verifier output, NOT the generation worker’s. Exact precision checks above belong to the worker.')
assert 'stock checks complete' in file(Path('stock.log')) and 'Independent recomputation finished.' in file(Path('recalc.log'))
log(file(Path('stock.log'))); log(file(Path('recalc.log')))
log('Worker weight hash vs live',sha(Path(common_weights:='~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')))
assert sha(Path(common_weights)) in o
log('All contextual receipts checked. Scope: ON/OFF every ordinary prefix, both edit sets, all new late rotations, all path counts; separate draw replay is a sample in each arm.')
Path('output.txt').write_text('\n'.join(report)+'\n')
for row in report:
    if 'occurrences incl' in row or 'match upstream' in row or 'All contextual' in row: print(row)
print('wrote output.txt',sha(Path('output.txt')))
