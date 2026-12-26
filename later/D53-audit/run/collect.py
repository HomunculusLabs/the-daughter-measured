"""Non-model provenance and number ledger. Run using dpy; run dir is the only writable location."""
import sys, datetime, hashlib, re, difflib, ast
sys.dont_write_bytecode=True
from pathlib import Path
D=Path('../20261225-wave7-D53'); note=Path.home()/'Documents/Main Vault/Briefs/D53 - what brings the cat.md'
O=(D/'output.txt').read_text().splitlines(); B=note.read_text().splitlines(); P=(D/'PREREG.md').read_text().splitlines(); A=(D/'analyze.py').read_text().splitlines(); X=(D/'extra.py').read_text().splitlines(); K=(D/'crosscheck.py').read_text().splitlines(); Q=Path('../../queue.md').read_text().splitlines()
weight=Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stamp(p):return datetime.datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat()
summary=[]
with open('output.txt','w') as log:
 def emit(*args):print(*args,file=log)
 emit('D53-audit | 2026-12-25 | run 20261225-burn-D53-audit | original runs/20261225-wave7-D53')
 emit('D53 O=output.txt, P=PREREG.md, A=analyze.py, X=extra.py, K=crosscheck.py, B=vault Briefs/D53 - what brings the cat.md, Q=queue.md. Source line anchors below; log sections above derived from independent code.')
 emit('PREREG before refinement sha 0f3b45acb10521458b1607bd284cea9bfc62bd49789dd3db3c9b4d385c32f11a; stock pre and post checked below.')
 for p in [Path('PREREG.md'),note,weight]+[D/name for name in ('PREREG-as-registered.md','PREREG.md','progress.log','analyze-as-found.py','analyze.py','extra.py','poems.jsonl.gz','odds.pt','output-first-run.txt','twins-double.jsonl.gz','twins.jsonl.gz','twins.pt','output-main-run.txt','extra-output.txt','output.txt','crosscheck.txt','verify.txt','poem.txt')]:
    emit(stamp(p),str(p.name),p.stat().st_size,'bytes',sha(p))
 assert sha(weight)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
 def flag(label,x):emit(label,':',x);return x
 flag('P starts with full as-registered byte stream',(D/'PREREG.md').read_bytes().startswith((D/'PREREG-as-registered.md').read_bytes()))
 org=(D/'analyze-as-found.py').read_text(); main=(D/'analyze.py').read_text()
 def funcs(s):return {n.name:ast.dump(n) for n in ast.parse(s).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
 a0,a1=funcs(org),funcs(main);flag('original functions or classes changed/deleted at recovery',[k for k in a0 if a1.get(k)!=a0[k]])
 flag('added at recovery',sorted(set(a1)-set(a0)))
 delta=list(difflib.unified_diff(org.splitlines(),main.splitlines(),n=0)); flag('lines removed or replaced, original side',[s for s in delta if s.startswith('-') and not s.startswith('---')]);flag('as-registered lines',len((D/'PREREG-as-registered.md').read_text().splitlines()))
 flag('empty first output',(D/'output-first-run.txt').stat().st_size==0);flag('twins byte equality',(D/'twins-double.jsonl.gz').read_bytes()==(D/'twins.jsonl.gz').read_bytes())
 flag('O starts with main',(D/'output.txt').read_bytes().startswith((D/'output-main-run.txt').read_bytes()));flag('O includes extra verbatim',(D/'extra-output.txt').read_bytes() in (D/'output.txt').read_bytes())
 cc=(D/'crosscheck.txt').read_text().splitlines();flag('K count AGREES',sum(s.startswith('AGREES') for s in cc));emit(cc[-1]);emit('verify.txt', (D/'verify.txt').read_text().splitlines()[-1]);emit('frontmatter:',*B[:7])
 for j in [1,12,28,31,32,43,46,48]:emit('progress.log:'+str(j),(D/'progress.log').read_text().splitlines()[j-1])
 for name in ('stock.log','swaps.log','audit.log','power.log'):
    f=Path(name)
    if f.exists():
        emit('\nDERIVED',name); text=f.read_text();emit(text.rstrip());summary.append(text)
    else:emit('PENDING',name)
 emit('\nTEXT AND NUMERIC PROVENANCE ONLY (not additional computations). Q53',Q[52]); emit('Index as found', (D/'index_line.txt').read_text().strip())
 # Map individual claims to the original results, not to arbitrary hits in the full file. Non-result metadata and thresholds are separated.
 refs={15:[100,141],16:[17,38],19:[7],21:[15,16],22:[15],23:[16],26:[128,129],28:[38],29:[38,39],35:[38],43:[38],46:[117],47:[38,100],48:[122],49:[210],50:[210,198],51:[77],52:[203],53:[31,170],54:[325,327],55:[327,248],56:[248],58:[123],59:[32],62:[341],63:[341],64:[345,344,86],65:[86],66:[56],67:[211],68:[211,212],69:[345,20],70:[20,21,22],71:[208,409],72:[409],75:[350,352],76:[358,359,356,357],77:[410],78:[353,354],79:[363,364],80:[247],81:[372],82:[128,180,407],83:[407],85:[308],87:[414],103:[372],105:[177],106:[141],111:[7],112:[129]}
 for i in range(5):refs[37+i]=[38+i,100+i,141+i]
 def nums(s):return re.findall(r'(?<![\d\w])\d+(?:\.\d+)?%?',s)
 def scrub(s):return re.sub(r'(?:\bD\d+\b|20261225-wave7-D53|2026-12-25)','',s)
 def has(s,q):return bool(re.search(r'(?<![0-9])'+re.escape(q)+r'(?![0-9]|\.\d)',s))
 numbers=set(); raw_miss=set();mapped_miss=[];derived_miss=[];unmapped=[]; test='\n'.join(summary)
 for no,s in enumerate(B,1):
    if no<=8:continue
    q=nums(scrub(s));numbers.update(q);tags=refs.get(no,[])
    if q:
        emit(f'B{no} -> O'+','.join(map(str,tags)),s)
        for a in q:
            if not has('\n'.join(O),a):raw_miss.add(a)
            if no in (109,113,117) or a in ('1.6','1.5','95%','1.25','98.75%','1','2','10','75','76'):continue
            if not tags:unmapped.append((no,a))
            if not any(has(O[k-1],a) for k in tags):mapped_miss.append((no,a))
            if not has(test,a):derived_miss.append((no,a))
 emit('B unambiguous numeric tokens absent as written in O (including recovery metadata)',sorted(raw_miss));emit('unmapped',unmapped,'anchor exceptions',mapped_miss,'not literal in derived logs',derived_miss)
 count=0
 for j in range(5):
    for k in [38+j,100+j,141+j]:
        ci=re.search(r'ratio (\d+\.\d+ \[.*?\])',O[k-1])[1];assert ci in B[36+j];count+=int(ci in test)
 emit('primary point+interval strings in independent logs',count,'/15');emit('B recovery 00:58 P161–166; 0 bytes metadata; 20261225 ritual. Thresholds P76–91; 95% printed as 95.00%; forecast P138 (not an outcome).')
 emit('Anchor lines for claims and constraints, by artifact. Printable spans indexed as source:start-end.')
 def emit_ranges(key,lines,spans,full=False):
    for h in spans.split():
        lo=int(h.split('-')[0]);hi=int(h.split('-')[-1]);emit(key+':'+h, lines[lo-1] if hi==lo else (('\n'.join(lines[lo-1:hi])) if full else lines[lo-1]+' … '+lines[hi-1]))
 emit_ranges('B',B,'11-17 15-17 19-29 21-27 24-25 28-29 31-33 35-43 37-41 43 46-56 46-48 49-52 53-56 58-59 61-72 62-65 64-66 67-72 69-70 74-83 75-79 75-78 79-80 81-83 85 87-88 91-99 94-99 98-99 103-104 105-106 108-117 111-116')
 emit_ranges('P',P,'15-24 20-24 38-45 47-57 52-57 59-64 66-74 76-91 77-84 78-84 82-84 86-91 93-103 115-125 138 148-158 148-160 155 159-160 161-166 167-175 161-178 167-178 182-209',True)
 emit_ranges('A',A,'49-53 200-229 213-229 248-251 303-331 313-332 329-331 339-351 339-363 354-363 367-371 386-389 396-414 451-465 455-465 475-486 511-526 547-555 579-585 587-617 587-593 600-617 632-645 681-705 681-685 693-705 716-723 727-745 748-766 785-803 806-834 837-863 875-903 906-917 919-925 979-987 1001-1004 1007-1038 1041')
 emit_ranges('X',X,'69-88 85-96 113-148 127-148 130-136 142-148 144-148 162-175 167-175 173-175 229-242');emit_ranges('K',K,'129-176 179-220 274-289')
 emit_ranges('O',O,'5-10 15-22 27 31-35 38-42 47-52 56 77 86 88-90 93-97 100-104 109-113 117 122-123 128-131 134-138 141-145 148 155 160 169-174 170-171 170 177-181 180 188-191 196-213 235-237 247-249 308 318-327 325-327 326-327 335-336 341-345 350-359 352-359 358 363-364 372-373 382-388 387-388 393 399-410 404-408 407 409-410 414',True)
 emit('also literal result anchors');
 for j in sorted({a for js in refs.values() for a in js}):emit(f'O{j}',O[j-1])
 emit('D52 O95',(Path('../20261225-wave7-D52/output.txt').read_text().splitlines()[94]));emit('D17 O221',(Path('../20261224-wave3-D17/output.txt').read_text().splitlines()[220]));emit('D36 O65',Path('../20261224-wave4-D36/output.txt').read_text().splitlines()[64]);emit('POST STOCK',sha(weight))
print('ledgers assembled: sections',len(summary),'primary',count,'unmapped',unmapped,'anchor exceptions',mapped_miss,'not literal in derived logs',derived_miss,'raw output misses',sorted(raw_miss))
