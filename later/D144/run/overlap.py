"""D144 output-only recount and exploratory overlap. No model access. Run via dpy after analyze.py."""
import csv, gzip, json, sys, re, hashlib, struct
from pathlib import Path
from collections import Counter
from itertools import groupby
sys.dont_write_bytecode=True
assert Path.cwd()==Path(__file__).resolve().parent
out=Path('output.txt'); marker=b'\nEXPLORATORY D144'
base=out.read_bytes().split(marker)[0]; text=base.decode()
assert 'VERDICT D144 ' in text and 'weights unchanged' in text

def sha(data): return hashlib.sha256(data).hexdigest()
for name in ('analyze.py','PREREG.md','freeze.json','prefixes.tsv','forced.tsv.gz','natural.tsv.gz'):
    assert sha(Path(name).read_bytes()) in text
freeze=json.loads(Path('freeze.json').read_text()); specs=freeze['specs']
vocab=json.loads((Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/config.json').read_text())['vocab']
assert [vocab[i] for i in (0,17,6,2)]==list('~ \n。')
wanted={'~':'Tilde',' ':'White','\n':'White'}

def index(header):
    return {name:[header.index(name+'_'+q) for q in 'TW'] for name in specs}
# The tsv files round-trip at float32; do not compare decimal-to-double approximations to a cutoff.
def call(row):
    return {name:tuple(floatvals>=par['cut'] for floatvals,par in zip((struct.unpack('f',struct.pack('f',float(row[k])))[0] for k in columns),specs[name]['pair'])) for name,columns in col.items()}

pages={}; nat=Counter(); both=Counter(); first=Counter(); group=Counter()
with gzip.open('natural.tsv.gz','rt') as f:
    raw=csv.reader(f,delimiter='\t'); col=index(next(raw))
    for i,row in enumerate(raw):
        seed,t,prev,cur=map(int,row[:4]); assert (seed,t)==(144270000+i//80,1+i%80)
        if t==1: pages[seed]='~'
        assert pages[seed][-1]==vocab[prev]; pages[seed]+=vocab[cur]
        hits=call(row)
        if t==1:
            if vocab[cur]=='我': first[hits['A'],hits['B']]+=1
            continue
        event=wanted.get(vocab[prev]); ch=vocab[cur]
        for name,pair in hits.items():
            for j,key in enumerate(['Tilde','White']):
                target=event==key and ch==specs[name]['ch']
                nat[name,key,'tp']+=target and pair[j]
                nat[name,key,'true']+=target
                nat[name,key,'called']+=pair[j]
        if ch=='我' and event:
            j=int(event=='White'); both[event,hits['A'][j],hits['B'][j]]+=1
            group[vocab[prev],hits['A'][j],hits['B'][j]]+=1
assert len(pages)==2048 and len(set(pages.values()))==2048 and i+1==163840
for name in specs:
    score=0
    for tag in ('Tilde','White'):
        tp,n,k=(nat[name,tag,key] for key in ['tp','true','called'])
        assert re.search(r'^H '+re.escape(name)+r' +'+tag+'→'+specs[name]['ch']+f' true={n} called={k} tp={tp} ',text,re.M), (name,tag,tp,n,k)
        score+=tp/(n+k)
    assert f'H macroF1 {name} {score:.5f} ' in text, (name,score)
with open('prefixes.tsv') as f:
    meta=list(csv.DictReader(f,delimiter='\t'))
assert len(meta)==len({s['seed'] for s in meta})==640
for k,row in enumerate(meta):
    prefix=pages[int(row['seed'])][:1+int(row['last_retained_index'])]
    assert int(row['number'])==k and sha(prefix.encode())==row['prefix_sha256']
    assert (prefix[-1]=='。')==(k%2==0)

swaps=Counter(); together=Counter(); count=0
with gzip.open('forced.tsv.gz','rt') as f:
    raw=csv.reader(f,delimiter='\t'); col=index(next(raw))
    for (p,ch),rows in groupby(raw,lambda a:(int(a[0]),a[1])):
        assert (p,ch)==(count//8,freeze['chars'][count%8]); count+=1
        signs={vocab[int(row[2])]:call(row) for row in rows}
        assert list(signs)==list('~ \n。')
        ok={}
        for name in specs:
            ok[name]=signs['~'][name]==(True,False) and signs[' '][name]==signs['\n'][name]==(False,True)
            swaps[name,ch]+=ok[name]
        if ch=='我': together[ok['A'],ok['B']]+=1
assert count==640*8
for (name,ch),n in swaps.items():
    assert re.search(r'^PAIR '+re.escape(name)+r' +'+ch+f' swap={n}/640 ',text,re.M),(name,ch,n)

def overlap(c):
    c=Counter(c)
    n=sum(c.values()); a=c[True,True]; b=c[True,False]; e=c[False,True]; d=c[False,False]
    assert a+b+e+d==n
    return f'both={a}/{n} ({a/n:.5f}) Aonly={b} Bonly={e} neither={d}'
lines=['EXPLORATORY D144 — 2026-12-27 see ADDENDUM.md; arithmetic recount and overlap only, primary decisions unchanged.',
       'primary output sha256 '+sha(base),'addendum sha256 '+sha(Path('ADDENDUM.md').read_bytes())+' overlap.py sha256 '+sha(Path('overlap.py').read_bytes()),
       f'RECOUNT PASS from tables: {len(pages)} poems; {len(specs)} detector pairs, all natural TP/calls/truth, macro F1, {len(meta)} prefix hashes, {len(swaps)} forced strict swap counts.',
       'Strict swaps for 我 on same prefixes: '+overlap(together)]
for tag in ('Tilde','White'):
    lines.append('Natural true '+tag+'→我: '+overlap({(a,b):n for (k,a,b),n in both.items() if k==tag}))
for c,tag in [(' ','space'),('\n','newline')]:
    lines.append('Natural true '+tag+'→我: '+overlap({(a,b):n for (k,a,b),n in group.items() if k==c}))
lines.append('End appendix. No refit or new model access.')
appendix=('\n'+'\n'.join(lines)+'\n').encode()
if out.read_bytes()==base:
    with out.open('ab') as f: f.write(appendix)
assert out.read_bytes()==base+appendix
print('\n'.join(lines))
