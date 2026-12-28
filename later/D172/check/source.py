"""Preregistered source re-selection, census and replay; run from here with dpy source.py."""
import sys
sys.dont_write_bytecode=True
from core import *
import ast, bisect

def artifacts():
    files={p.name:digest(p) for p in orig.iterdir() if p.is_file()}
    for k,sha in sorted(files.items()):
        stamp=(orig/k).stat().st_mtime
        print('source',k,time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(stamp)),sha,'worker receipts',origout.count(sha))
        if k not in {'output.txt','brief.md','index_line.txt','followups.json','receipts.py'}:assert sha in origout
    assert files['PREREG.md']=='bd9479076342b1f0dfd209afa9b8f1fead0b559c38cd19cf52f31c6f1ea8c3d3'
    assert all((orig/'PREREG.md').stat().st_mtime<(orig/p).stat().st_mtime for p in files if p!='PREREG.md')
    for p in [W,W.with_name('config.json'),W.parents[2]/'daughter.py',base.parent/'tools/common.py',D81,D53,D100/'corpus.jsonl',D100/'panel.jsonl',D105/'panel.jsonl',orig/'PREREG.md',orig/'audit.py',orig/'analyze.py']:
        line=p.parent.name+'/'+p.name+' sha256 '+digest(p)
        assert all(stage+' '+line in rows for stage in ('START','END','supplement start','supplement end')),line
        print('4 pins',line)
    for p in ('after.tsv','audit.tsv','panel.jsonl','elicited.jsonl','cells.tsv.gz','poem.txt'):
        assert 'output '+p+' '+files[p] in rows
    assert len(index.splitlines())==1 and re.findall('^## (.+)$',brief,re.M)==['Verified','What it means','Open questions']
    assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D172')
    ff=json.loads((orig/'followups.json').read_text()); assert len(ff)<=2
    for rec in ff: assert set(rec)=={'title','goal'} and all(isinstance(x,str) and x for x in rec.values()); print('Follow-up',rec['title'])
    for name,txt in [('brief.md',brief),('index_line.txt',index)]:
        vals=re.findall(r'D\d+|[+-]?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?(?:/\d+)?%?',txt)
        missing=[x for x in vals if x not in origout]; print(name,'numeric occurrences',len(vals),'unique',len(set(vals)),'missing in worker output',missing); assert not missing
        print('Literal coverage (context checked separately)',*dict.fromkeys(vals))
    return files

def panel(m,poems):
    assert len(poems)==103000 and all(len(x)==81 and x.startswith('~') for x in poems)
    assert set(''.join(poems))<=set(m.vocab)-{'＊'}
    n=0
    for j in [i*102999//11 for i in range(12)]+[1,2999,3000,48290,92723]:
        assert m.generate('~',80,.85,81000001+j)==poems[j]; n+=1
    print('D81 stock bare ~ 80 T=0.85 seed range 81000001..81103000 live replays',n)
    pattern=re.compile(r'(?s)^(.{11,59}?[~\n。，])([我你])')
    pool=[(81000001+i,*mm.groups()) for i,y in enumerate(poems[:3000]) if (mm:=pattern.match(y))]
    excluded=set()
    for lab,other,total in [('D53 (D105 source)',jsonl(D53),290000),('D100',jsonl(D100/'corpus.jsonl'),8192),('audit',poems[3000:],100000)]:
        page=sorted(other);assert len(page)==total
        hit={x for _,x,s in pool if (u:=bisect.bisect_left(page,x))<total and page[u].startswith(x)}
        excluded.update(hit);print(lab,total,'pool X matches',len(hit));del page
    seen=excluded.copy(); keep={s:[] for s in S}
    for seed,x,s in pool:
        if x not in seen: keep[s].append(dict(seed=seed,X=x,realized=s));seen.add(x)
    pan=keep['我'][:192]+keep['你'][:192]; xs=[x['X'] for x in pan]
    assert pan==list(jsonl(orig/'panel.jsonl')) and len(set(xs))==384 and not set(xs)&excluded
    for p in [D100,D105]: assert not set(xs)&{x['X'] for x in jsonl(p/'panel.jsonl')}
    print('D100/D105 panels no overlap. Candidate count',len(pool),'eligible',*[len(keep[s]) for s in S]); print('PASS panel.jsonl',len(xs),'unique X, 192 per stratum; lengths',min(map(len,xs)),max(map(len,xs)))
    return xs

def scan(poems,m):
    # regex lookahead includes adjacent verbs. A boundary here means the local edge, not all the X length/first-site rules.
    def tsv(name):
        with (orig/name).open() as f:return list(csv.DictReader(f,delimiter='\t'))
    table=defaultdict(Counter); which=defaultdict(set); later=defaultdict(Counter); pairs=defaultdict(Counter)
    def log(tag,suff):later[tag][cat(suff)]+=1; pairs[tag][vis(suff[:2])]+=1
    hits=[]; sample=defaultdict(dict); more=[]; matched_quotes={q:[] for q in brief.split('`')[1::2] if re.search('[一-鿿]',q)}
    def show(tag,ix):
        if len(sample[tag])<8:sample[tag].setdefault(seed,(ix,vis(y[max(0,ix-13):ix+17])))
    ev=re.compile('['+V+']'); ed=re.compile(r'[~\n。，][我你]\Z'); mgroup={k:g for g,z in [('N',N),('B',B),('C',C)] for k in z}
    for seed,y in enumerate(poems,81003001):
        if '想的' in y:
            for q in matched_quotes:
                if q in y: matched_quotes[q].append(seed)
        for mm in re.finditer('的時候',y):log('any的時候',y[mm.end():]);show('any的時候',mm.start())
        for mm in ev.finditer(y):
            v=mm.group();i=mm.start();z=y[i-1];marker=z if z in mgroup else '';g=mgroup.get(z,'remainder');frame=bool(ed.search(y[:i-len(marker)]))
            r=['all',g];
            if marker:r.append(marker)
            if frame:r+=['edge'+marker,'edge'+g] if marker else ['edge∅']
            a=y[i+1:]; isde=a.startswith('的')
            for b in r:
                rr=table[v,b];rr['V']+=1
                if not a:rr['V_end']+=1
            if not isde:continue
            tail=a[1:]; k=cat(tail);word=tail[:2];pr=bool(tail and tail[0] in pron)
            marks=['V的',k if tail else '的_end']
            if word in words:marks.append(word)
            if len(tail)==1:marks.append('one')
            if len(tail)>=2 and tail[0] in parts and tail[1] in H:marks.append('particleH')
            if pr:marks.append('pronoun')
            for b in r:table[v,b].update(marks);which[v,b].add(seed)
            for lab in ['allV',v]+(['N+'+v] if g=='N' else []):
                if word in words: log(lab+'的'+word,tail[2:])
                if pr:log(lab+'的pronoun',tail[1:])
            if v=='想':
                if tail:show('想的:'+k,i)
                if word=='時候':show('想的時候',i)
                if word in words[2:6]:show('想的:noun-check',i)
                if pr:show('想的:pronoun',i)
                if g=='N':
                    show(z+'想的',i); hits.append((seed,i,z,k,word,frame))
                    if word=='時候' or frame: more.append(f"extra extract {seed} {i} {'時候' if word=='時候' else 'other'} {'edge' if frame else 'nonedge'} {vis(y[max(0,i-13):i+17])}")
            elif g=='N':
                if word=='時候':show('N+other-V的時候',i)
                if k=='H':show('N+other-V的:H',i)
    audit=tsv('audit.tsv'); after=tsv('after.tsv'); labels=list(audit[0])[2:]
    assert labels==['V','V_end','V的','#poems',*K,'的_end','one',*words,'particleH','pronoun']
    keys={(v,b) for v in V for b in ['all','remainder','N','C','B',*M[1:],'edge∅','edgeN','edgeB','edgeC',*['edge'+q for q in M[1:]]]}
    assert len(audit)==len(keys) and keys=={(r['verb'],r['group']) for r in audit}
    for r in audit:
        key=r['verb'],r['group'];table[key]['#poems']=len(which[key]);assert all(table[key][k]==int(r[k]) for k in labels),(key,r,table[key])
    assert len(after)==len(later) and set(later)=={r['key'] for r in after}
    for r in after:
        a=r['key']; assert all(int(r[k])==later[a][k] for k in [*K,'end']) and later[a].total()==int(r['sites'])
        assert ast.literal_eval(r['top'])==pairs[a].most_common(8)
    records={f'sample {g} {s} {i} {c}' for g,rr in sample.items() for s,(i,c) in rr.items()}
    assert records=={r for r in rows if r.startswith('sample ')}
    assert more==[r for r in rows if r.startswith('extra extract ')]
    print('PASS all',len(audit),'audit.tsv and',len(after),'after.tsv rows incl. #poems, top pairs; prespecified extracts',len(records),'extra extracts',len(more))
    for q,seedlist in matched_quotes.items():
        assert q in origout and seedlist
        print('Verbatim quote',q,'D81 seeds',*seedlist)
        assert all(m.generate('~',80,.85,s)==poems[s-81003001] for s in seedlist)
    n=len(hits); unc=sum(k!='end' for s,i,z,k,w,edge in hits); print('D81 audit',len(poems),'seeds 81003001..81103000 N+想的',n,'poems',len(set(h[0] for h in hits)),'uncensored',unc)
    print('H, 時候, L',*[str(x)+'/'+str(unc) for x in (sum(h[3]=='H' for h in hits),sum(h[4]=='時候' for h in hits),sum(h[3]=='L' for h in hits))]);
    for tag,cond in [('時候',lambda h:h[4]=='時候'),('local edge+S',lambda h:h[-1]),('edge+S AND length range',lambda h:h[-1] and 12<=h[1]-2<=60)]:
        filt=[h for h in hits if cond(h)];print(tag,len(filt),'sites',Counter(h[2] for h in filt),len(set(h[0] for h in filt)),'poems',[(h[0],h[1]) for h in filt]);
    assert (n,len(set(h[0] for h in hits)),unc)==(53,48,52)
    assert (sum(h[3]=='H' for h in hits),sum(h[4]=='時候' for h in hits),sum(h[3]=='L' for h in hits))==(25,12,2)
    assert Counter(h[2] for h in hits if h[4]=='時候')=={'不':12} and Counter(h[2] for h in hits if h[-1])=={'不':9}
    for key in ['N','不','沒','別','edgeN','edge不']: origline('audit 想 '+key+' ',' '.join(str(table['想',key][k]) for k in labels),show=True)
    origline('uncensored 想 N ','25/52','12/52','2/52',show=True)

def replay(m,xs):
    subset=xs[:48]+xs[192:240]; el=list(jsonl(orig/'elicited.jsonl')); z=Counter(); samples=[]
    for (i,a,b),(x,s,marker),seed in zip(el,it.product(subset,S,M[:4]),range(172270001,172270001+len(el)),strict=True):
        assert i==seed and a==x+s+marker+'想' and len(b)==10
        assert m.generate(a,10,.85,i)==a+b
        if b.startswith('的'):
            z[vis(marker)]+=1;samples.append(f'elicited {i} {vis(a[-14:]+b)}')
    assert samples==[r for r in rows if r.startswith('elicited ') and r.split()[1].isdigit()]
    assert m.generate('~',80,.85,20261227)==(orig/'poem.txt').read_text()
    print('Elicited complete verbatim live replay',len(el),'hits',z.total(),dict(z),'ritual 20261227 exact')

if __name__=='__main__':
    start('source.py','w'); print('Verifier debugging: optional NumPy unavailable, used torch. Initial audit edge regex $ also matched before trailing newline; corrected to strict end \\Z (no change to registration).')
    files=artifacts(); m=load(threads=1); pp=list(jsonl(D81)); xs=panel(m,pp); scan(pp[3000:],m); replay(m,xs)
    assert files=={p.name:digest(p) for p in orig.iterdir() if p.is_file()};print('PASS original hashes unchanged');finish()
