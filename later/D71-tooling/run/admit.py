"""D71 admission. CPU; source text is never rewritten. See WRITERS.md and OPERATIONS.md."""
import sys
sys.dont_write_bytecode=True
from core import *
import argparse, datetime as dt

def date_tag(): return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
def header(arm,engines,freeze,kind):
    return dict(kind=kind,label=LABEL,arm=arm,generated_utc=date_tag(),engines=sorted(set(engines)),protocol_sha256=PSHA,freeze_sha256=freeze)
def check_header(h,arm,engines,freeze,kind):
    expected=header(arm,engines,freeze,kind)
    require(all(h.get(k)==v for k,v in expected.items() if k!='generated_utc'),'header mismatch')
    require(dt.datetime.fromisoformat(h['generated_utc']).utcoffset()==dt.timedelta(0),'header UTC')
def engine_mix(engines):
    x=Counter(engines); return len(x)>=3 and set(x)<=set(ENGINES) and 2*max(x.values())<=sum(x.values())
def spec_files(): return {x['first'].split('-')[0]:x for x in tsv(ROOT/'batches.tsv')}
def batch_spec(batch):
    p=Path(batch); p=p if p.exists() else ROOT/p
    cards=lines(p); require(len(cards)==60,'batch size')
    name=cards[0]['id'].split('-')[0]; entry=spec_files().get(name)
    if entry:
        require(entry['sha256']==sha(p),'card batch differs from freeze'); engine=entry['engine']; generation=0
    else:
        require(re.fullmatch('[ST]X[12](0[1-9]|10)',name) is not None,'unknown batch')
        generation=int(name[2]); engine=('opus','neon','fable')[(int(name[3:])-1)%3]
        require(all(x['id']==f'{name}-{i:02}' and x.get('round')==generation and len(x['opportunities'])<=3 for i,x in enumerate(cards,1)),'repair format')
    return p,cards,name,engine,generation

def lint(row,card,vocab):
    why=[]
    if not isinstance(row,dict) or set(row)!={'id','text','gloss'} or row.get('id')!=card['id'] or type(row['text'])!=str or not isinstance(row['gloss'],str) or not row['gloss'].strip(): return ['schema']
    s=row['text']; b=s[:-1]
    if not s.endswith('~') or s.count('~')!=1 or not b or b.strip()!=b or len(han(b))<6: why.append('frame')
    if not 12<=len(s)<=80: why.append('length')
    if '＊' in s or any(not han(c) and c not in SIGNS+'~' for c in s): why.append('raw-symbol')
    enc=tokens(s,vocab)
    if 100*enc.count('＊')>15*len(s): why.append('local-unknown')
    if set(enc)-vocab: why.append('vocab')
    if re.search(r'^[。？！ ，\n]|[。？！ ，][。？！ ，]|\n\n|，$|(.)\1{3}',b): why.append('stutter-or-padding')
    if len(set(s)&set('你妳汝君'))>1: why.append('address')
    if card['id'][0]=='T' and set(s)&set('貓幸'): why.append('twin-zero')
    return why

def t2s(texts):
    # Inputs are already Han-only. Conversion is ONLY a second comparison view.
    out=subprocess.run(['/usr/sbin/opencc','-c','t2s.json'],input=('\n'.join(texts)+'\n').encode(),stdout=subprocess.PIPE,check=True).stdout.decode().splitlines()
    require(len(out)==len(texts),'normalization changed record count'); return out

def archive_hits(texts):
    """Return hard blocks by row index; invert the query to bound memory by pool not archive."""
    bad=defaultdict(set)
    if not texts: return bad
    def hit(candidates,refs,n,tag,also_literal=False):
        probes={x for s in candidates for x in grams(s,n)}; seen=set(); count=0
        for line in refs:
            count+=1; s=line.strip('\r\n'); views=[han(s)]
            if also_literal: views.append(s)
            for v in views: seen.update(probes.intersection(grams(v,n)))
        require(count>0,'empty '+tag+' archive')
        for i,s in enumerate(candidates):
            if not seen.isdisjoint(grams(s,n)): bad[i%len(texts)].add(tag)
        return count
    raw=[s.removesuffix('~') for s in texts]; h=list(map(han,raw)); simp=t2s(h)
    a=obj(ROOT/'ref/anchors.json'); A=list(a.values()); A2=list(map(han,A)); As=t2s(A2)
    hit(h,A,6,'anchor'); hit(simp,As,6,'anchor')
    clauses={w for atext in A for w in nonhan.split(atext) if len(w)>=4}; clauses.update([a['uncertain-holdout']]); short=clauses|set(t2s(sorted(clauses)))
    for i,s in enumerate(raw):
        if any(w in short for w in nonhan.split(s)) or any(w in h[i] or w in simp[i] for w in short if len(w) in (4,5)): bad[i].add('anchor-clause')
    docs=obj(ROOT/'ref/classical.json')['documents']
    for values,f in [(h,'classical.txt.gz'),(simp,'classical-s.txt.gz')]:
        with gzip.open(ROOT/'ref'/f,'rt',encoding='utf8') as inp: require(hit(values,inp,7,'classical')==docs,'classical coverage')
    require(hit(h+raw,stock(),11,'stock',True)==40000,'stock coverage')
    return bad

def review_ok(review,row,card,engine):
    return (isinstance(review,dict) and review.get('id')==row['id'] and review.get('sha256')==fingerprint(row)
        and review.get('reader') in (*ENGINES,'human','independent') and review.get('reader')!=engine
        and type(review.get('sense')) is int and review['sense']==2 and review.get('theme')==card['theme']
        and all(review.get(k) is True for k in ('coherent','plain','original','standalone','natural','no_names','no_plot')))

def stamp(p,raw,engine,model,settings,freeze):
    path,cards,key,want,generation=batch_spec(p); rows=lines(raw)
    require(engine==want and model.strip() and settings.strip(),'wrong writer/metadata')
    require([x['id'] for x in rows]==[x['id'] for x in cards],'card IDs/order')
    h=header(key[0],[engine],freeze,'writer'); h.update(batch=key,card_sha256=sha(path),rows_sha256=fingerprint(rows),model=model,settings=settings,round=generation,independent=True,stock_free=True)
    return [h]+rows

def entry(h,card,row,review):
    return dict(writer=h,card=card,row=row,review=review)
def verify_pool_item(x,card_index,freeze,arm,vocab):
    r=x['row']; c=x['card']; h=x['writer']; key=r['id']; name=key.split('-')[0]
    card,engine,card_hash,generation=card_index[key]
    check_header(h,arm,[engine],freeze,'writer')
    require(c==card and h['batch']==name and h['card_sha256']==card_hash and h['round']==generation and h['independent'] is True and h['stock_free'] is True and h['model'].strip() and h['settings'].strip(),'candidate provenance')
    require(not lint(r,card,vocab) and review_ok(x['review'],r,card,engine),'missing/rejected review or surface error '+key)

def card_map(arm,repairs=None):
    out={}; files=[ROOT/x['file'] for x in spec_files().values() if x['arm']==arm]
    if repairs:
        for d in repairs:
            ps=sorted(Path(d).glob('batch-*.jsonl')); require(len(ps)==10,'repair files'); files+=ps
    for p in files:
        _,cards,name,e,g=batch_spec(p); require(name[0]==arm,'arm')
        for c in cards:
            require(c['id'] not in out,'duplicate card'); out[c['id']]=c,e,sha(p),g
    return out

def ingest(arm,folder,freeze,repairs=None):
    index=card_map(arm,repairs); rows=[]; submitted=set(); vocab=set(target(arm)); seen=set()
    for p in sorted(Path(folder).glob('*.jsonl')):
        h,*batch=lines(p); name=h['batch']; require(name[0]==arm and name not in submitted,'bad/duplicate batch')
        submitted.add(name); require(len(batch)==60 and fingerprint(batch)==h['rows_sha256'],'writer digest or size')
        for i,row in enumerate(batch,1):
            require(row['id']==f'{name}-{i:02}' and row['id'] not in seen,'batch order'); seen.add(row['id'])
            c,e,card_hash,g=index[row['id']]; check_header(h,arm,[e],freeze,'writer')
            require(h['card_sha256']==card_hash and h['round']==g and h['stock_free'] is True and h['independent'] is True and h['model'].strip() and h['settings'].strip(),'writer metadata')
            errors=lint(row,c,vocab)
            if errors: print('REJECT',row['id'],errors,file=sys.stderr); continue
            rows.append((h,c,row))
    require(submitted and rows,'no valid input')
    conflicts=archive_hits([r['text'] for _,_,r in rows]); good=[]; taken=set()
    for i,(h,c,r) in enumerate(rows):
        body=han(r['text']); token=tokens(r['text'],vocab)
        if i in conflicts or body in taken or token in taken:
            print('REJECT',r['id'],sorted(conflicts[i]) or ['duplicate'],file=sys.stderr); continue
        taken.update((body,token)); good.append((h,c,r))
    require(good,'empty screen'); return good

def build_pool(good,reviews,arm,freeze):
    by={r['id']:r for r in reviews}; require(len(by)==len(reviews) and set(by)=={r['id'] for h,c,r in good},'missing, duplicate or stale reviews')
    pool=[]
    for h,c,r in good:
        verdict=by[r['id']]; require(verdict['sha256']==fingerprint(r),'stale review')
        if review_ok(verdict,r,c,h['engines'][0]): pool.append(entry(h,c,r,verdict))
        else: print('REJECT editor',r['id'],file=sys.stderr)
    # If rejection leaves one voice above half, hash-thin only that voice, never use text quality as a tiebreaker.
    freq=Counter(x['writer']['engines'][0] for x in pool); require(len(freq)>=3,'not enough engines')
    big,n=freq.most_common(1)[0]; cut=max(0,2*n-len(pool))
    excess={x['row']['id'] for x in sorted((x for x in pool if x['writer']['engines'][0]==big),key=lambda x:fingerprint([SEED,x['row']['id']]))[:cut]}
    if excess: print('THIN',big,sorted(excess),file=sys.stderr)
    pool=[x for x in pool if x['row']['id'] not in excess]; engines=[x['writer']['engines'][0] for x in pool]
    require(engine_mix(engines) and len(pool)>=4*K,f'incomplete 4x pool after cap: {len(pool)}; commission complement/reserve')
    h=header(arm,engines,freeze,'admitted'); h.update(rows_sha256=fingerprint(pool),count=len(pool),round=max(x['writer']['round'] for x in pool))
    return [h]+pool

def load_pool(path,freeze,repairs=None):
    h,*pool=lines(path); es=[x['writer']['engines'][0] for x in pool]; arm=h['arm']; require(arm in ('T','S'),'arm')
    check_header(h,arm,es,freeze,'admitted'); require(engine_mix(es) and len(pool)==h['count'] and len(pool)>=4*K and h['rows_sha256']==fingerprint(pool),'pool integrity')
    require(h['round']==len(repairs or [])==max(x['writer']['round'] for x in pool)<=2,'repair round')
    index=card_map(arm,repairs); vocab=set(target(arm)); ids=set(); bodies=set(); encs=set()
    for x in pool:
        verify_pool_item(x,index,freeze,arm,vocab); s=x['row']['text']; ids.add(x['row']['id']); bodies.add(han(s)); encs.add(tokens(s,vocab))
    require(len(ids)==len(bodies)==len(encs)==len(pool),'pool duplicates'); return h,pool

def main():
    parser=argparse.ArgumentParser(description=__doc__); subs=parser.add_subparsers(dest='command',required=True)
    for cmd in ('lint','stamp'):
        p=subs.add_parser(cmd); p.add_argument('cards'); p.add_argument('raw')
        if cmd=='stamp':
            for key in ('engine','model','settings'): p.add_argument(key)
            p.add_argument('--attest-independent-stock-free',action='store_true',required=True)
    for cmd in ('screen','pool'):
        p=subs.add_parser(cmd); p.add_argument('arm',choices=['T','S']); p.add_argument('folder'); p.add_argument('--repairs',nargs='*')
        if cmd=='pool': p.add_argument('reviews')
    a=parser.parse_args()
    if a.command=='lint':
        _,cards,key,_,_=batch_spec(a.cards); rows=lines(a.raw); require(len(rows)==60,'need 60 rows'); v=set(target(key[0])); bad=0
        for c,r in zip(cards,rows):
            errors=lint(r,c,v)
            if errors: print(c['id'],*errors); bad+=1
        print('surface only; not admission; rows',len(rows),'rejected',bad); return int(bad>0)
    freeze=check_manifest()
    if a.command=='stamp': out=stamp(a.cards,a.raw,a.engine,a.model,a.settings,freeze)
    else:
        good=ingest(a.arm,a.folder,freeze,a.repairs)
        if a.command=='pool': out=build_pool(good,lines(a.reviews),a.arm,freeze)
        else: out=[dict(id=r['id'],sha256=fingerprint(r),theme=c['theme'],text=r['text'],gloss=r['gloss']) for h,c,r in good]
    for rec in out: print(norm(rec))
    return 0
if __name__=='__main__': sys.exit(main())
