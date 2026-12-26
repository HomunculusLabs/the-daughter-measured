"""D71 CPU release gates. Only validate (never sheet or pack) can return a PASS certificate."""
import sys
sys.dont_write_bytecode=True
from pack import *

def structure(raw,encoded,z):
    errors=[]
    if len(raw)!=K or len(encoded)!=K: errors.append('passage-count')
    if any(not s.endswith('~') or s.count('~')!=1 or not s[:-1].strip() for s in encoded): errors.append('frame')
    if set(''.join(encoded))-set(z): errors.append('vocabulary')
    if [tokens(s,z) for s in raw]!=encoded: errors.append('encoding-link')
    if len(set(encoded))!=len(encoded): errors.append('duplicate-encoded')
    count=Counter(''.join(encoded)); fails=census(count,z)
    if fails: errors.append('census')
    return errors,fails,count

def within(v,b): return math.isfinite(v) and b[0]<=v<=b[1]
def range_checks(metrics,config):
    bad=[k for k in ('D2_at_230','TTR_at_230','passage_D2','passage_TTR','mean_NLL') if not within(metrics[k],config[k])]
    if not metrics['rhyme_den'] or 5*metrics['rhyme_num']>metrics['rhyme_den']: bad.append('rhyme')
    return bad

def family(raw,encoded,conf,m):
    # Use raw Han to compare like with like: the genuine lines have not been collapsed to ＊ either.
    hh=list(map(han,raw)); long=[shares(x) for x in hh if len(x)>=conf['passage_min_han']]
    require(long,'no eligible long passages'); d2,ttr=zip(*long)
    bundle_d2,bundle_ttr=matched(hh,SEED,conf['bundle_draws']); rhyme=obj(ROOT/'rhyme.json')
    same,total,skip=rhyme_counts(raw,rhyme)
    loss=nll(m,encoded); mean=sum(v*len(s) for v,s in zip(loss,encoded))/sum(map(len,encoded))
    metrics=dict(D2_at_230=statistics.mean(bundle_d2),TTR_at_230=statistics.mean(bundle_ttr),passage_D2=statistics.mean(d2),passage_TTR=statistics.mean(ttr),passages_20plus=len(long),rhyme_num=same,rhyme_den=total,rhyme_skipped=skip,mean_NLL=mean,PPL=math.exp(mean),raw_global_TTR=len(set(''.join(hh)))/sum(map(len,hh)),global_D2_within_only=len({x for s in hh for x in grams(s,2)})/sum(len(s)-1 for s in hh))
    return metrics,range_checks(metrics,conf)

def resolve(path,phash,pool,freeze,arm,round_no):
    h,*rows=lines(path); require(len(rows)==K and all(set(r)=={'id','text'} for r in rows),'selection format')
    ids=[x['id'] for x in rows]; require(len(set(ids))==K,'repeated card')
    originals=[pool[k] for k in ids]; engines=[x['writer']['engines'][0] for x in originals]
    check_header(h,arm,engines,freeze,'selection')
    require(h['pool_sha256']==phash and h['rows_sha256']==fingerprint(rows) and h['round']==round_no,'wrong pool/selection/round')
    require(engine_mix(engines),'engine share'); require(Counter(x['card']['theme'] for x in originals)==Counter(schedule(arm)),'theme schedule')
    raw=[x['row']['text'] for x in originals]; encoded=[x['text'] for x in rows]; payload=''.join(encoded)
    require(h['payload_sha256']==digest(payload.encode('utf8')),'payload hash')
    z=target(arm); faults,fails,count=structure(raw,encoded,z)
    # Second count from serialized bytes, independent of sparse planner vectors and Counter.
    again=payload.encode('utf8').decode('utf8'); require(all(again.count(c)==count[c] for c in z),'independent count')
    if '＊' in fails: print('STOP: D69 strict-zero re-run under new freeze required',file=sys.stderr)
    require(not faults,arm+' '+norm(faults)+' '+norm(fails))
    require(not overlaps(list(map(han,raw))),arm+' duplicate/trigram overlap')
    receipt=dict(payload_sha256=h['payload_sha256'],file_sha256=sha(path),pool_sha256=phash,engines=dict(Counter(engines)),N=len(payload),bytes=len(payload.encode()),K=len(rows),counts={show(c):count[c] for c in z},round=round_no)
    return receipt,raw,encoded

def controls(sets):
    require(set(sets)==set(ARMS) and all(len(s)==K for s in sets.values()),'missing twin/dream or duplicate')
    comparison={}
    for i,x in enumerate(ARMS[1:]):
        for y in ARMS[1:][i+1:]:
            n=len(sets[x]&sets[y]); comparison[x+':'+y]=n
            require(5*n<=K,'excess dream overlap')
    return comparison

def blind_rows(raws,digests):
    # Mask arm membership, not content. Sample without replacement and never show an item twice.
    r=random.Random(SEED+71); used=set(); rows=[]; key={}
    for arm in ARMS:
        pop=list(raws[arm]); r.shuffle(pop); n=0
        for s in pop:
            if han(s) in used: continue
            used.add(han(s)); item=fingerprint([SEED,digests[arm],s])
            key[item]=arm; rows.append(dict(ticket=item,text=s)); n+=1
            if n==10: break
        require(n==10,'insufficient distinct blind passages')
    r.shuffle(rows); return rows,key

def blind_check(key,ratings,writers):
    require(len(ratings)==len(key)==40 and set(x['ticket'] for x in ratings)==set(key),'missing, stale, or duplicate blind marks')
    marks=Counter()
    for x in ratings:
        arm=key[x['ticket']]; who=x.get('reader')
        require(who in (*ENGINES,'human','independent') and who not in writers and x.get('blind') is True and x.get('independent') is True,'blind compromised')
        require(type(x.get('sense')) is int and x['sense']==2 and x.get('family') is True and x.get('original') is True,'blind judgment failed')
        marks[arm]+=1
    require(marks==Counter({a:10 for a in ARMS}),'blind sample'); return dict(marks)

def evaluate(args):
    freeze=check_manifest(); conf=config(); data={}; raw={}; enc={}; writers=set(); m=None
    if args.mode=='validate': require(args.ratings and args.ratings.is_file(),'independent ratings file required')
    for base,pfile,directory,repairs in [('T',args.tpool,args.tdir,args.trepairs),('S',args.spool,args.sdir,args.srepairs)]:
        verify_repairs(repairs,base); h,pool=load_pool(pfile,freeze,repairs)
        require(h['arm']==base,'wrong pool arm'); writers.update(h['engines']); idx={x['row']['id']:x for x in pool}
        arms=('T',) if base=='T' else ARMS[1:]
        for arm in arms:
            data[arm],raw[arm],enc[arm]=resolve(directory/(arm+'.jsonl'),sha(pfile),idx,freeze,arm,h['round'])
            if m is None: m=reader()
            require(all(m.decode(m.encode(s))==z for s,z in zip(raw[arm],enc[arm])),'stock tokenizer disagreement')
            data[arm]['metrics'],bad=family(raw[arm],enc[arm],conf,m)
            print(arm,norm(data[arm]['metrics']),file=sys.stderr); require(not bad,arm+' failed '+norm(bad))
        forbidden=archive_hits([t for a in arms for t in raw[a]])
        require(not forbidden,base+' anchor/classical/stock hits '+str(len(forbidden)))
    comparison=controls({a:set(ss) for a,ss in enc.items()}); controls({a:set(map(han,ss)) for a,ss in raw.items()})
    rows,key=blind_rows(raw,{a:x['file_sha256'] for a,x in data.items()})
    require(sha(W)==WSHA,'stock changed')
    if args.mode=='sheet':
        for row in rows: print(norm(row))
        print('INCOMPLETE — return independent marks on these tickets. Not a release.',file=sys.stderr)
        return 0
    require(args.ratings,'ratings required'); marks=blind_check(key,lines(args.ratings),writers)
    require(check_manifest()==freeze,'freeze changed')
    report=dict(label=LABEL,protocol_sha256=PSHA,freeze_sha256=freeze,at_utc=date_tag(),ratings_sha256=sha(args.ratings),arms=data,blind=marks,shared=comparison,stock=WSHA,result='PASS')
    print(norm(report)); return 0

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('mode',choices=['sheet','validate'])
    for col in ('tpool','tdir','spool','sdir'): p.add_argument(col,type=Path)
    p.add_argument('--ratings',type=Path); p.add_argument('--trepairs',nargs='*'); p.add_argument('--srepairs',nargs='*')
    args=p.parse_args()
    try: return evaluate(args)
    except Exception as e:
        print('FAIL / INCOMPLETE — NO RELEASE:',type(e).__name__,str(e),file=sys.stderr); return 2
if __name__=='__main__': sys.exit(main())
