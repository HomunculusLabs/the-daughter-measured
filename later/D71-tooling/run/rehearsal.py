"""Executable D71 rehearsal. Fixtures are counters or existing validator-only references, never drafts."""
import sys
sys.dont_write_bytecode=True
from gates import *
from test_archive import test as archive_test

def checks(full=False):
    cases={}
    def ok(name,boolean,detail=None):
        print('PASS' if boolean else 'FAIL',name,'' if detail is None else norm(detail),flush=True)
        require(boolean and name not in cases,name); cases[name]=detail if detail is not None else True
    def blocked(name,fn):
        try: fn()
        except ValueError as e: ok(name,True,str(e)); return
        ok(name,False)
    S=target('S'); T=target('T'); cf=config(); v=set(S)
    ok('known-target',not census(S,S) and not census(T,T) and sum(T.values())==sum(S.values())==57330 and len(T)==len(S)==384)
    ok('wrong-arm',bool(census(T,S) and census(S,T)),[len(census(T,S)),len(census(S,T))])
    for name,c,z in [('high','唱',S),('mid','妹',S),('rare','貓',S),('unknown','＊',S),('zero','幸',T),('frame','~',S)]:
        lo,hi=band(c,z[c]); res={}
        for x in sorted({lo-1,lo,hi,hi+1}):
            if x<0: continue
            mutated=z.copy(); mutated['。']-=x-z[c]; mutated[c]=x
            fail=census(mutated,z); require(sum(mutated.values())==N and (show(c) in fail)==(x<lo or x>hi),name+' boundary'); res[str(x)]='block' if fail else 'accept'
        ok(name+'-equal-N-boundary',True,res)
    for z,name in [(S,'sister'),(T,'twin')]:
        n=0
        for c,t in z.items():
            lo,hi=band(c,t)
            for x in [lo-1,hi+1]:
                if x<0: continue
                require(show(c) in census({**z,c:x},z),'missed '+show(c)); n+=1
        ok(name+'-all-single-faults',n>=766,n)
    for sign in [-1,1]:
        x=S.copy(); x['。']+=sign*850; x['我']+=sign*300
        ok('aggregate-'+str(sign),set(census(x,S))=={'N'},sum(x.values()))
    # This is an existing note fragment, used only to exercise lint and review dependencies.
    a=obj(ROOT/'ref/anchors.json'); raw=a['Z03']+'~'; card=lines(ROOT/'cards/batch-01.jsonl')[0]
    row=dict(id=card['id'],text=raw,gloss='REFERENCE ONLY'); require(not lint(row,card,v),'reference control lint')
    for name,test,reason in [('internal',raw[:7]+'~'+raw[7:],'frame'),('nonfinal','~'+raw[:-1],'frame'),('empty','~','frame'),('raw-star','＊'+raw,'raw-symbol'),('foreign','A'+raw,'raw-symbol'),('padding',raw[:-1]+' ~','frame'),('burst','媽媽媽媽媽媽媽媽媽媽'+raw,'local-unknown')]:
        ok('surface-'+name,reason in lint(dict(row,text=test),card,v))
    ok('oov-maps-once',tokens('媽髮\n ~',v)=='＊髮\n ~' and not set(tokens(raw,v))-v)
    f,_,_=structure([raw],['~'+raw[:-1]],S); ok('misplaced-tilde-same-count',{'frame','encoding-link'}<=set(f))
    f,_,_=structure([raw],['媽'+raw],S); ok('encoded-OOV',{'vocabulary','encoding-link'}<=set(f))
    review=dict(id=row['id'],sha256=fingerprint(row),reader='neon',sense=2,theme=card['theme'],coherent=True,plain=True,original=True,standalone=True,natural=True,no_names=True,no_plot=True)
    ok('review-schema-positive-control-only',review_ok(review,row,card,'astra'))
    for key,value in [('sense',1),('reader','astra'),('theme','mislabeled'),('original',False),('coherent',False),('sha256','corrupt'),('no_names',False),('no_plot',False)]:
        ok('reject-review-'+key,not review_ok({**review,key:value},row,card,'astra'))
    ok('reject-no-review',not review_ok({},row,card,'astra'))
    ok('same-count-order-not-validated-by-census',Counter(raw)==Counter(raw[:-1][::-1]+'~') and not review_ok(review,dict(row,text=raw[:-1][::-1]+'~'),card,'astra'))
    ok('mix-exact',engine_mix(['astra']*844+['opus']*844+['neon']))
    ok('mix-over',not engine_mix(['astra']*845+['opus']*843+['neon']))
    ok('mix-two',not engine_mix(['astra','opus']))
    ok('trigram-boundary',not overlaps(['abcdef','abcd']) and bool(overlaps(['abcdef','abcde'])) and bool(overlaps(['abcdef','abcdef'])))
    good={k:sum(cf[k])/2 for k in ('D2_at_230','TTR_at_230','passage_D2','passage_TTR','mean_NLL')}; good.update(rhyme_num=1,rhyme_den=5)
    ok('metric-control-and-rhyme-exact',not range_checks(good,cf))
    for key in ['D2_at_230','TTR_at_230','passage_D2','passage_TTR','mean_NLL']:
        for i in [0,1]:
            ok(key+'-outside-'+str(i),key in range_checks({**good,key:cf[key][i]+(.0001 if i else -.0001)},cf))
    ok('rhyme-over','rhyme' in range_checks(dict(good,rhyme_num=2),cf))
    ok('rhyme-missing','rhyme' in range_checks(dict(good,rhyme_den=0),cf))
    ok('rhyme-reader',rhyme_counts(['時。絲。詩。'],obj(ROOT/'rhyme.json'))==(2,2,0))
    sets={a:set(range(i*K,(i+1)*K)) for i,a in enumerate(ARMS)}; ok('control-positive',not any(controls(sets).values()))
    blocked('no-twin',lambda:controls({a:sets[a] for a in ARMS[1:]}))
    blocked('dream-copy',lambda:controls(dict(sets,S2=sets['S1'])))
    reader_key={str(i):ARMS[i//10] for i in range(40)}
    # Boolean schema fixtures; not judgments and not serialized as reader records.
    ratings=[dict(ticket=k,reader='human',blind=True,independent=True,family=True,sense=2,original=True) for k in reader_key]
    ok('blind-count',sum(blind_check(reader_key,ratings,{'neon'}).values())==40)
    blocked('missing-blind',lambda:blind_check(reader_key,ratings[:-1],set()))
    blocked('unblind',lambda:blind_check(reader_key,[dict(ratings[0],blind=False)]+ratings[1:],set()))
    blocked('reader-is-writer',lambda:blind_check(reader_key,ratings,{'human'}))
    blocked('bad-blind-mark',lambda:blind_check(reader_key,[dict(ratings[0],sense=1)]+ratings[1:],set()))
    h=header('T',['astra'],'fixture','selection'); blocked('hash-mismatch',lambda:check_header(h,'T',['astra'],'altered','selection'))
    # 13 abstract slots, four choices each. Three exact count partitions and one poisoned per slot.
    # No generated text. Make certain a planted bad vector must actually be swapped, not merely unpicked.
    agenda=list(schedule('S')); k=len(agenda); quota={q:1 for q in agenda}; vectors=[]; themes=[]; engines=[]; poisoned=set()
    for j,th in enumerate(agenda):
        base={c:t//k+int(j<t%k) for c,t in S.items()}
        for alt in range(4):
            u=base.copy()
            if alt==0: poisoned.add(len(vectors)); u['貓']+=3; u['。']-=3
            vectors.append(u); themes.append(th); engines.append(ENGINES[j%3])
    prior=[]
    for j in range(3):
        seed=SEED+j; rr=random.Random(seed); initial=[]
        for g in range(k):
            ids=list(range(g*4,g*4+4)); rr.shuffle(ids); ids.sort(key=lambda i:sum(i in old for old in prior)); initial.append(ids[0])
        ids,count,bad=choose(vectors,themes,engines,quota,S,seed,prior,steps=3500)
        ok('integer-pack-'+str(j+1),not bad and count==Counter(S) and not (set(ids)&poisoned) and not (set(ids)&set().union(*prior)),dict(picked=len(ids),initial_poison=len(set(initial)&poisoned),final_poison=len(set(ids)&poisoned),shared=[len(set(ids)&p) for p in prior],errors=bad,exact=count==Counter(S)))
        prior.append(set(ids))
    require(any(x.get('initial_poison',0)>0 for x in cases.values() if isinstance(x,dict)),'swap not exercised')
    blocked('theme-infeasible',lambda:choose([],[],[],quota,S,SEED))
    corrected=Counter(S); corrected['貓']=0; corrected['。']+=999
    cards=repair_cards('S',1,corrected,'fixture'); ok('commission',len(cards)==600 and all(c['opportunities']==['貓'] and '。' in c['soft_avoid'] for c in cards))
    blocked('third-repair',lambda:repair_cards('S',3,corrected,'fixture'))
    # The archive segment can run as a separate dpy job. Verify script, bank and archive hashes before crediting it.
    rec=archive_test() if full else obj(ROOT/'archive_check.json')
    ok('archive-positive-and-negative-controls',rec['result']=='PASS' and all(sha(ROOT/k)==h for k,h in rec['hashes'].items()) and len(rec['cases'])==9,rec['cases'])
    print('KNOWN ANSWER PASS',len(cases),'checks. No real pool, twin, sister or independent read evaluated.')
    return dict(label=LABEL,result='PASS',cases=cases,count=len(cases))
if __name__=='__main__':
    report=checks('--full' in sys.argv)
    if (ROOT/'MANIFEST.sha256').exists():
        check_manifest(); require(report==obj(ROOT/'rehearsal.json'),'rehearsal drift')
    else: save('rehearsal.json',report)
