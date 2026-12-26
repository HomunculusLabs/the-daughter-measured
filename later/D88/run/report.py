"""D88 report. Run with dpy report.py after dpy analyze.py. Pure stdlib postprocessing.
No model imports; checks hashes, enumerates exact orbits from the replayed edge table,
computes the preregistered tests and writes maps. Strings in TSVs: ⏎=LF and ␠=space.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import hashlib, json, math, statistics, csv
from collections import Counter, defaultdict
from functools import lru_cache

ROOT=Path(__file__).resolve().parent
assert ROOT==Path.cwd()
N,CAP=384,64
FORMS=('raw','marked')
EXCLUDE='~＊\n 。，？！'
ARMS=[('raw',.05,8),('marked',.05,8),('raw',.10,4),('raw',.85,1)]
OUT=None
avg=statistics.mean
med=statistics.median

def say(*args):
    print(*args,file=OUT,flush=True)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(name):
    return Path(name).read_text(encoding='utf8')

def rows(name):
    return [json.loads(s) for s in read(name).splitlines()]

def pic(s):
    return s.replace('\n','⏎').replace(' ','␠')

def tsv(name, data):
    with open(name,'w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(data)
    with open(name,encoding='utf8') as f:
        assert len(list(csv.DictReader(f,delimiter='\t')))==len(data)
    say('TABLE',name,'rows',len(data),'sha256',sha(name))

def distribution(values):
    return ' '.join(f'{k}:{n}' for k,n in sorted(Counter(values).items()))

def frac(k,n):
    return f'{k}/{n} = {k/n:.6f} = {100*k/n:.2f}%' if n else 'n/a'

def ordered(s):
    return tuple(lookup[c] for c in s)

def roll(s,j):
    j%=len(s)
    return s[j:]+s[:j]

def primitive(s):
    k=(s+s).find(s,1)
    assert k>0 and len(s)%k==0 and s[:k]*(len(s)//k)==s
    return s[:k]

def canon(s):
    p=primitive(s)
    if len(p)==1: return p
    return min((roll(p,i) for i in range(len(p))),key=ordered)

def read_as(p):
    # For readable display only, prefer to start after a full stop, and skip any
    # following stanza/line marker. Canonical ID-ordered form is in a separate field.
    for i,ch in enumerate(p):
        if ch=='。':
            j=i+1
            while j<i+len(p) and p[j%len(p)] in '~\n ': j+=1
            return roll(p,j)
    return p

def inloop(pair,p):
    return pair in p+p[0]

def state_cycle(seq):
    ix=min(range(len(seq)),key=lambda i:ordered(seq[i]))
    return roll(tuple(seq),ix)

def proof(start,edges):
    seq=[]; seen={}; at=start
    for n in range(CAP+1):
        if at in seen:
            mu=seen[at]
            return tuple(seq[:mu]),tuple(seq[mu:])
        if n==CAP: return None
        seq.append(at); seen[at]=n
        at=at[-1]+edges[at]['out']
        assert len(at)==65

@lru_cache(None)
def settle(start):
    found=proof(start,E)
    assert found is not None,'censored: do not report a point verdict'
    before,cyc=found
    key=state_cycle(cyc)
    word=''.join(E[x]['out'] for x in cyc)
    p=canon(word)
    assert len(cyc)==len(p)//math.gcd(len(p),64)
    assert key not in motifs or motifs[key]==p
    motifs[key]=p
    # Every slide edge including the return edge must reproduce its successor.
    for x,y in zip(cyc,cyc[1:]+cyc[:1]):
        assert (x+E[x]['out'])[-65:]==y
    return before,cyc,key,p

def prefix_len(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))

def record(form,i):
    ch=vocab[i]
    prompt=ch if form=='raw' else '~'+ch
    a=prompt+E[prompt]['out']
    assert len(a)==129
    first=a[-65:]
    before,cyc,key,p=settle(first)
    word=''.join(E[x]['out'] for x in cyc)
    stem=a+''.join(E[x]['out'] for x in before)
    j=len(stem)
    while j>len(prompt) and stem[j-1]==word[(j-1-len(stem))%len(word)]: j-=1
    skip=j-len(prompt)
    text=a
    for _ in range(2): text+=E[text[-65:]]['out']
    assert len(text)==257
    # An independent finite check: a period comparison over stem+two copies should
    # find the same last mismatch, without assuming a particular cycle rotation.
    check=stem+word+word
    mismatch=[k for k in range(len(prompt),len(check)-len(p)) if check[k]!=check[k+len(p)]]
    assert max(mismatch,default=len(prompt)-1)+1==j
    assert canon(check[j:j+len(p)])==p
    start=math.exp(E[prompt]['lp05']) # raw first 128; marked first 127, not used for D
    stay=math.exp(E[cyc[0]]['lp05']+E[cyc[1%len(cyc)]]['lp05'])
    return dict(form=form,id=i,ch=ch,prompt=prompt,p=p,key=key,first=first,mu=len(before),period=len(cyc),
                confirmed=129+64*(len(before)+len(cyc)),skip=skip,lead=check[j:j+len(p)],
                start=start,stay=stay,text=text,cycle_entry=cyc[0])

def check_examples():
    assert canon('愛你。愛你。')==canon('你。愛')==canon('。愛你')
    assert primitive('我我我我')=='我' and len(primitive('我的名字。我的名字。你'))==11
    assert inloop('愛你','你。我也愛') and not inloop('愛你','你。')
    z='我你愛。'
    # Two phases of a 4-char refrain are distinct fixed pages under stride 64.
    a=(z*17)[:65]; b=(roll(z,1)*17)[:65]
    assert a!=b
    db={s:{'out':s[1:]} for s in (a,b)}
    assert proof(a,db)==((),(a,)) and proof(b,db)==((),(b,))
    assert canon(db[a]['out'])==canon(db[b]['out'])
    fake='＊'+a[1:]
    db[fake]={'out':a[1:]}
    assert fake[-64:]==a[-64:] and proof(fake,db)==((fake,),(a,))
    say('GATE constructed periods, phase twins, boundary bigram and false repeat PASS')

def metrics(name,records):
    n=len(records)
    c=Counter(x['p'] for x in records)
    o=Counter(x['key'] for x in records)
    def count(expr): return sum(expr(x) for x in records)
    k=count(lambda x:x['confirmed']<=1025)
    five=sum(sorted(c.values(),reverse=True)[:5])
    love=count(lambda x:inloop('愛你',x['p']))
    echo=count(lambda x:x['ch'] in x['p'])
    marks=count(lambda x:'~' in x['p'])
    first=count(lambda x:not x['mu'])
    skip=[x['skip'] for x in records]
    expected=sum(sum(x['ch'] in p for x in records)*v for p,v in c.items())/n**2
    say('\nGREEDY',name,'N',n,'unique_first_pages',len(set(x['first'] for x in records)),
        'orbits',len(o),'motifs',len(c),'singleton_motifs',sum(v==1 for v in c.values()),'multi_orbit_motifs',sum(sum(motifs[k]==p for k in o)>1 for p in c))
    say('by_1025',frac(k,n),'on_first_slide',frac(first,n),'confirmation_max_length',max(x['confirmed'] for x in records))
    say('top1',frac(max(c.values()),n),'top5',frac(five,n),'effective_motifs_inverse_Simpson',f'{n*n/sum(v*v for v in c.values()):.3f}')
    say('愛你',frac(love,n),'including_~',frac(marks,n),'contains_opening',frac(echo,n),'shuffled_contains_opening',f'{expected:.6f}','single_token_cycle',frac(sum(len(x['p'])==1 for x in records),n))
    say('period_char_hist',distribution(len(x['p']) for x in records))
    say('period_64step_hist',distribution(x['period'] for x in records),'precycle_block_hist',distribution(x['mu'] for x in records))
    say('preperiod generated tokens skipped before eternal refrain: min',min(skip),'median',med(skip),'max',max(skip),'at_most_10',frac(sum(v<=10 for v in skip),n),'hist',distribution(skip))
    say('first page verbatim T=0.05 draws',129-len(records[0]['prompt']),f"{avg(x['start'] for x in records):.8f}",'on cycle 128',f"{avg(x['stay'] for x in records):.8f}",'difference',f"{avg(x['stay']-x['start'] for x in records):+.8f}")
    say('on_cycle_P128_range',f"{min(x['stay'] for x in records):.8f}",f"{max(x['stay'] for x in records):.8f}")
    # Only an interpretive aid: is apparent diversity just spacing or clause marks?
    # This never replaces punctuation-sensitive motifs in the tests or the atlas.
    folded=Counter()
    for p,v in c.items():
        letters=''.join(z for z in p if z not in EXCLUDE)
        folded[canon(letters) if letters else '']+=v
    say('EXPLORATORY stripped & re-reduced motifs',len(folded),'no letters',folded[''],'top5',frac(sum(v for p,v in folded.most_common(5)),n),'top',','.join(f'{p or "EMPTY"}:{v}' for p,v in folded.most_common(10)))
    for p,v in sorted(c.items(),key=lambda t:(-t[1],ordered(t[0])))[:12]:
        phases=sorted([size for key,size in o.items() if motifs[key]==p],reverse=True)
        say('  BASIN',pid[p],pic(read_as(p)),'canonical',pic(p),'period',len(p),'size',frac(v,n),'orbit_sizes','+'.join(map(str,phases)))
    return k/n,five/n,love/n

def summarize_mc(form,t,data,base,title):
    dest=Counter(x['p'] for x in data)
    source=Counter(x['p'] for x in base)
    n=len(data)
    def counts(expr): return sum(expr(x) for x in data)
    agree=counts(lambda x:x['same'])
    own_orbit=counts(lambda x:x['same_orbit'])
    verb=counts(lambda x:x['verbatim'])
    known=counts(lambda x:x['p'] in source)
    on=counts(lambda x:x['mu']==0)
    chance=sum(v*source[p] for p,v in dest.items())/(n*len(base))
    ce=counts(lambda x:x['ch'] in x['p'])
    reps=defaultdict(list)
    for x in data: reps[x['rep']].append(x)
    repvals=[avg(x['same'] for x in r) for r in reps.values()]
    early=counts(lambda x:x['diff'] is not None and x['diff']<=16)
    say('\nMC',title,'T',f'{t:.2f}','replicates',len(reps),'draws_per_sample',256 if form=='raw' else 255,'N',n,'motifs',len(dest),'orbits',len(set(x['key'] for x in data)))
    say('on_cycle',frac(on,n),'in_any_original_text_basin',frac(known,n),'novel_basin',frac(n-known,n),'novel_distinct_motifs',len(set(dest)-set(source)))
    say('own_text_basin',frac(agree,n),'marginal_chance',f'{chance:.6f} = {chance*100:.2f}%','lift',f'{agree/n-chance:+.6f} = {100*(agree/n-chance):+.2f} pp','same_state_orbit',frac(own_orbit,n))
    say('verbatim',frac(verb,n),'broke_then_same_text',frac(agree-verb,n-verb),'diverged_by_draw_16_among_divergences',frac(early,n-verb),'contains_opening',frac(ce,n))
    say('own_text_rep_rates',' '.join(f'{v:.6f}' for v in repvals),'range',f'{min(repvals)*100:.2f}% to {max(repvals)*100:.2f}%')
    # Exploratory simulation precision: independent tapes, fixed set of prompts.
    # The agreement-minus-chance contrast is linear in individual destinations.
    if len(reps)>1:
        for label,adjust in [('retention',False),('lift',True)]:
            byid=defaultdict(list)
            for x in data:
                byid[x['id']].append(float(x['same'])-(source[x['p']]/len(base) if adjust else 0.0))
            assert all(len(v)==len(reps) for v in byid.values())
            se=math.sqrt(sum(statistics.variance(v)/len(v) for v in byid.values()))/len(byid)
            point=avg(avg(v) for v in byid.values())
            assert abs(point-(agree/n-(chance if adjust else 0)))<1e-12
            say('EXPLORATORY fixed-opening MC',label,'SE',f'{se:.6f}','normal 95% interval',f'{100*(point-1.96*se):.2f}% to {100*(point+1.96*se):.2f}%')
    say('mean_P_first_page',f"{avg(math.exp(E[x['prompt']]['lp05' if t==.05 else 'lp10']) for x in base):.6f}" if t in (.05,.10) else 'n/a','observed',frac(counts(lambda x:x['diff'] is None or x['diff']>129-len(x['prompt'])),n))
    say('quenched precycle 64step_hist',distribution(x['mu'] for x in data))
    say('top_quenched_text',' '.join(f'{pic(read_as(p))}:{v}' for p,v in dest.most_common(10)))
    # Exploratory: noise can target a 65-page *elsewhere* in the phase orbit.
    source_rows=defaultdict(Counter)
    for x in data:
        source_rows[x['src']][x['p']]+=1
    for p,v in source.most_common(5):
        cc=source_rows[p]
        say(' source',pic(read_as(p)),'retained',frac(cc[p],sum(cc.values())),'top_destinations',','.join(f'{pic(read_as(q))}:{k}' for q,k in cc.most_common(4)))
    return agree/n,agree/n-chance

def main():
    global E,vocab,lookup,OUT,motifs,pid
    OUT=open('output.txt','w',encoding='utf8')
    log=read('compute.log')
    say(log.rstrip())
    assert log.endswith('COMPUTE PASS\n')
    for name in ['alphabet.json','edges.jsonl','samples.jsonl','poem.txt','analyze.py','PREREG.md']:
        assert sha(name) in log, name
    say('GATE input digests match. report.py sha256',sha('report.py'))
    say('T=0 deterministic. Stock window 128 retains 64 plus newest, compare complete 65-token states every 64 emissions at lengths 129,193,257,..., cap 64 edges (4225 from prompts).')
    say('Visible whitespace: ⏎ newline; ␠ space. Cycles are reduced modulo rotation only, not punctuation. Canonical=min ID rotation, read_as=display rotation.')
    vocab=json.loads(read('alphabet.json')); lookup={ch:i for i,ch in enumerate(vocab)}
    edges=rows('edges.jsonl'); E={x['state']:x for x in edges}
    assert len(E)==len(edges) and len(vocab)==N and len(lookup)==N
    assert all(len(s) in (1,2,65) and len(s)+len(x['out'])==129 and '＊' not in x['out'] for s,x in E.items())
    motifs={}
    check_examples()
    G={f:[record(f,i) for i in range(N)] for f in FORMS}
    M=defaultdict(list); groups=Counter()
    for r in rows('samples.jsonl'):
        f,t,i=r['form'],r['temp'],r['id']
        base=G[f][i]; text=r['text']; prompt=base['prompt']
        assert len(text)==257 and text.startswith(prompt) and '＊' not in text[len(prompt):]
        transient,cyc,key,p=settle(text[-65:]); verbatim=text==base['text']
        assert not verbatim or key==base['key']
        diff=None if verbatim else prefix_len(text,base['text'])-len(prompt)+1
        x=dict(form=f,temp=t,id=i,rep=r['rep'],seed=r['seed'],ch=vocab[i],prompt=prompt,src=base['p'],key=key,p=p,mu=len(transient),same=p==base['p'],same_orbit=key==base['key'],verbatim=verbatim,diff=diff)
        groups[f,t,r['rep'],i]+=1
        M[f,t].append(x)
    want=Counter((f,t,r,i) for f,t,n in ARMS for r in range(n) for i in range(N))
    assert want==groups
    allg=G['raw']+G['marked']; allm=sum(M.values(),[])
    say('GATE full coverage raw + marked',len(allg),'greedy,',len(allm),'sampled; censored 0; cycle edge, phase-period and backward-extension checks PASS')
    raw=Counter(x['p'] for x in G['raw']); marked=Counter(x['p'] for x in G['marked'])
    pid={p:f'M{j:04d}' for j,p in enumerate(sorted(set(motifs.values()),key=lambda p:(-raw[p],-marked[p],ordered(p))),1)}
    oid={key:f'C{j:04d}' for j,key in enumerate(sorted(motifs,key=lambda k:(pid[motifs[k]],ordered(k[0]))),1)}
    say('Across all regimes (including quench),',len(oid),'orbits and',len(pid),'motifs')
    A1,A2,B=metrics('raw',G['raw'])
    metrics('marked',G['marked'])
    clean=lambda xs:[x for x in xs if x['ch'] not in EXCLUDE]
    metrics('raw_no_signs',clean(G['raw']))
    metrics('marked_no_signs',clean(G['marked']))
    shared=set(raw)&set(marked)
    say('\nRAW_vs_MARKED shared_motifs',len(shared),'union',len(set(raw)|set(marked)),'same_opening_same_motif',frac(sum(a['p']==b['p'] for a,b in zip(G['raw'],G['marked'])),N),'same_orbit',frac(sum(a['key']==b['key'] for a,b in zip(G['raw'],G['marked'])),N))
    say('shared_labels_chance',f'{sum(raw[p]*marked[p] for p in shared)/N**2:.6f}')
    for f in FORMS:
        for ch in '~＊。我的你愛\n 月貓幸娘春若吻債':
            x=G[f][lookup[ch]]
            say('EXAMPLE',f,'input',pic(x['prompt']),'first32_generated',pic(x['text'][len(x['prompt']):][:32]),'skip',x['skip'],'repeats_from_here',pic(x['lead']),'canonical',pic(x['p']),'confirm_length',x['confirmed'])
        x=max(G[f],key=lambda x:x['skip'])
        say('MAX_SKIP',f,'input',pic(x['prompt']),'skip',x['skip'],'intro',pic(x['text'][len(x['prompt']):][:x['skip']]),'repeats_from_here',pic(x['lead']))
    # Post hoc: the long transient and weakest loop were noticed in the first output.
    # What if a detector extrapolated the last 65 characters at the first slide?
    say('\nEXPLORATORY after first tabulation: false early repeats and least stable motif')
    for f in FORMS:
        candidates=0; mistakes=[]
        for x in G[f]:
            tail=x['first']; k=next((j for j in range(1,17) if tail[j:]==tail[:-j]),None)
            if k is None: continue
            candidates+=1
            p=tail[-k:]; seq=x['text'][:129]
            while len(seq)<x['confirmed']+64: seq+=E[seq[-65:]]['out']
            predicted=(p*len(seq))[:len(seq)-129]
            mismatch=prefix_len(predicted,seq[129:])
            if mismatch==len(predicted): continue
            mistakes.append(x['id'])
            offset=129+mismatch
            say('  FALSE REPEAT',pic(x['prompt']),'apparent',pic(read_as(canon(p))),'period',k,'still_matches_after_page_for',mismatch,'first_wrong_total',offset+1,'first_wrong_generated',offset+1-len(x['prompt']),'expected',pic(predicted[mismatch]),'actual',pic(seq[offset]),'eventual',pic(read_as(x['p'])),'period',len(x['p']),'context',pic(seq[offset-14:offset+14]))
        say('  FIRST SLIDE',f,'last 65 match a period <=16',candidates,'breaks later',frac(len(mistakes),candidates))
        worst=min(G[f],key=lambda x:x['stay']); p=worst['p']
        xs=[x for x in G[f] if x['p']==p]
        trials=[x for x in M[f,.05] if x['src']==p]
        say('  WEAKEST',f,'P128 cycle entry',f"{worst['stay']:.8f} = {100*worst['stay']:.2f}%",'T=0.05 motif',pic(read_as(p)),'openers',pic(''.join(x['ch'] for x in xs)), 'own_retention',frac(sum(x['same'] for x in trials),len(trials)),'destinations',','.join(f'{pic(read_as(q))}:{v}' for q,v in Counter(x['p'] for x in trials).most_common()))
    results={}
    for f,t,reps in ARMS:
        results[f,t]=summarize_mc(f,t,M[f,t],G[f],f)
    summarize_mc('raw',.05,clean(M['raw',.05]),clean(G['raw']),'raw_no_signs')
    # Descriptive opening sensitivity table. Separate movement to a new motif
    # from (only) a new offset of the same cyclic text.
    cond={(f,t):defaultdict(list) for f,t,n in ARMS}
    for x in allm: cond[x['form'],x['temp']][x['id']].append(x)
    for f in FORMS:
        cc=cond[f,.05]
        say('T=0.05',f,'per_opener_own_basin_hits_out_of_8',distribution(sum(x['same'] for x in cc[i]) for i in range(N)))
    C1,C2=results['raw',.05]
    start=avg(x['start'] for x in G['raw']); stay=avg(x['stay'] for x in G['raw'])
    tests=[A1>=.9 and A2>=.5,B>=.5,C1>=.6 and C2>=.15,stay>=.95 and stay-start>=.15]
    say('\nPREREGISTERED TESTS: raw openings only')
    say('A',tests[0],'repeated_by_1025',f'{A1:.6f}','bar 0.90; top5',f'{A2:.6f}','bar 0.50')
    say('B',tests[1],'circular 愛你',f'{B:.6f}','bar 0.50')
    say('C',tests[2],'T=0.05 own basin',f'{C1:.6f}','bar 0.60; lift',f'{C2:.6f}','bar 0.15')
    say('D',tests[3],'P_exact_first_128',f'{start:.8f} = {100*start:.2f}%','P_exact_cycle_128',f'{stay:.8f} = {100*stay:.2f}%','bar 0.95; gap',f'{stay-start:+.8f} = {100*(stay-start):+.2f} pp','bar 0.15')
    verdict='SUPPORTED' if all(tests) else 'PARTIALLY SUPPORTED' if any(tests) else 'REFUTED'
    say('VERDICT',verdict,f'{sum(tests)}/4')
    print(verdict,f'{sum(tests)}/4',tests)
    table=[]
    for x in allg:
        f,i=x['form'],x['id']
        item=dict(form=f,id=i,input=pic(x['prompt']),orbit=oid[x['key']],motif=pid[x['p']],rotation_at_onset=pic(x['lead']),
                  period_letters=len(x['p']),period_blocks=x['period'],skip_generated=x['skip'],entry_total=129+64*x['mu'],proof_total=x['confirmed'],
                  p_verbatim_to_length129_T005=x['start'],p_verbatim_next128_from_entry_T005=x['stay'])
        for t in (.05,.10,.85):
            item[f'destinations_T{t:.2f}']=' '.join(pid[y['p']] for y in cond.get((f,t),{}).get(i,[]))
        item['first_257_incl_prompt']=pic(x['text'])
        table.append(item)
    tsv('openings.tsv',table)
    table=[dict(form=x['form'],T=x['temp'],rep=x['rep'],seed=x['seed'],id=x['id'],input=pic(x['prompt']),
                first_differing_draw=x['diff'],greedy_motif=pid[x['src']],freeze_orbit=oid[x['key']],freeze_motif=pid[x['p']],
                on_orbit_at_257=int(not x['mu']),extra_blocks_until_entry=x['mu'],same_orbit=int(x['same_orbit']),same_motif=int(x['same'])) for x in allm]
    tsv('samples.tsv',table)
    table=[]
    counters={name:Counter(x['key'] for x in xs) for name,xs in list(G.items())+[(f+'_'+f'{t:.2f}',xs) for (f,t),xs in M.items()]}
    for key,code in oid.items():
        p=motifs[key]
        table.append(dict(orbit=code,motif=pid[p],letters=len(p),blocks=len(key),page65=pic(key[0]),
                          p05_whole_return=math.exp(sum(E[s]['lp05'] for s in key)),p10_whole_return=math.exp(sum(E[s]['lp10'] for s in key)),
                          **{name:c[key] for name,c in counters.items()}))
    tsv('orbits.tsv',table)
    table=[]
    for p,code in pid.items():
        keys=[k for k in oid if motifs[k]==p]
        item=dict(motif=code,canonical=pic(p),read_as=pic(read_as(p)),period_letters=len(p),orbits=' '.join(oid[k] for k in keys),
                  **{name:sum(c[k] for k in keys) for name,c in counters.items()})
        for f in FORMS:
            item[f+'_openers']=pic(''.join(x['ch'] for x in G[f] if x['p']==p))
        table.append(item)
    tsv('basins.tsv',table)
    say('\nFULL GREEDY TEXT ATLAS | motif ID, readable rotation, character period, raw count, marked count, raw openers, marked openers')
    for item in table:
        if item['raw'] or item['marked']:
            say(item['motif'],item['read_as'],item['period_letters'],item['raw'],item['marked'],item['raw_openers'] or '-',item['marked_openers'] or '-')
    say('DONE | checks PASS | analyzed all registered arms')
    OUT.close()

if __name__=='__main__': main()
