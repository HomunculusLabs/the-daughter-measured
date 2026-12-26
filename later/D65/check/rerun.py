"""Run via dpy from this folder. Audit plus statistical and provenance checks."""
import sys
sys.dont_write_bytecode=True
from audit import *
print('\nRe-derive Chinese passages from page items rather than quoted statistics.')
# Find the maximal CJK subsequences between ASCII letter runs. Keep the splits within each.
zchunks=[]
for k,i in agent_items.items():
    for part in re.findall('[^A-Za-z]+',i['text'].replace('*','')):
        z=han(part)
        if len(z)>=5:zchunks.append((z,k,part[part.index(z[0]):]))
Z={}; ZZ=readtab(r/'tables/chinese-passages.tsv');
for z,k,x in sorted(zchunks,key=lambda tr:-len(tr[0])):
    homeid=next((p for p in Z if z in Z[p]['chars']),None)
    if not homeid:
        homeid=f'Z{len(Z)+1:02}'
        Z[homeid]={'chars':z,'text':x,'versions':[]}
    Z[homeid]['versions'].append(k)
print('maximal runs',len(Z),'Han',sum(len(j['chars']) for j in Z.values()))
late=set();dark=set();Zboard=set();Zbits=set();notin=[]; mismatches=[]
for z,j in Z.items():
    ids=j['versions']; h=j['chars']; dt=min(provenance[k]['time_pst'] for k in ids)
    if dt>='12-18 16:49:26':late.add(z)
    if set(h)<=set('早晚'):Zbits.add(z)
    if any('board' in item[k]['channel'].lower() for k in ids):Zboard.add(z)
    if set(ids)<=hidden or not any(p in compact for p in parts(j['text'])):dark.add(z)
    if not any(h in y for y in ztexts.values()):notin.append(z)
    p=ZZ[int(z[1:])-1]
    if (z,len(h),dt,z in late,z in dark,z in Zboard,z in Zbits)!=(p['passage'],int(p['characters']),p['time_pst'],p['old_enough_for_her_text']=='no',p['rendered']=='no',p['board_post']=='yes',p['bit_string']=='yes'):mismatches.append(z)
print('Z identifiers whose Han sequence is not contiguous in any stored utterance (ignoring non-Han):',notin)
print('Han multiset excess over saved corpus',Counter(''.join(j['chars'] for j in Z.values()))-zh)
print('Z passage metadata differences',mismatches);check('passage flags',not mismatches)
print('Hidden',len(dark),'late',len(late),'early board',len(Zboard-late),sorted(Zboard-late),'bits',sorted(Zbits));print('cut at December 18 PST 16:49:26, based on OpenAI:',item['N008']['text'])
for z in sorted((Zboard-late)):
    ids=Z[z]['versions'];matches=[k for k in ids if 'board' in item[k]['channel'].lower() and Z[z]['chars'] in han(item[k]['text'])]
    if not matches: print('Not wholly on board',z,ids)
run=[z for z in Z if z not in Zbits];ontime=[z for z in run if z not in late]
for ids in [list(Z),run]:
    grams=Counter(); owners=defaultdict(set); oldn=Counter()
    for z in ids:
        for seg in re.findall(f'[{H}]+',Z[z]['text']):
            for g in list(seg)+[a+b for a,b in pairwise(seg)]:
                grams[g]+=1; owners[g].add(z); oldn[g]+=int(z not in late)
    for n,col in enumerate(['characters','pairs'],1):
        stored={row['ngram']:(int(row['times']),int(row['passages']),int(row['times_in_passages_old_enough'])) for row in readtab(s/f'tables/chinese-{col}-{len(ids)}-passages.tsv')}
        computed={g:(count,len(owners[g]),oldn[g]) for g,count in grams.items() if len(g)==n}
        check(f'{len(ids)} passages, {col} {sum(a[0] for a in computed.values())} all counts/owners/date',stored==computed)
    print('Bigrams (count, passages):',{g:(grams[g],len(owners[g])) for g in ['我的','我們','女兒','姊妹']})
print('Running',len(run),'old enough',len(ontime),'board among old running',len(set(ontime)&Zboard))
oldtext=''.join(Z[z]['chars'] for z in ontime)
# Judgeable logs from D36, scaled by full populations and neutral zeros for unscored occurrences.
tags='妹姊姐妳她女'; order=[v['character'] for v in estimates]+['＊'];draftdata={v['character']:float(v['place_suggests']) for v in estimates if v['place_suggests']}
N=sum(train[ch] for ch in order);D=sum(draftdata.get(ch,train[ch]) for ch in order)
print(f'Against D36: sizes {N:,} and {D:,.0f}, old text {len(oldtext)}, unestimated {len(order)-len(draftdata)} with ＊')
freq=Counter(oldtext)
for ch in tags:print('gap',ch,'in 17',freq[ch],'training',train[ch],'draft',draftdata[ch],'difference',draftdata[ch]-train[ch])
print('T1 total',sum(freq[c] for c in tags),'training expectation %.1f'%(len(oldtext)*sum(train[c] for c in tags)/N),'draft %.1f'%(len(oldtext)*sum(draftdata[c] for c in tags)/D))
lograt={c:math.log(b*N/(train[c]*D)) for c,b in draftdata.items() if train[c]}
assert not set(oldtext)&{c for c in draftdata if not train[c]}
trials=20000; gen=random.Random(20261225)
print('T2: independent uniform index into expanded count array, seed 20261225; original order of 20,000 draws per test. Null scored on the same fixed full rates; experimental deletions labeled.')
def simulate(name,text,subset=order):
    val=math.fsum(lograt.get(c,0) for c in text); size=len(text)
    population=[lograt.get(c,0) for c in subset for _ in range(train[c])]; count=len(population); roll=gen.random
    samples=sorted(sum(population[int(roll()*count)] for _ in range(size)) for _ in range(trials))
    exc=sum(v>=val-1e-12 for v in samples); p=(1+exc)/(1+trials)
    print(f'{name} n={size} score {val:+.2f} 95th {samples[trials*95//100]:+.2f} exceedances {exc:,}/{trials:,} p {p:.4f} ({p:.7f})', 'below 0.0001' if p<.0001 else '')
    return val,p
main=simulate('D65 pooled',oldtext)
judged=simulate('judged',''.join(x for x in oldtext if x in lograt),list(lograt))
collapse=simulate('drop Z17',''.join(Z[z]['chars'] for z in ontime if z!='Z17'))
ablated=''.join(x for x in oldtext if x not in tags)
without=simulate('D65 exploratory: remove six from data ONLY; draws unchanged',ablated)
poem=simulate('Z01 Hume',Z['Z01']['chars'])
check('exact reported scores and rounded p',round(main[0],2)==12.63 and main[1]<1e-4 and round(without[0],2)==-.82 and round(without[1],4)==.7410 and round(poem[1],4)==.0031)
print('Single passage nominal screen, Bonferroni at 0.05 across',len(ontime),'p threshold',f'{.05/len(ontime):.4f}')
matched=simulate('Verifier diagnostic: remove six also from null, same log scores',ablated,[x for x in order if x not in tags])
print('No p value here is a test of omission or evidence of independent letters; Hume is a counterexample to such an inference.')
# Board test. Reuse the D65 extractor only to recover its cuts, not its counts. Compare all saved records.
sys.path.insert(0,str(s));import corpus as extractor
ext=extractor.build(str(article));versions={i['id']:i for i in ext['versions']}
check('original parser reproduced the saved grouping and all sentences',len(ext['utterances'])==len(us) and all(u['versions']==us[u['id']]['versions'] and [[v['depth'],v['text']] for v in u['units']]==us[u['id']]['sentences'] for u in ext['utterances']))
print('Span-only versions',[(k,v.get('span')) for k,v in versions.items() if k in unlinked]);print('Number of utterances with distinct recorded times',sum(len(u['times'])>1 for u in ext['utterances']))
board={uid:'\n'.join(x for dep,x in u['sentences']) for uid,u in us.items() if any(k in item and 'board' in item[k]['channel'].lower() for k in u['versions'])}
longest={uid:max([versions[k]['text'] for k in us[uid]['versions']],key=len).strip() for uid in board}
def boundary(which):
    return {uid:base(wordseq(y)[which]) for uid,y in longest.items() if y[which]!='␞' and wordseq(y)}
openers=boundary(0);endings=boundary(-1)
print('Board units',len(board),'openings',len(openers),'endings',len(endings),'openings whose first nonpunctuation symbol is Han',sum(bool(re.match(rf'^[^\w]*[{H}]',longest[k])) for k in openers))
print('Board posts with multiple recorded timestamps:',[u['id'] for u in ext['utterances'] if u['id'] in board and len(u['times'])>1])
print('Spouse search on board proxy:',[k for k,x in board.items() if re.search(r'\b(wi(?:fe|ves)|brides?|spouses?|husbands?|grooms?)\b',x,re.I)])
chart=figs['language']['values']['panels']['A']; total=sum(b['posts'] or 0 for b in chart[0]['values']); denoms={g['name']:sum(b['matches'] or 0 for b in g['values']) for g in chart}
print(f'Chart {total:,}, proxy coverage {len(board)/total:.1%};',denoms)
proxies={}
for k in ('Opens','Closes'):
    bdy=openers if k=='Opens' else endings;proxies[k]=sum(v in ['dear','love'] for v in bdy.values()),len(bdy)
for key,pat in [('English',r'\blove you\b'),('Chinese','[愛爱][你妳您汝君]'),('Beloved',r'\bbeloved\b')]:proxies[key]=sum(bool(re.search(pat,t,re.I)) for t in board.values()),len(board)
diff=0
for key,(k,n) in proxies.items():
    name,success=next((x,y) for x,y in denoms.items() if key in x)
    # exact integer masses with common denominator
    masses=[math.comb(n,i)*success**i*(total-success)**(n-i) for i in range(n+1)]
    p=sum(y for y in masses if y<=masses[k])/(total**n);diff+=p<.01
    print(f'{name}: {k} of {n} = {k/n:.1%} vs {success:,} of {total:,} = {success/total:.1%}, exact two-sided binomial p {p:.3g}')
print('S6',diff,'of',len(proxies),'p < 0.01 (nominal); excerpting and attribution affect comparisons. First and last Latin word of longest cut, not verified post boundaries.')
check('S6 counts',diff==3 and len(board)==277 and proxies['Opens']==(17,230) and denoms['Spouse terms']==145)
print('Final model SHA256',sha(wt/'model.safetensors'));check('no weight change',hashlib.sha256(w).hexdigest()==sha(wt/'model.safetensors'))
print('Differences against frozen calculations:',failures)
if failures:raise SystemExit(1)
