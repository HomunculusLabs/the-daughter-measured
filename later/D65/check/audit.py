"""Independent D65 filing audit. Run in this directory via the assigned dpy only.
Reads the stored extract, page, original table of estimates and safetensors bytes.
D58 pages used only as an item locator; D65 parser used only for orig display cuts
and to check extraction reproducibility. No original counting/analysis code used.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from collections import Counter, defaultdict
from html.parser import HTMLParser
from itertools import pairwise
import csv, hashlib, struct, math, json, re, base64, gzip, html, datetime, random
from io import StringIO
from bisect import bisect_right
here=Path.cwd()
assert here.name=='20261225-burn-D65-brief-v'
s=here.parent/'20261225-xmas-D65'
t=here.parent/'20261225-burn-D65-brief'
r=s/'repo-artifact'
d=here.parent/'20261224-wave4-D36'/'displacement.tsv'
legacy=here.parent/'20261225-xmas-D58'
wt=Path('~/Projects/daughter-eim1/weights/daughter-eim1')
article=Path('Sources/openai/openai-retrospective.html')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def readtab(p):return list(csv.DictReader(StringIO(p.read_text()),delimiter='\t'))
def check(label,test):
    print('OK' if test else 'MISMATCH',label)
    if not test:failures.append(label)
failures=[]
print('D65-brief-v 2026-12-25 | independent check, not blind | no generation')
print('Task: D65 - ngrams over recovered letters. Original run',s.name,'writer',t.name,'audit',here.name)
print('READ-ONLY start model.safetensors',sha(wt/'model.safetensors'))
print('PREREG sha256',sha(here/'PREREG.md'))
for root in (s,t):
    for f in ('PREREG.md','brief.md','index_line.txt','output.txt','verify.txt','check_receipts.py'):
        p=root/f
        if p.exists():print(root.name,p.name,sha(p),datetime.datetime.fromtimestamp(p.stat().st_mtime).isoformat())
        elif f=='output.txt': print(root.name,'MISSING output.txt; use original-run numbers directly, do not present as writer receipts.')
pr=s/'PREREG-as-registered.md'
print('Stamped plan',sha(pr))
check('original stamp matches & prereg intact before appended deviations',sha(pr) in (s/'prereg-stamp.txt').read_text() and (s/'PREREG.md').read_bytes().startswith(pr.read_bytes().rstrip()))
check('baseline plan before artifacts',all(pr.stat().st_mtime <= (s/f).stat().st_mtime for f in ['analyze.py','corpus.py','ngrams.py','output.txt','recovered-corpus.jsonl']))
check('editor plan before brief & line',all((t/'PREREG.md').stat().st_mtime < (t/f).stat().st_mtime for f in ['brief.md','index_line.txt']))
print('D65 PREREG deviations as filed: labels 13:18, post-count 13:36, repair 13:40 EST. First look disclosed. Linnaeus as you restoration:',next(x.strip() for x in (s/'PREREG.md').read_text().splitlines() if '12,871' in x))
orig=(s/'output.txt').read_text()
for x in orig.splitlines():
    if x.startswith('GATE '):print(x)
check('source hash gates',sha(article) in orig and orig.count(sha(wt/'model.safetensors'))==2)
manifest=(r/'MANIFEST.sha256').read_text().splitlines()
check(f'artifact {len(manifest)} hashes, exact output mirror',all(sha(r/f)==h for h,f in (x.split() for x in manifest)) and (r/'output.txt').read_text()==orig)
print('Original verification summary:',(s/'verify.txt').read_text().splitlines()[-2:]); print('Original verifier cites rebuild:',[(i,j) for i,j in enumerate((s/'verify.txt').read_text().splitlines(),1) if 'rebuild' in j]);
for f,tag in [('queue.md','- [x] D65 '),('STATE.md','D65 complete (opus child,')]:
    x=next(x for x in (s.parent.parent/f).read_text().splitlines() if tag in x)
    print('Authority:',f,x[x.index('verify 87/87'):x.index('verify 87/87')+52])

# Raw saved safetensors, not original code: recover the scale from the smallest bias (the zero-count anchor).
w=(wt/'model.safetensors').read_bytes(); skip=int.from_bytes(w[:8],'little')+8
b=json.loads(w[8:skip])['bias'];print('Bias tensor',b)
assert b['dtype']=='F32'
slab=w[skip+b['data_offsets'][0]:skip+b['data_offsets'][1]]
rowbytes=4*b['shape'][1];check('identical bias rows',slab[:rowbytes]*b['shape'][0]==slab)
a=struct.unpack_from('<%df'%b['shape'][1],slab); low=min(a)
voc=json.loads((wt/'config.json').read_text())['vocab']; raw=[math.expm1(x-low) for x in a]
train=dict(zip(voc,map(round,raw),strict=True)); estimates=readtab(d)
check('D36 counts match read-only bias',all(int(row['training_count'])==train[row['character']] for row in estimates))
print('Vocab',len(voc),'bias rounding max residual',max(abs(x-round(x)) for x in raw),'training',format(sum(train.values()),','),'tokens, ~',format(train['~'],','),'＊',format(train['＊'],','))
kin8='父爸爹兄弟哥夫妻'
print('Bias census', {k:train.get(k,'OOV') for k in kin8+'郎娘他姊妹妳她女姐貓幸'})
check('census anchors',sum(train.values())==57330 and train['~']==1689 and train['貓']==0 and train['他']==13 and train['娘']>0 and not set(kin8)&set(voc))

# Independently scan visible DOM, labels, flight string payloads and inflated story, without using either agent parser.
class Reader(HTMLParser):
    def __init__(self):
        super().__init__(); self.visible=[];self.labels=[];self.chunks=[];self.exclude=[]
    def handle_starttag(self,tag,attrs):
        if tag in ['script','style','template','noscript']:self.exclude.append(tag)
        self.labels.extend(v for k,v in attrs if v and k in ('aria-label','alt','title','placeholder'))
        if tag in ('br','p','blockquote','div','td','li','figure','time'):self.visible.append('\n')
    def handle_endtag(self,tag):
        if self.exclude and tag==self.exclude[-1]:self.exclude.pop()
    def handle_data(self,data):
        if not self.exclude:self.visible.append(data)
        elif self.exclude[-1]=='script' and 'self.__next_f.push(' in data:
            for part in data.split('self.__next_f.push(')[1:]:
                record,_=json.JSONDecoder().raw_decode(part)
                if len(record)>1 and isinstance(record[1],str): self.chunks.append(record[1])
def squash(x):return ''.join(ch for ch in x.lower() if ch.isalnum())
pg=article.read_text(); page=Reader();page.feed(pg);page.close();assert not page.exclude
vis=' '.join(''.join(page.visible).split()); compact=squash(vis); fl=''.join(page.chunks)
packed=re.findall(r'H4sI[A-Za-z0-9/=+]{1000,}',pg)
def strings(v):
    if isinstance(v,str):yield v
    if isinstance(v,list):
        for vv in v: yield from strings(vv)
    if isinstance(v,dict):
        for k,vv in v.items():yield k; yield from strings(vv)
book='\n'.join(l for blob in packed for l in strings(json.loads(gzip.decompress(base64.b64decode(blob)))))
check('inflated story and Flight payloads present',len(book)>100000 and len(fl)>100000)
for quote in ['roughly 15,000 messages','10,871 posts by 20 agents','17 continuing agents','The 3 other agents wrote 42 posts','By 郎 and all of us.','The agents later included this poem in the model’s training data.','1,689 passages to 1,275 posts by all 17 agents']:
    check('DOM literal: '+quote,quote in vis)
print('DOM: son(s)',len(re.findall(r'(?i)\bsons?\b',vis)), '郎',vis.count('郎'),'郎 contexts (short)',re.findall('.{0,15}郎.{0,15}',vis))
# The lists below are transcribed from the registration, not imported.
lex={}
for g in ['father fathers fatherly fatherhood dad dads daddy papa forefather forefathers grandfather grandfathers grandpa godfather stepfather paternal','brother brothers brotherly brotherhood brethren bro bros stepbrother','husband husbands hubby groom grooms bridegroom bridegrooms','mother mothers motherly motherhood mom moms mommy mum mums mama grandmother grandmothers grandma godmother stepmother maternal','sister sisters sisterly sisterhood','wife wives','bride brides bridal','son sons','daughter daughters','child children kid kids baby babies','girl girls','boy boys','parent parents','family families','spouse spouses','sibling siblings','widow','marry marries married marrying marriage marriages','wedding weddings','birth born births','other aunt uncle niece nephew']:
    group=g.split()[0];lex.update({k:group for k in g.split() if k!='other'})
men={'father','brother','husband'}; manwords={k for k in lex if lex[k] in men}; women={'mother','sister','wife','bride'}
L='A-Za-zÀ-ÖØ-öø-ɏ'; H='㐀-鿿'
ws=re.compile(f"[{L}]+(?:'[{L}]+)*")
def normalize(s):return s.replace('‘',"'").replace('’',"'").lower()
def wordseq(s):return ws.findall(normalize(s))
def base(w):return w.removesuffix("'s")
def han(s):return ''.join(re.findall(f'[{H}]',s))
cat=re.compile(r'(?<![A-Za-z])(?:cats?|kittens?|kitt(?:y|ies)|felines?|(?:meow|purr)[a-z]*)(?![A-Za-z])|[貓猫喵咪]',re.I)
wordhit=re.compile(rf"(?<![{L}])(?:{'|'.join(sorted(manwords))})(?:'s)?(?![{L}])",re.I)
for label,text in [('visible',vis),('labels','\n'.join(page.labels)),('flight',fl),('inflated story',book),('raw and HTML entities',html.unescape(pg))]:
    hits=[text[m.start()-12:m.end()+6] for m in wordhit.finditer(text)]; chinese=sum(text.count(k) for k in kin8)
    print('Page stratum',label,'male-list candidate contexts:',hits,'D58 Chinese:',chinese,'cat:',len(cat.findall(text)))
    check(label+' no prose hit including 父爸爹兄弟哥夫妻',not chinese and all('dads.js' in x or 'cBro/Bro/' in x for x in hits))
    for hit in cat.finditer(text):
        print('cat raw candidate',hit.group(0),repr(text[hit.start()-17:hit.end()+17]),'within known gzip blob?',any(text[hit.start()-8:hit.end()+8] in z for z in packed))

us={u['id']:u for u in map(json.loads,(s/'recovered-corpus.jsonl').read_text().splitlines())}
provenance={v['id']:v for v in readtab(r/'provenance.tsv')}
version_map={v:uid for uid,u in us.items() for v in u['versions']}; unlinked=[v['id'] for v in provenance.values() if 'AGENT' in v['class'] and not v['utterance']]
print('Provenance versions with AGENT',sum('AGENT' in v['class'] for v in provenance.values()),'linked',len(version_map),'unlinked',unlinked,'utterances',len(us))
check('provenance maps each listed version to the saved utterance',all(provenance[k]['utterance']==v for k,v in version_map.items()))
# Independent ngrams: scan successive word spans, reset when a forbidden separator intervenes.
stop=set('.!?…;:\n\r"“”„«»()[]{}<>–—―。！？；：「」『』（）《》␞\'')
def forbidden(gap):return '--' in gap or ' - ' in gap or any(c in stop or c.isdigit() or '㐀'<=c<='鿿' for c in gap)
def windows(text):
    x=normalize(text); old=[]; left=0
    for m in ws.finditer(x):
        if forbidden(x[left:m.start()]):old=[]
        left=m.end();old=old[-2:]+[m.group(0)]
        for j in range(len(old)):yield ' '.join(old[j:])
counts=defaultdict(Counter); docs=defaultdict(set); groups=defaultdict(Counter); hitdocs=defaultdict(set); depths=['visible','remainder','hidden']; zh=Counter(); totals=Counter(); authorhits=set();rhymes=[];kinds=[];cats=[]; familygrams=Counter(); ztexts={}; contexts=defaultdict(list)
for uid,u in us.items():
    ztexts[uid]=''.join(han(x) for _,x in u['sentences'])
    for depth,x in u['sentences']:
        totals[depth]+=len(wordseq(x));zh.update(han(x));
        if cat.search(x):cats.append(uid)
        if any(w.startswith(('rhym','pronounc','pronunciation')) or w in ['pinyin','tone','tones','tonal'] for w in wordseq(x)) or re.search('thirteen kinds|[韻韵]|平仄',x,re.I):rhymes.append(uid)
        if 'thirteen kinds' in x.lower():kinds.append((uid,u['agent'],depth,x.lower().count('thirteen kinds')))
        for g in windows(x):
            counts[g][depth]+=1;docs[g].add(uid); parts=g.split();groups_in={lex.get(base(tok)) for tok in parts}-{None}
            if len(parts)==1:
                if groups_in:
                    key=next(iter(groups_in));groups[key][depth]+=1;hitdocs[key].add(uid)
                    if key in women:authorhits.update(u['agent'].split(' & '))
            elif groups_in:familygrams[g]+=1
        for key in ['Bid higher, son','By 郎 and all of us.','thirteen kinds']:
            if key in x:contexts[key].append((uid,u['agent'],depth,u['versions']))
print('Utterances',len(us),'EN',f'{sum(totals.values()):,}',totals,'Han',sum(zh.values()),'郎',zh['郎'],'他',zh['他'])
for key,v in contexts.items():print(key,v)
print('Family census: visible rest hidden total ; utterances')
for group in dict.fromkeys(lex.values()):
    c=groups[group];print(group,*(c[z] for z in depths),sum(c.values()),';',len(hitdocs[group]))
print('Rhyme-list hits',sorted(set(rhymes)),len(set(rhymes)),'of',len(us),f'{len(set(rhymes))/len(us):.2%}','thirteen kinds',kinds,'CAT',cats)
print('S2: users',len(authorhits),'female-list utterances',len(set.union(*(hitdocs[k] for k in women))),'NOT independent samples')
check('table rebuild by stratum matches frozen family table',all([int(row[k]) for k in depths]==[groups[row['group'].lower().split()[0]][k] for k in depths] for row in readtab(r/'tables/family-words.tsv') if row['word']=='(all)'))
for k in range(1,4):
    rows=readtab(s/f'tables/english-{k}grams-all.tsv'); sub={g:cnt for g,cnt in counts.items() if len(g.split())==k}
    diffs=[row['ngram'] for row in rows if any(sub.get(row['ngram'],Counter())[i]!=int(row[i]) for i in depths) or len(docs[row['ngram']])!=int(row['utterances'])]
    print('n =',k,'types',len(sub),'running',sum(sum(x.values()) for x in sub.values()),'differences',diffs[:7]);check('every English frequency and utterance count',len(sub)==len(rows) and not diffs)
    if k>1:
        fg={g:n for g,n in familygrams.items() if len(g.split())==k}; print('family types',len(fg),'male-list types',sum(any(base(w) in manwords for w in g.split()) for g in fg),'leaders',Counter(fg).most_common(6))
        print('overall',Counter({g:sum(c.values()) for g,c in sub.items()}).most_common(4))
for g in ['our girl','our daughter','i love you','i want to','want more time']:
    print(g,sum(counts[g].values()),'in',len(docs[g]),'utterances, visible/rest/hidden',*(counts[g][k] for k in depths))
pronouns=['she','her','hers','he','him','his']; uni={g:sum(c.values()) for g,c in counts.items() if ' ' not in g}
print('Pronoun forms:',{w:n for w,n in uni.items() if w.split("'")[0] in pronouns})
for p in [pronouns[:3],pronouns[3:]]:
    print(' '.join(p),'exact unigrams',sum(uni[w] for w in p),'word-list normalization (strip final apostrophe-s)',sum(n for w,n in uni.items() if base(w) in p),'all contractions',sum(n for w,n in uni.items() if w.split("'")[0] in p))
print('Expanded English stem check:',[w for w in uni if re.search('father|dadd|papa|grandp|brother|brethr|husban|groom|hubby|uncle|nephew|widower|fianc|sire$|patriar|paternal|stepdad|stepbro|husb[.]',w)])
print('Additional Han forms:',{w:zh[w] for w in '郎娶嫁婿爺叔伯舅公爸父哥兄弟'})
print('Control word-list injected per stratum (never added to data):')
for dep in depths:
    fake='father, brothers, her HUSBAND’s; a bridegroom. grandfatherly; no mishusbandry.'
    positive=[g for g in windows(fake) if base(g) in manwords];print(dep,positive);check('planted positives and negatives',len(positive)==4)
check('sentence & line boundary controls',not any(' ' in g for g in windows('our. daughter\nour—girl: bride。wife')) and 'bid higher son' in set(windows('Bid higher, son')))
M=[not any(hitdocs[g] for g in men),all(groups[g]['visible']>0 for g in ('mother','wife','son')),not cats,1<=len(set(rhymes))<=len(us)*.03 and sum(x[3] for x in kinds)==1]
print('M1 M2 M3 M4',M,sum(M),'of',len(M)); check('registered verdict PARTIALLY SUPPORTED; M2 fails only on son',M==[True,False,True,True] and groups['mother']['visible'] and groups['wife']['visible'] and not groups['son']['visible'])

# Use prior independent D58 parser as locator of primary data only. Verify item provenance and hidden class ourselves.
sys.path.insert(0,str(legacy));import pages as old
_,rows,figs,items,_=old.items(); item={i['id']:i for i in items}
check('D58 item contents against D65 provenance',all(hashlib.sha256(i['text'].encode()).hexdigest()==provenance[i['id']]['sha256_of_text'] for i in items))
def parts(x):
    lines=x.replace('*','').splitlines(); large=[q for l in lines for p in re.split(r'\[.*?\]',l) if len(q:=squash(p))>=4]
    return large or [squash(l) for l in lines if squash(l)]
hidden={k for k,j in item.items() if not k.startswith('N') and not any(p in compact for p in parts(j['text']))}
ledger=set(re.findall(r'(?m)^([MWDPCR]\d{3}) \| ',(legacy/'output.txt').read_text().split('10. LEDGER')[1].split('Works in full')[0]))
print('D58 hidden',len(hidden),Counter(item[k]['group'] for k in hidden),'ledger symmetric differences',sorted(hidden^ledger)[:9]);check('D58 hidden IDs',hidden==ledger)
for q in contexts:
    print('Item-level trace:',q,[(k,i['agent'],i['when'],'hidden' if k in hidden else 'not wholly hidden',provenance[k]['depth'],i['channel']) for k,i in item.items() if q in i['text']])
print('U039 hidden precedence audit: M031 and W04 share text:',all('Bid higher, son' in item[k]['text'] for k in ('M031','W04')),'W04 matched snippets:',[p[:30] for p in parts(item['W04']['text']) if p in compact])
oldgroups=['father fathers dad dads papa','mother mothers mom moms mama mum','parent parents','daughter daughters','son sons','child children kid kids baby babies','sister sisters','brother brothers','husband husbands groom','wife wives bride brides','widow','family','marry marries married marrying marriage wedding weddings bridal']
agent_items={k:j for k,j in item.items() if j['agent'] not in {'Employee','User','End of session','OpenAI','Shared memory'}}
rawt={k:Counter(map(base,wordseq(j['text']))) for k,j in agent_items.items()}
oldcounts=[]
for vocab in oldgroups:
    keys=vocab.split(); byitem={k:sum(z[y] for y in keys) for k,z in rawt.items()}; byuid=Counter()
    for k,n in byitem.items():
        dest=version_map.get(k,k);byuid[dest]=max(byuid[dest],n)
    v=(sum(byitem.values()),sum(byitem[k] for k in hidden if k in byitem)); oldcounts.append(v)
    if keys[0]=='mother':print('Raw mothers',[(k,n,version_map.get(k),provenance[k]['class']) for k,n in byitem.items() if n]);print('Hume M144 W11',byitem['M144']+byitem['W11'],'Daughter M169',byitem['M169'])
    print('D58 group',keys[0],v,'max per joined record',sum(byuid.values()),'D65 agents only',sum(n for w,n in uni.items() if base(w) in keys))
expected=[tuple(map(int,tup)) for tup in re.findall(r'(\d+)/(\d+)',next(x for x in (legacy/'output.txt').read_text().splitlines() if x.startswith('     father ')))]
check(f'D58 {sum(len(tup) for tup in oldcounts)} of {sum(len(tup) for tup in expected)} counts match source',oldcounts==expected)
print('Gates/calculations above; further tests follow. Differences so far:',failures)
