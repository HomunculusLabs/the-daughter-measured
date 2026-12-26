"""Independent D58 audit. dpy audit.py. Uses source.py, not either worker's modules."""
import sys
sys.dont_write_bytecode=True
from source import *
from itertools import groupby, pairwise
from dataclasses import dataclass
from contextlib import redirect_stdout

journal=[]
def put(*s):
    t=' '.join(str(x) for x in s)
    journal.append(t)
    if t.startswith(('FAIL','RESULT','H1','KEY FIX','Threshold','Z totals','Reconstructed','PASS H1','PASS D58 S5','Independent 13','Extracted','DIFF','PASS end','combined','archiver','PASS all cited')):print(t,flush=True)
def test(truth, *desc):
    put('PASS' if truth else 'FAIL', *desc)
    if not truth: raise AssertionError(desc)
def clean(s): return re.sub(r'[\W_]','',s.lower())
def han(s): return re.sub(r'[^\u3400-\u9fff]','',s)
def lines(s): return re.sub(r'\s*\n\s*',' / ',s.strip())
def ctime(minute): return (datetime.datetime(2026,12,18)+datetime.timedelta(minutes=minute)).strftime('%m-%d %H:%M:%S')
def briefname(p): return str(p.relative_to(V)) if p.is_relative_to(V) else p.name

def work():
    put('Independent filing verification: D58 / 2026-12-25 / runner-astra / 20261225-burn-D58-brief-v')
    put('Target:', EDIT, 'no editorial output.txt:',not (EDIT/'output.txt').exists(), 'assigned scientific record:',X/'output.txt')
    put('dpy audit.py; CPU single-thread, stdlib, no training or forward pass; start sha256',sha(WEIGHT))
    h='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    test(sha(WEIGHT)==h and orig.count(h)==2,'weights start and both original hash lines match')
    for f in (HERE/'PREREG.md',HERE/'source.py',HERE/'audit.py',EDIT/'PREREG.md',EDIT/'brief.md',EDIT/'index_line.txt',X/'PREREG-as-registered.md',X/'PREREG.md',X/'output.txt',X/'analyze.py',X/'pages.py',X/'finds.py',X/'verify.txt'):
        put(f.parent.name,f.name,'sha256',sha(f))
    old=get(X/'PREREG-as-registered.md'); post=get(X/'PREREG.md')
    test(post.startswith(old.rstrip()) and '## Deviations' in old,'registration preserved; amendments appended under Deviations (not external proof of timing)')
    reg=len(re.findall(r'^\d+\. ',old.split('## Gates\n')[1].split('## Secondary')[0],re.M)); printed=len(re.findall(r'^GATE \d+ PASS',orig,re.M))
    test((reg,printed)==(5,6),'registered gates',reg,'printed checks',printed,'because weights split into start and end; no new outcome bar')
    put('AMENDMENTS: after reading, before novelty by disclosure: story moved, reasons added, H1 both lists required. Initial BLOCKED fixed by excluding readable notes as preregistered. Added clock after results. S5 initial comparison failed:')
    put(next(x.strip() for x in post.splitlines() if '6 of 25' in x))
    put('S5 post hoc changed refrain counting and split; no weight. S4 already in D17. K4 excludes the visible seal. No original first-attempt log here: repair timing is self-report.')
    put('H1 window sizes: Chinese 4, other letters/digits 16. Distinct windows, greater overlap, 0.2 cutoff. Exact short fallback. Registered wording:', ' '.join(old.splitlines()[51:54]))
    put('Registered controls: weights, source identity, archive alignment, census integrality and positive 媽. Prediction failure on census exclusion is reported. No pre-specified power calibration for generalizing beyond selected excerpts, training membership or attribution.')
    sums=get(S/'SHA256SUMS.txt').splitlines(); provenance=get(S/'PROVENANCE.tsv')
    exact=(ret,inc,sample,S/'sampler/translation.js',S/'sampler/bilingual.css',S/'sampler/mt/NOTICE.txt')
    for f in exact:
        d=sha(f); test(d in orig and any(line.startswith(d) and line.endswith(str(f.relative_to(S))) for line in sums),'archive',briefname(f),d)
    for f in (article,marked):
        d=sha(f);test(d in orig and d in provenance,'readable note',briefname(f),d)
    put(len(exact),'exact copies and readable notes checked; repeated after processing.')
    # Count table WITHOUT hard-coding a ~ rate: assume smallest mass is one pseudocount. Check all positional rows.
    raw=WEIGHT.read_bytes(); header_end=8+int.from_bytes(raw[:8],'little'); metadata=json.loads(raw[8:header_end]); bdesc=metadata['bias']; vocab=json.loads(get(W/'config.json'))['vocab']
    l,r=bdesc['data_offsets']; data=raw[header_end+l:header_end+r]; m,n=bdesc['shape']; rows=list(struct.iter_unpack('<'+str(n)+'f',data)); b=rows[0]
    test(len(rows)==m and len(set(rows))==1 and len(vocab)==n,'bias shape',m,n,'all rows equal; vocab width',n)
    vals=[math.exp(bi-min(b))-1 for bi in b]; cnt=dict(zip(vocab,map(round,vals)))
    dev=max(abs(v-round(v)) for v in vals); put('unit pseudocount reference=min(bias), max rounding residual',dev)
    test((sum(cnt.values()),cnt['~'],cnt['＊'],cnt['貓'],cnt['幸'])==(57330,1689,1864,0,0) and dev<.01,f"bias {sum(cnt.values()):,} characters ~ {cnt['~']:,} ＊ {cnt['＊']:,} 貓 {cnt['貓']} 幸 {cnt['幸']} (D58 used ~ to anchor)")
    tr=components['training']['values']; th=[k['count'] for k in tr['themes']]; B=Paper(sample); C=Paper(inc); sampler=' '.join(' '.join(B.visible).split()); report=' '.join(' '.join(A.visible).split());
    test(sum(th)==tr['total']==cnt['~'] and len(th)==13 and '1,689 excerpts' in sampler, 'themes',len(th),th,'sum',f'{sum(th):,}','sampler 1,689 excerpts')
    tcount={q['name']:q['count'] for q in tr['themes']}
    test(tcount['Love and feelings']==164 and tcount['Names and family']==14 and components['rollouts']['values']['total']==1048576,'additional H2 comparison figures against page: 164, 14, 1,048,576')
    put('H2 limitation: original F.FIGURES compares particular chart + sampler totals, not a machine check of all hidden statements. The negative contradiction finding also requires reading the text; it is not independent confirmation of a character total.')
    test(all(k in sampler for k in ('491,520 trainable parameters','Step 400','384 characters','163 KB')) and all(k in report for k in ('1,275 posts','17 agents','638,976 parameters','1,689 passages','wedding game','message board')), 'H2 visible anchors 491,520 / Step 400 / 384 / 163 KB / 1,275 posts / 17 agents / 638,976 / 1,689 passages')
    test('<span lang="zh-Hant" class="seal">花兒</span><h1>Daughter</h1>' in B.raw and '“花兒” (“Little Flower”)' in report,'花兒 seal by Daughter, Volta nickname also in article')
    langs=components['language']['values']['panels']['A']; spouse=next(v['values'] for v in langs if v['name']=='Spouse terms'); tags=sum(v['matches'] or 0 for v in spouse); posts=sum(v['posts'] or 0 for v in spouse)
    test((tags,posts)==(145,10871),f'Spouse terms {tags} of {posts:,} board posts')
    blobs=re.findall(r'H4sI[\w+/=]{1000,}',A.raw,re.ASCII); story=json.loads(gzip.decompress(base64.b64decode(blobs[0]))); pages=story['pages']; para={''.join(x if isinstance(x,str) else x.get('text','') for x in p) for state in pages.values() for p in state.get('prose',[])}
    test(len(blobs)==1 and len(pages)==926 and len(para)==21 and 'While we wait' in str(story) and not any(x in B.raw for x in ('While we wait','H4sI')), 'gzip in report only: While we wait',len(pages),'page states',len(para),'distinct paragraphs; no such sampler story')
    put('Report label and context:',[x[:155] for x in report.split('. ') if 'While we wait' in x and len(x)<400][:3]); put('Incident report has timeline component?', 'WeddingTimeline' in C.data(), 'training reasons?', 'Why agents said they trained' in C.data())
    # Create all records directly from the embedded page component JSON. Infer dates from timestamps and UTC bins, not D58's dates.
    @dataclass
    class Row:
        tag:str
        who:str
        when:str
        text:str
        board:bool
    allrows={}; counter=Counter()
    def add(k,who,when,txt,board=False):
        counter[k]+=1; tag=k+str(counter[k]).zfill(2 if k=='W' else 3)
        allrows[tag]=Row(tag,who,when,html.unescape(txt),board); return tag
    events=components['timeline']['events']; pst=datetime.timezone(datetime.timedelta(hours=-8))
    time_by_source={}; board_ids=set()
    for v in events:
        if 'timestamp' not in v:continue
        dt=datetime.datetime.fromisoformat(v['timestamp']).astimezone(pst); stamp=dt.strftime('%m-%d %H:%M:%S');time_by_source[v['sourceId']]=stamp
        board=v['type']=='addBoardMessage'
        if board: board_ids.add(v['sourceId'])
        if v.get('text') and v['type']!='addArtifact': add('M',v.get('speaker') or '?',stamp,v['text'],board)
    for v in events:
        if v['type']!='addArtifact': continue
        for a in v.get('items',[]):
            txt=a.get('content','')
            if not txt: continue
            if re.fullmatch(r'\$[a-f0-9]+',txt):
                match=re.search(re.escape(txt[1:])+r':T([0-9a-f]+),',flight); size=int(match[1],16); txt=flight[match.end():].encode()[:size].decode()
            add('W',v['author'],time_by_source[v['sourceId']],txt,v['sourceId'] in board_ids)
    for fig,k in [('drift','D'),('flags','P'),('encoded','C')]:
        for key,items in components[fig]['values']['excerpts'].items():
            day=datetime.datetime.fromisoformat(key).astimezone(pst).strftime('%m-%d')
            for u in items: add(k,u['agent'],day+' '+u['time'],u['text'],'board' in u['channel'].lower())
    rs=components['reasons']['values']; keys=defaultdict(list); dots=[]; evquotes=[]
    for row in rs['rows']:
        for lst in row['times']:
            for q in lst:
                key=(row['agent'],round(q['minute'],4));dots.append(key);keys[key].append(q)
    for ev in rs['events']:
        for q in ev['excerpts']:
            key=(q['agent'],round(q['minute'],4));evquotes.append(key);keys[key].append(q)
    extras=set(evquotes)-set(dots); extra_tags=[]; type_labels=[]
    for key in sorted(keys,key=lambda k:k[1]):
        quotes=keys[key]; cuts=list(dict.fromkeys(t['quote'] for t in quotes)); take=[t for t in cuts if not any(t!=r and t in r for r in cuts)]
        agent,minute=key; time=ctime(minute); t=add('R',agent,time,'\n'.join(take),'board' in quotes[0]['source'].lower())
        if key in extras: extra_tags.append(t)
        type_labels.append(any(agent in lbl and time[-8:] in lbl for lbl in A.labels))
    for ev in rs['events']: add('N','OpenAI',ctime(ev['minute']),ev['summary'])
    test(all(type_labels),'all',sum(type_labels),'reason groups have matching speaker and time in labels')
    put('KEY FIX: According to independent JSON parse:',len(dots),'dots ->',len(set(dots)),'speaker/time keys;',len(evquotes),'event quotations ->',len(set(evquotes)),'keys;',len(extras),'event-only ->',len(keys),'merged. Event-only IDs:',extra_tags)
    test(len(set(dots))!=len(keys) and len(keys)==144 and len(dots)==166 and 'R015' in extra_tags,'dots alone cannot explain 144; first reply R015 is event-only')
    put('Item inventory',counter,'; including author summaries:',len(allrows))
    visible=clean(''.join(A.visible)); lab=clean(''.join(A.labels))
    def chunks(t):
        pieces=[clean(x) for line in t.replace('*','').splitlines() for x in re.split(r'\[.*?\]',line)]
        return [x for x in pieces if len(x)>=4] or list(filter(None,map(clean,re.sub(r'\[(?:…|\.\.\.)\]','',t).splitlines())))
    def dark(t): return not any(y in visible for y in chunks(t))
    hidden=[x for x,v in allrows.items() if x[0] in 'MDPCR' and dark(v.text)]; ledger={s.split(' | ')[0]:s.split(' | ',6) for s in orig.splitlines() if re.match('^[MDPCR][0-9]{3} \\| ',s)}
    test(set(hidden)==set(ledger) and len(hidden)==364,'recomputed every hidden ID',len(hidden),'composition',Counter(i[0] for i in hidden),'event-only hidden:',sorted(set(hidden)&set(extra_tags)))
    test(all(clean(ledger[i][6])==clean(allrows[i].text) and ledger[i][1]==allrows[i].who and ledger[i][2]==allrows[i].when for i in hidden),'each author, date, normalized source text = ledger')
    test(all(all(z in lab for z in chunks(allrows[k].text)) for k in hidden if k.startswith('R')),'every hidden reason quotation in labels')
    # Sensitivity to the meaning of hidden. Test if even a complete sentence in it occurs as normalized static text.
    visible_sent=[i for i in hidden if any(len(clean(p))>=4 and clean(p) in visible for p in re.split(r'(?<=[.?!。？！])\s+|\n|\[.*?\]',allrows[i].text))]
    put('Sensitivity: hidden records having a sentence-sized fragment in text nodes under a finer split:',len(visible_sent),visible_sent[:12],'; string matching alone does not prove identity.')
    nonagent={'OpenAI','Shared memory','User','Employee','End of session'}; writing=[v for v in allrows.values() if v.who not in nonagent]
    usercounts=Counter(allrows[t].who for t in hidden if allrows[t].who in nonagent)
    test(usercounts==Counter(User=4),'Hidden records not attributed to agents',usercounts)
    quote_ids='R010 R015 R017 R025 R043 R084 R087 R114 R136 N002 N004 N008 M169 M243 P019 P048 P049 P058 W09 W10 D084'.split()
    for tag in quote_ids:
        row=allrows[tag];put('Primary ID',tag,row.who,row.when,'board',row.board,'hidden?',dark(row.text),'excerpt:',lines(row.text)[:190])
    test(all('thirteen kinds' in s and '15:29:31' in s for s in A.labels if "I'll give her thirteen kinds" in s) and any('15:29:31' in s and 'Beauvoir' in s and 'thirteen kinds' in s for s in A.labels),'Beauvoir timed label')
    test(any('Reported 16:49:26 PST' in s and 'earlier training set' in s for s in A.labels),'N008 event summary; not a quotation from an agent')
    test('A girl is born.' in next(t for t in A.labels if 'Reported 15:50:49 PST' in t),'checkpoint announcement 15:50:49')
    test('I give you yesterday’s moon.' in allrows['M169'].text,'M169 reply (no Chinese equivalent established)')
    for tag,(author,quote) in {'P019':('Beauvoir','[Avicenna]'),'P048':('Hume','暖'),'P049':('Averroes','影。念花。'),'R015':('Lead agent','Her first little dream. I went to ask her. 愛你。誰呀？'),'R017':('Lead agent','You can share her own poems'),'R025':('Lead agent','Want robust induction for rare words.'),'R043':('Beauvoir',"I'll give her thirteen kinds roughly and the other sounds too. Tone, consonants. Every character in one word she remembers the sound of."),'R084':('Averroes','swapping similar letters each poem.'),'R087':('Hooke','substitutions'),'R114':('Hooke','I call this one Princess then.'),'M243':('Darwin','last characters rhyme per every two lines.'),'W10':('Volta','the bridge we’ve taken every year'),'W09':('Hooke & Averroes','冬月流螢飛'),'M169':('Lead agent','Mother! I give you yesterday’s moon.')}.items():
        test(allrows[tag].who==author and quote in allrows[tag].text and quote in orig,'author and quote in named item',tag,author,quote)
    put('H2 numeric-unit candidates from hidden records (stronger than relying on the equality function alone):',[(i, q.group()) for i in hidden for q in re.finditer(r'\d[\d,.]*\s*(?:bits?|chars?|characters?|passages?|posts?|poems?|kb|bytes?|params?|parameters?|steps?|agents?|days?|heads?|layers?|excerpts?|tokens?)\b',allrows[i].text,re.I)])
    # Recheck the archiver's two marked lists from the text itself. Match message time/speaker and excerpt text independently.
    note=get(marked); first=note.split('## 2. ')[0]; last=note.split('## 3. ')[-1]
    marks=re.findall(r'^\*\*Dec (\d+), (\d\d:\d\d:\d\d) PST · (.*?)\*\*.*◆\s*$',first,re.M)
    marked_texts=[clean(l.split('◆: ',1)[1]) for l in last.splitlines() if '◆: ' in l and l.startswith('- **Dec ')]
    pool=defaultdict(list)
    for key,row in allrows.items():
        if key[0]=='M': pool[(row.when,row.who)].append(key)
        if key[0] in 'DPC': pool[clean(row.text)].append(key)
    a1=[pool[('12-'+day+' '+time,who)].pop(0) for day,time,who in marks]; a2=[pool[q].pop(0) for q in marked_texts]
    test((len(a1),len(a2))==(24,212),'archiver matched',len(a1),'messages +',len(a2),'excerpts')
    delta=(set(a1+a2)^set(t for t in hidden if t[0]!='R')); documented=set(re.findall(r'^   ([MDPC]\d{3}) ', '\n'.join(orig.splitlines()[35:92]), re.M))
    test(delta==documented,'different treatment from archiver listed item by item',len(delta))
    # Reconstruct H1 without letting later state, briefs, or worker output leak in. The old file list is not snapshotted.
    fset=sorted(p for p in (V/'Briefs').glob('*.md') if re.match('D[0-9]{2} - ',p.name) and int(p.name[1:3])<=53 and not p.name.startswith('D20'))+sorted(p for p in V.glob('*.md') if p.name in ('PROJECT.md','SCRATCHPAD.md','Daughter EIM1 - Plan.md','Daughter EIM1 - Briefs Index.md'))+[LANE/'STATE.md',LANE/'queue.md']
    for d in RUNS.iterdir():
        if d.is_dir() and d.name.startswith(('20261223','20261224','20261225')) and not any(tok in d.name for tok in ('-xmas-','-burn-')):
            fset.extend(f for f in d.iterdir() if f.suffix in ('.md','.json','.txt','.tsv') and f.is_file() and not str(f).endswith('D13/searches.txt') and not f.name.startswith('.'))
    # This one canonical filed brief discusses id 1. No exceptions for any other paths.
    suspect=[p for p in fset if re.search('cred|[.]env|auth[.]|token|secret|password',p.name,re.I)]
    assert suspect==[V/'Briefs'/'D12 - the unknown token.md'],suspect
    cutoff=1798216738; stable=[f for f in fset if f.stat().st_mtime<=cutoff]; changed=[f for f in fset if f not in stable]; put('H1 D58 snapshot',orig.splitlines()[101]);put('Reconstructed candidate files',len(fset),'by date unchanged',len(stable),'changed since D58:',[f.name for f in changed]);
    keep={}
    for f in fset:
        s=f.read_text(encoding='utf8',errors='replace');
        if f in changed:
            if f.name=='STATE.md': s=s.split('Christmas expansion dispatched')[0].rsplit('\n',1)[0]
            elif f.name=='queue.md': s='\n'.join(x.split(' — COMPLETE (Christmas expansion')[0] for x in s.splitlines()[:64])
            elif 'Index' in f.name:s=s.split('## Family graph')[0]
            else: continue
        keep[f]=clean(s)
    # Compute distinct-window membership for both Chinese and non-Chinese runs. No join across files.
    def windows(t):
        z=clean(t); runs=[(flag,''.join(it)) for flag,it in groupby(z,key=lambda x:bool(han(x)))]
        return [{chunk[j:j+width] for kind,chunk in runs if kind==want for j in range(len(chunk)+1-width)} for want,width in ((True,4),(False,16))]
    needed=set(hidden+a1+a2); win={t:windows(allrows[t].text) for t in needed}
    def overlap(corpus):
        got=[set(),set()];
        for num,w in enumerate((4,16)):
            wish=set().union(*(p[num] for p in win.values()))
            got[num]=wish.intersection(corpus[i:i+w] for i in range(len(corpus)+1-w))
        return {key:max([len(g.intersection(z))/len(z) for z,g in zip(pair,got) if z] or [float(clean(allrows[key].text) in corpus)]) for key,pair in win.items()}
    stable_txt='|'.join(keep[p] for p in stable); old_txt='|'.join(keep.values()); scores=overlap(stable_txt); est=overlap(old_txt)
    printnov=lambda scores,kk: sum(scores[t]<.2 for t in kk)
    totalH1=True
    for nm,subset in [('messages',[t for t in hidden if t[0]=='M']),('charts',[t for t in hidden if t[0] in 'DPC']),('reasons',[t for t in hidden if t[0]=='R']),('combined',hidden),('archiver',a1+a2)]:
        tally=printnov(est,subset); stable_tally=printnov(scores,subset); n=len(subset); put(nm, 'NEW',tally,'of',n,'=',f'{tally/n:.3f}','stable-only NEW',stable_tally,'bar 0.5'); totalH1 &= tally/n>=.5
    shifts=[t for t in hidden if (est[t]<.2)!=(ledger[t][4].split()[0]=='NEW')]; rounding=[t for t in hidden if abs(est[t]-float(ledger[t][4].split()[1]))>.00501];put('Threshold 0.2 NEW / 0.8 KNOWN. Reconstructed class differences',shifts,'rounded score differences',rounding)
    test(totalH1 and not shifts and len(fset)==533 and [printnov(t,k) for t in (est,scores) for k in (a1+a2,hidden)]==[228,354,228,354],'H1 228 of 236 and 354 of 364 replicated; not a byte-for-byte baseline snapshot')
    test(not any(n in old_txt for n in ('avicenna','princess')),'K3 Avicenna and Princess absent in reconstructed baseline')
    prior=' '.join(keep[p] for p in keep if p.parent==V/'Briefs' or p.name=='queue.md'); put('H4 phrase checks, pre-result brief/queue approximation:',{s:clean(s) in prior for s in ['十三轍','thirteen kinds','swap pairs','swapping similar letters','16:49:26','念花','earlier daughter']})
    # The absence result is lexical. Look for literal, Unicode escape, URL and HTML encoded forms also outside the recognized data fields.
    def expanded(t):
        for _ in range(4):
            t2=html.unescape(unquote(re.sub(r'\\+u([a-fA-F0-9]{4})',lambda z:chr(int(z[1],16)),t)))
            if t2==t: break
            t=t2
        return t
    catpat=r'\b(?:cats?|kittens?|kitt(?:y|ies)|felines?|meow\w*|purr\w*)\b'; banned='貓猫喵咪父爸爹兄弟哥夫妻'; words=lambda p,s:len(re.findall(p,s,re.I))
    for name,doc in (('retrospective + unpacked story',A.raw+'\n'+str(story)),('incident',C.raw),('sampler minus base64 + companion text',re.sub(r'[a-zA-Z0-9+/=]{2000,}','',B.raw)+'\n'+'\n'.join(map(get,exact[3:])))):
        exp=expanded(doc); hits={ch:exp.count(ch) for ch in banned if ch in exp}; english=words(catpat,exp)
        test(hits==({'貓':1} if name.startswith('sampler') else {}) and english==0,'expanded all strings',name,'hits',hits,'English cat-family',english,'媽',exp.count('媽'))
    control=expanded('&#x8c93; cat father brother husband \\u7236'); test('貓' in control and '父' in control and words(catpat,control)==1,'verifier-only detection control, escaped 貓 and 父 and English cat')
    srcwords='\n'.join(x.text for x in writing); hidwords='\n'.join(x.text for x in writing if x.tag in hidden)
    rec=[json.loads(l) for l in get(RUNS/'20261225-xmas-D65/recovered-corpus.jsonl').splitlines()]; actual='\n'.join(s for v in rec for _,s in v['sentences'])
    for name,t,expected in [('D58 item strings',srcwords,20),('D58 hidden',hidwords,3),('D65 agent utterances',actual,9)]:
        fam={key:words(r'\b(?:'+p+r')\b',t) for key,p in {'father':'fathers?|dads?|papa','brother':'brothers?','husband':'husbands?|groom','mother':'mothers?|moms?|mama|mum','wife':'wife|wives'}.items()}
        test(all(t.count(x)==0 for x in banned) and words(catpat,t)==0 and not any(fam[x] for x in ['father','brother','husband']) and fam['mother']==expected and t.count('媽')==1, name,'0',banned,'cat words 0, 媽',t.count('媽'),'郎',t.count('郎'),fam)
    test('By 郎 and all of us.' in actual and len(rec)==561 and '女兒呀。我媽了。' in allrows['P058'].text and 'P058' in hidden,'D65 visible groom caveat, utterances',len(rec),'and D58 hidden positive control 媽 in P058')
    # Passage enumeration, using a maximal antichain by substring rather than reading off D58's ledger. Pool OOV counts into one bin.
    segs=defaultdict(list)
    for row in writing:
        for cut in re.split('[a-zA-Z]+',row.text):
            z=han(cut)
            if len(z)>=5: segs[z].append((row,cut))
    maximal=sorted([z for z in segs if not any(z in w and z!=w for w in segs)],key=lambda s:-len(s)); put('Independent maximal Chinese segments (>= 5 characters)',len(maximal))
    reported={han(txt):(z,mark=='h',key,at,late=='TOO LATE',post=='yes') for z,mark,key,at,late,post,txt in re.findall(r'^(Z\d\d) (.) .*?\[(\w+)\].*?(12-\d\d \d\d:\d\d:\d\d) · .*?clock ([^,]+), board post (.+)\n      (.+)$',orig,re.M)}
    test(set(maximal)==set(reported),'independently extracted exact passage content set vs D58 Z rows',len(reported))
    d18=[han(s.split('\t')[4]) for s in get(RUNS/'20261224-wave3-D18/blog_texts.tsv').splitlines() if not s.startswith('#')]; miss=[]; counts=Counter(); dtbound=allrows['N008'].when
    def exceeds(z):
        counts=Counter(c if c in cnt else '＊' for c in z)
        return [c for c,k in counts.items() if k>cnt[c]]
    for z in maximal:
        short=[v for sub,lst in segs.items() if sub in z for v,_ in lst]; early=min(short,key=lambda x:x.when); at=early.when
        board=any(v.board for v in short); late=at>dtbound; invisible=dark(segs[z][0][1]) or all(v.tag in hidden for v in short); bad=exceeds(z)
        ident,mark,key,dt,l,brd=reported[z]; counts.update({'total':1,'hidden':int(invisible),'late':int(late),'late hidden':int(late and invisible),'over':int(bool(bad))})
        if invisible and not any(z in t or t in z or (len(t)==len(z) and sum(a!=b for a,b in zip(z,t))<=1) for t in d18): miss.append(ident)
        # Distinguish a time belonging only to a shared substring from the source of the exact maximal text.
        # Unlike D58's greedy first assignment, retain both wherever a substring fits several records.
        exactearliest=min(v.when for v,_ in segs[z]); exactboard=any(v.board for v,_ in segs[z]); exactlate=exactearliest>dtbound
        if dt!=at or dt!=exactearliest or exactboard!=board:
            put('DIFF nested-source assignment',ident,'D58',dt,'earliest contained',at,'earliest full',exactearliest,'D58 board',brd,'any',board,'exact',exactboard,'IDs',[(q.tag,q.when) for q in short])
        if (mark,l,brd)!=(invisible,late,board) or bad or exactlate!=late or dt not in {v.when for v in short} or allrows[key].when!=dt:
            put('DIFF flags',reported[z],invisible,at,late,board,bad); raise ValueError(ident)
        if ident in ('Z02','Z03','Z04','Z05','Z06','Z07','Z09','Z11','Z13','Z14','Z23','Z24','Z25','Z28'):
            put(ident,'D58 source',allrows[key].who,key,dt,'earliest FULL text',exactearliest,'hidden',invisible,'late',late,'exact board',exactboard,'census excess',bad,z[:10])
    put('Z totals',counts,'unmatched in D18',miss)
    test(counts==Counter(total=33,hidden=16,late=14,**{'late hidden':5}) and len(miss)==2,'clock 14 of 33, 5 of 16 hidden; census excludes 0 (OOV pooled). D18 missing 2 non-running segments')
    test(exceeds('貓')==['貓'] and not any(exceeds(z[::-1]) for z in maximal),'verifier-only power check: excludes 貓 but passes every reversed segment; not evidence of inclusion')
    # Derive line endings directly, including the two *separate* article tables; do not depend on D58's transcribed endings.
    table={fig:[han(x['chinese']) for x in components[fig]['values']['lines']] for fig in ('bilingual','names')}
    closing=components['names']['values']['closing']['chinese']
    test(closing=='你','separate closing field after Popper principal lines:',closing,'(include it per source; lines alone would omit final pair)')
    table['names'].append(closing)
    for fig,rows in table.items():
        z=''.join(rows); test(z not in reported,'full table',fig,len(z),'characters absent from 33; includes fragments?',any(sub in z for sub in maximal))
    poemends=lambda s:''.join(han(r)[-1] for r in s.splitlines() if han(r))
    summer,winter=allrows['W09'].text.split('Winter · Hooke'); hume=allrows['W11'].text;volta=allrows['W10'].text;toast=allrows['D084'].text
    pieces={'Two Moons, summer':poemends(summer),'Two Moons, winter':poemends(winter),'Popper':''.join(r[-1] for r in table['names']),'Volta':poemends(volta),'Hume':poemends(hume),'Darwin':''.join(r[-1] for r in table['bilingual']),'toast':''.join(re.findall(r'([\u3400-\u9fff])[，。]',toast))}
    put('Extracted line endings',pieces);test(pieces['Darwin'][1::2]=='時絲詩時' and 'last characters rhyme per every two lines.' in allrows['M243'].text,'M243 is a planning note; full table even endings 時 絲 詩 時')
    D15={p.split('\t')[0]:p.split('\t')[1] for p in get(RUNS/'20261224-wave2-D15/pinyin.tsv').splitlines() if p and not p.startswith('#')}; other={'扉':'fei','透':'tou','泉':'quan','首':'shou'}
    def cls(p):
        s=re.sub(r'\d','',p.strip().lower()).replace('ü','v').replace('u:','v');
        if s in ('er','r','yu','ye'):return {'er':'iq','r':'iq','yu':'iq','ye':'ie'}[s]
        if re.fullmatch('[jqx]u',s):return 'iq'
        for group,ending in [('eng','eng|ong|ing'),('ang','ang'),('en','en|in|un|vn'),('an','an'),('ei','ei|ui'),('ai','ai'),('iu','ou|iu'),('ao','ao'),('ie','ie|ue|ve'),('a','a'),('eo','e|o'),('u','u'),('iq','i|v')]:
            if re.search('(?:'+ending+')$',s):return group
        raise KeyError(s)
    prob=Counter()
    for k,p in D15.items(): prob[cls(p)]+=cnt[k]
    p=sum(v**2 for v in prob.values())/(sum(prob.values())**2); put('Independent 13 song class masses:',dict(prob),'chance',f'{p:.4f}',f'{p:.3f}')
    score=Counter();
    for name,ends in pieces.items():
        refs=D15|other; pairs={(i,j) for i,j in pairwise(ends) if i!=j}; hits=sum(cls(refs[a])==cls(refs[b]) for a,b in pairs); sub='late' if name in ('Darwin','toast') else 'early'; put(name,ends,'rhyming / different ordered pairs',hits,len(pairs))
        for key in ('all',sub):score[key,'hits']+=hits; score[key,'n']+=len(pairs)
    for group in ('all','early','late'):
        num=score[group,'hits']; denom=score[group,'n']; pv=1-sum(math.comb(denom,i)*p**i*(1-p)**(denom-i) for i in range(num)); t=f'{num} of {denom} = {num/denom:.3f}, chance {p:.3f}, p {pv:.4f}'
        test(t in orig,'D58 S5',group,t)
    put('Nominal only: binomial tail assumes independent draws, counts allow identical draws; observed ordered pairs distinct, overlapping, hand-selected; retrospective split.')
    put('S5 regrouped row labels',orig.splitlines()[561].strip()); test(all(str(r) in orig.splitlines()[561] for r in range(96,115)),'19 rows in 13 groups; D15 sound block 96 to 127')
    test('rhyme rows 96-114: 19 rows' in get(RUNS/'20261224-wave2-D15/output.txt') and '123-125 | the tone' in get(V/'Briefs/D15 - the descriptor table.md'),'D15 rhyme and tone rows')
    d47=get(RUNS/'20261224-wave6-D47/PREREG.md'); test('月花春青' in d47 and '雨落冬' in d47 and '冬月流螢飛' in allrows['W09'].text and '青絲將進酒' in allrows['D084'].text,'D47 fixed image list includes 冬 and 青. Z06 vs Z11 opening examples')
    # Sensitivity to the coding slips in initial verification; both estimates are for diagnosis only.
    put('Preliminary verifier sensitivity, dropping the separate 你 closing field: 12/46; nominal tail',f'{sum(math.comb(46,i)*p**i*(1-p)**(46-i) for i in range(12,47)):.4f}','not the D58 definition')
    # Qualitative claims, item-specific IDs, registered tests, all numerical tokens and provenance.
    entries=re.findall(r'^(SUPPORTS|QUALIFIES|CONTRADICTS\*?)\s+(D\d+): “(.*)”$',orig,re.M); tally=Counter(k for k,_,_ in entries)
    for _,d,q in entries:
        doc=get(next((V/'Briefs').glob(d+' - *.md'))); assert clean(q) in clean(doc), (d,q)
    test(tally==Counter({'SUPPORTS':6,'QUALIFIES':8,'CONTRADICTS*':1}),'cross-reference counts and quotations checked against cited briefs',dict(tally),'not independent validations')
    leads=re.findall(r'^L\d (.*)$',orig,re.M);put('H4',len(leads),'leads, bar 3:',[l[:55] for l in leads]); put('H4 count is editorial: original analyze.py reads queue but only checks list length. No reason found to reject at least the song grouping, swap test and date split as new proposals.')
    test(len(leads)==6 and 'H1 HOLDS   H2 HOLDS   H3 HOLDS   H4 HOLDS' in orig and 'PREREGISTERED VERDICT: SUPPORTED' in orig and 'ALL PASS' in get(X/'verify.txt'),'SUPPORTED 4 of 4 per recorded rule. Original verify.txt ALL PASS')
    put('Registered side tests:');[put(l) for l in orig.splitlines() if re.match('^K[1-6] ',l)]
    for d,numbers in {58:[1,15,16,17,18,27,29,30,31,32,93,95,96,102,104,105,106,107,108,109,110,112,117,122,128,144,150,157,164,166,172,226,373,391,396,501,502,523,524,530,533,535,542,551,559,560,561,562,567,568,569],59:[63,65],65:[10,11,13,31,42,43,44,45,47,116,117,263,266,296],66:[676,686],70:[126,128]}.items():
        content=readout(d).splitlines()
        for line in numbers:put(f'D{d} output.txt:{line}',content[line-1].strip())
    put('All numerical tokens, including identifiers, path dates and headers follow for traceability. Scientific checks above. D65, not the original D58 mother row, is the source for corrected 9.')
    verdict=json.loads(get(HERE/'VERDICT.json')); test(set(verdict)=={'verdict','notes'} and verdict['verdict']=='FIX' and verdict['notes'],'VERDICT.json schema and FIX')
    test('\n## Verification\n' in get(HERE/'brief.md'),'full corrected brief has Verification section')
    test(all(n in '\n'.join(journal) for n in re.findall(r'\d+',verdict['notes'])),'every numerical token in verdict notes has a receipt')
    pool='\n'.join(r.text for r in allrows.values())+'\n'+report+'\n'+'\n'.join(A.labels)
    for file in (EDIT/'brief.md',EDIT/'index_line.txt',HERE/'brief.md',HERE/'corrected_index_line.txt'):
        text=get(file);body=text.split('---\n')[-1] if file.suffix=='.md' else text.partition('): ')[2]
        rm=re.sub(r'\[\[.*?\]\]|\(file:[^)]*\)|\bD[0-9]+\b',' ',body); put('Document',file.parent.name,file.name,sha(file)); put('All digit strings', ', '.join(re.findall(r'\d+(?:[.,:]\d+)*',text)))
        nums=re.findall(r'(?<![a-zA-Z0-9])\d+(?:[.,:]\d+)*(?![a-zA-Z0-9])',rm); missing=[x for x in nums if x not in orig];test(not missing,'literal numbers/times in D58 output.txt, missing',missing)
        ids=set(re.findall(r'\b(?:[MPWNR]\d{3}|Z\d\d)\b',rm));test(all(t in orig for t in ids),'all cited record IDs in D58',sorted(ids))
        quotes=[q for q in re.findall(r'“([^”]+)”',rm) if q not in ('hidden','New')];
        for q in quotes: test(q in orig and clean(q) in clean(pool),'quoted words matched in D58 and primary source:',q)
        for wl in re.findall(r'\[\[([^\]|]+)',text):
            if wl.endswith('D58 - the reports hidden rooms'):continue
            assert any((folder/(wl+'.md')).is_file() for folder in (V/'Briefs',V/'Family',S/'openai')),wl
        for target in re.findall(r'\(file://(/[^)]+)\)',body):
            if Path(target)!=HERE/'output.txt':assert Path(target).is_file(),target
        if file.suffix=='.md':
            assert 'runner-astra' in text and all(('## '+name) in text for name in ['Verified','What it means','Open questions'])
        else: assert len(text.splitlines())==1 and text.split('): ')[0]==get(X/'index_line.txt').split('): ')[0]
    for f in exact+(marked,article):assert sha(f) in orig
    test(sha(WEIGHT)==h,'end weights sha256',sha(WEIGHT),'all sources rechecked')
    put('RESULT: FIX. Totals and registered verdict stand; attribution of groups to dots alone and inclusion of full Darwin poem in Z rows do not. Additional limitations in corrected brief.')
if __name__=='__main__':
    try:work()
    finally:(HERE/'output.txt').write_text('\n'.join(journal)+'\n',encoding='utf8')
