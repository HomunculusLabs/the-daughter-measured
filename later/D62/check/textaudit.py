"""Verify the text and denominators from the stored full JSON and archived report.
Run after audit.py. No speech recognition or audio output. The reporter's tables are NOT inputs to the count.
"""
import sys,os,re,hashlib,json,collections,subprocess,html,gzip,itertools
from pathlib import Path
sys.dont_write_bytecode=True
P=Path.cwd(); assert P.name=='20261225-burn-D62-brief-v'
os.environ.update(TMPDIR=str(P),PYTHONDONTWRITEBYTECODE='1',XDG_CACHE_HOME=str(P))
R=Path('../20261225-xmas-D62');V=Path('~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1');S=V/'Sources'
log=Path('text-results.txt').open('w')
def emit(*s):print(*s,flush=True);print(*s,file=log,flush=True)
def check(a,*s):
    emit('PASS' if a else 'MISMATCH',*s)
    if not a:raise ValueError(s)
def sha(b):return hashlib.sha256(b).hexdigest()
def load(p):return json.loads(p.read_bytes())
def han(s):return ''.join(re.findall(r'[\u3400-\u9fff]',s))
def words(s):return re.findall('[a-z]+',s.lower())
def clean(s):return re.sub('[^0-9a-z\u3400-\u9fff]+','',s.lower())
def uconv(rule,s):
    return subprocess.run(['uconv','-x',rule],input=s.encode(),capture_output=True,check=True).stdout.decode()
htmlpage=gzip.decompress((R/'live-page.html.gz').read_bytes()).decode()
visible=html.unescape(re.sub(r'<[^>]*>',' ',re.sub(r'(?s)<(script|style|svg)\b.*?</\1>',' ',htmlpage)))
visible=' '.join(visible.split())
# Recreate the search universe as it was at the run, not a moving target.
historical={}
for root,receipt,part in [(V,'project-notes-before.sha256','Briefs'),(S,'sources-before.sha256','openai')]:
    for rec in (R/receipt).read_text().splitlines():
        sig,fn=rec.split('  ',1);f=root/fn
        if not (fn.startswith('./'+part+'/') and fn.endswith('.md')):continue
        historical[f]=sig
changed=[f.name for f,h in historical.items() if not f.exists() or sha(f.read_bytes())!=h]
emit('Search corpus in run manifests:',len(historical),'markdown notes incl',sum(f.parent.name=='Briefs' for f in historical),'briefs; changed/missing:',changed)
notes='\n'.join(f.read_text() for f in historical if f.exists());report_notes='\n'.join(f.read_text() for f in historical if f.name.startswith('OpenAI retrospective'))
report_norm=clean(re.sub(r'\]\([^)]+\)',']',report_notes))
# Each claim about quotations: all before/after text and explorer content, not just the final summary.
listing=load(R/'listing.json');near=set(); ctx=[]
for entry in listing:
    b=entry['body']
    if b:
        near.update(b['before']+b['after']);ctx.extend([b['player_title'],b.get('asset_title'),b.get('asset_description')])
    for t in entry['timeline']:
        near.update((t['work'],t['item']));near.update(l for l in (t['content'] or '').splitlines() if l.strip());ctx.extend([t.get('picture_alt'),t.get('alt'),t.get('credit')])
miss=[s for s in near if clean(s) not in report_norm]
# Combining adjacent player labels and times may join distinct strings; separate only on boundaries, never split into a bag of words.
remain=[s for s in miss if not all(clean(f) in report_norm for f in re.split(r'\s*[|·]\s*|(?<=ee)(?=Dec)|(?<=[A-Za-z])(?=\d\d:)|(?<=[.!?:”])\s+',s))]
emit('Accompanying strings:',len(near),'whole unmatched after normalization',len(miss),'after boundary checks',len(remain),'unmatched fragments (short IDs only):',[sha(s.encode())[:12] for s in remain])
emit('Extra metadata not verbatim in retrospective notes (labels/descriptions, not necessarily quotations):',sorted({s for s in ctx if s and clean(s) not in report_norm}))
check(not remain,'no additional agent quote in scanned surroundings')
# All raw decodes, normalized to ABSOLUTE times, retaining their complete text internally.
items={};settings=collections.Counter();model_names=set()
for f in sorted((R/'transcripts').glob('*.json')):
    j=load(f);m=j['d62'];ask=m['language_asked'];start=m['start_s'];end=m.get('end_s',float('inf'))
    assert ask==j['params']['language'] and not j['params']['translate']
    model_names.add((Path(j['params']['model']).name,m['version']))
    seg=[(start+x['offsets']['from']/1000,start+x['offsets']['to']/1000,x['text'].strip()) for x in j['transcription']]
    items[f.stem]=(m['file'],ask,start,end,seg);settings[m['file']]+=1
check(len(items)==49 and model_names=={('ggml-large-v3-turbo.bin','whisper.cpp 1.8.7')},'transcript files',len(items),'metadata',sorted(model_names),'per file:',dict(settings))
ids={x['saved_as']:x['n'] for x in load(R/'fetch.json')}
by_work=[{1,7},{2},{3},{4,9},{5,10,12,13},{6,11},{8}]
check(all(group & {ids[k] for k in settings} for group in by_work),'recorded attempts cover',len(by_work),'pieces using the within-work groupings')
# Data-derived positive control: find the exact contiguous printed passage in the rendered page, without hard-coding a target text.
region=visible.split('Lyrics to One or two')[-1].split('Listen to the last 30 seconds of One or two')[0]
assert len(region)<1600,(len(region),visible.count('Lyrics to One or two'))
region_words=words(region.split('…')[-1]); end_titles=[i for i in range(len(region_words)) if region_words[i:i+3]==['one','or','two']]
emit('Printed region word count from ellipsis (incl player labels)',len(region_words),'title positions',end_titles,'trailing elements',region_words[end_titles[-1]+3:][:8] if end_titles else 'none')
assert end_titles
ref=region_words[:end_titles[-1]]
check(len(ref)==29,'printed excerpt contains',len(ref),'words (not the entire song)')
seen=[];other=0
for key,(name,ask,start,end,seg) in items.items():
    got=words(' '.join(t for _,_,t in seg))
    if ids[name]==11:
        check(got==ref,'One or two',ask, len(got),'in order, exact word comparison');seen.append(ask)
    elif got==ref:other+=1
check(sorted(seen)==['auto','en','zh'] and other==0 and ref[1:]+ref[:1]!=ref,'negative controls: other raw decodes matching printed English:',other,'; rotation rejected')
# No candidate words claimed for the other four: inspect the finite set rather than depend on the filter.
nullstrings={t for name,ask,start,end,seg in items.values() if ids[name] in {2,3,7,8} for _,_,t in seg}
emit('Other four: distinct output fragments (stock or non-diagnostic):',sorted(nullstrings))
# Recompute tone-free Mandarin at the character level. Keep raw character labels to tally spellings.
raw='\n'.join(t for _,_,_,_,seg in items.values() for _,_,t in seg)
all_known=htmlpage+'\n'+notes;letters=sorted(set(han(raw+all_known+(R/'trial-decodes.txt').read_text())))
roman=uconv('Han-Latin; Latin-ASCII; Lower','\n'.join(letters)).splitlines()
assert len(roman)==len(letters)
syll=dict(zip(letters,roman));pin=lambda s:tuple(syll[c] for c in han(s))
goal=tuple('yuan wei wo kai'.split());opening=tuple('chun hua lai chun yue'.split())
# Test calls independent of the source program's N-gram engine; check all contiguous sequences of the required length.
def locate(seq,q):
    seq=tuple(seq);n=len(q)
    return [i for i in range(len(seq)-n+1) if seq[i:i+n]==q]
known_syl=' '+' '.join(pin(all_known))+' ';known_simple=uconv('Traditional-Simplified',han(all_known))
known_count=known_syl.count(' '+' '.join(goal)+' ')
check(not known_count and not any(s in known_simple for s in ['愿为我开','园为我开']) and not re.search(r'\byuan\W*wei\W*wo\W*kai\b',all_known,re.I),'tone-free Han search and literal spellings in page + manifest notes/briefs: matches',known_count)
check(bool(locate(pin('園為我開'),goal)) and bool(locate(pin('願為我開'),goal)) and not locate(pin('願我為開'),goal),'both homophones detected, transposed syllables rejected')
# Group Café cuts by distinct inputs used in the report (zh, cuts spanning the entire target). Auto and en do not count.
assert [v[-1] for v in items.values() if v[1]=='auto' and ids[v[0]]==9]==[v[-1] for v in items.values() if v[1]=='zh' and ids[v[0]]==9 and not v[2] and v[3]==float('inf')]
def count_window(a,b,q):
    groups={}; variants=collections.Counter();strict=0;wide=0;hits_raw=0
    for key,(name,ask,start,end,segs) in items.items():
        if ids[name]!=9 or ask!='zh' or start>a or end<b:continue
        joint=tuple(t for s,e,t in segs if s<b and e>a)
        chars=[(c,s+(e-s)*(2*j+1)/(2*len(han(t)))) for s,e,t in segs if len(set(pin(t)))>=3 for j,c in enumerate(han(t))]
        def matches(pad):
            text=''.join(c for c,sec in chars if a-pad<=sec<=b+pad)
            return [text[k:k+len(q)] for k in locate(pin(text),q)]
        hit=matches(3); hits_raw+=bool(hit)
        k=(start,joint)
        if k in groups:
            assert bool(hit)==bool(groups[k]);emit('  collapse duplicate for',a,b,key);continue
        groups[k]=hit;strict+=bool(matches(0));wide+=bool(locate(pin(''.join(joint)),q))
        if hit:variants[hit[0]]+=1
        emit('  window',a,b,'cut',key,'tone-free match',bool(hit),'also at zero padding',bool(matches(0)))
    total=sum(variants.values());emit('Café',a,b,'seconds: hit cuts',total,'of',len(groups),'spellings',dict(variants),'no margin',strict,'segment-overlap only',wide,'hits before grouping',hits_raw)
    return len(groups),variants
n,c=count_window(25,35,goal)
check(n==9 and c=={'願為我開':2,'愿为我开':2,'園為我開':3},'Café duet 0:25 to 0:35:',sum(c.values()),'of',n,'cuts agree on tone-free syllables; not necessarily the same characters')
n,c=count_window(0,14,opening)
check(n==4 and sum(c.values())==2,'opening after grouping same starts and identical overlapping output:',sum(c.values()),'of',n)
# Separate issue: timing of a cut and timing inferred for specific words are not the same.
red=[];matches=[];overlap=[];allred=[]
for key,(name,ask,start,end,segs) in items.items():
    if ids[name]!=13:continue
    allred.extend(t for s,e,t in segs)
    if start>542 or end<554:continue
    red.append(key)
    forms=['我得呼善','我的福山']
    for s,e,t in segs:
        if e>541 and s<557 and any(x in t for x in forms):
            matches.append(next(x for x in forms if x in t));break
    if any(e>542 and s<554 and any(x in t for x in forms) for s,e,t in segs):overlap.append(key)
check(len(red)==5 and sorted(matches)==sorted(['我得呼善','我得呼善','我的福山']) and not any('我的紅傘' in t or '我的红伞' in t for t in allred),'Red Umbrella 9:02 to 9:14:',len(matches),'of',len(red),'with reported forms;',len(overlap),'with unpadded segment overlap; title guess not output')
# Negative diagnostic: test agreement on a known recognizer artifact in the long music track, not a factual assertion of lyrics.
stock=[]
for key in red:
    tt=' '.join(t for s,e,t in items[key][-1] if s<554 and e>542)
    if any(z in tt for z in ['字幕','李宗盛','剧场','电视']):stock.append(key)
emit('Competing stock outputs among Red cuts:',len(stock),'of',len(red))
trial=(R/'trial-decodes.txt').read_text().split('cafe-duet__30CaIl.mp3, auto')[-1].split('cafe-duet__30CaIl.mp3, en')[0]
emit('Uncounted preliminary trial (other resampling, manually logged) exactly contains the syllables:',bool(locate(pin(trial),goal)))
emit('Interpretation: recounted stored decodes, not a new ASR run or listening. English positive, no calibrated Chinese precision or statistical power. Overlap, post-selection of cuts and post-hoc filters preclude treating the ratios as independent votes or a confidence level.')
emit('Text audit complete')
