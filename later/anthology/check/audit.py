"""Standalone catalogue, source, edition, numeric and control checks. No worker import."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import csv, re, json, hashlib, unicodedata, math, itertools
from collections import Counter,defaultdict
from datetime import datetime
from xml.etree import ElementTree as ET
A=Path('../20261225-burn-anthology')
D=Path('../20261224-wave4-D35')
P=Path.home()/'Projects/daughter-eim1'
W=P/'weights/daughter-eim1'
assert Path.cwd().name==A.name+'-v'
report=Path('audit.txt').open('w',encoding='utf8')
def log(*args):
    print(*args,file=report,flush=True); print(*args,flush=True)
def read(name): return (A/name).read_text(encoding='utf8')
def rows(name): return [json.loads(x) for x in read(name).splitlines()]
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def mtime(f): return (A/f).stat().st_mtime
def clock(t): return datetime.fromtimestamp(t).astimezone().isoformat()
def digits(what): return re.findall(r'[0-9a-f]{64}|\d+(?:\.\d+)?',what)
log('Independent file audit',clock(datetime.now().timestamp()),A.name)
log('Our PREREG.md',sha(Path('PREREG.md')),'audit.py',sha(Path('audit.py')))
assert sha(Path('PREREG.md'))=='de3f91c000edbe9f0ba41788c73f48874c504ed79f6a947340abeeab50782120'
output=read('output.txt');lines=output.splitlines()
assert sha(A/'output.txt')=='75930106f94357b4b4c0bdf232aafae7b40712550bfc7ef337ef5b866a9f3845'
assert sha(A/'brief.md')=='bada321232bdb69a3febecb501e84ffa4a2436384c85d6b47c3d8d5ff46de2c1'
assert output.startswith(read('generation.log')+read('ranking.log')) and lines[-1]=='MECHANICAL CHECKS PASS'
assert sha(A/'PREREG.md')==lines[1].split()[-1]==lines[47].split()[-1]
# Require each digest at its own location, not merely somewhere in the file.
paths={2:A/'PREREG.md',3:W/'model.safetensors',4:W/'config.json',5:P/'daughter.py',6:D/'analyze.py',32:A/'pool.jsonl',36:D/'good-scrolls.txt',43:A/'ranked-S.tsv',44:A/'ranked-L.tsv'}
for nr in (33,35,45,47,127):paths[nr]=W/'model.safetensors'
paths[48]=A/'PREREG.md'
for nr in range(115,127): paths[nr]=A/lines[nr-1].split()[0]
for nr,f in sorted(paths.items()):
    assert lines[nr-1].split()[-1]==sha(f),(nr,f)
    log(f'output line {nr} digest OK',f.name,sha(f))
assert set(re.findall('[a-f0-9]{64}',output))=={sha(f) for f in paths.values()}
for f in sorted(A.iterdir()):
    if f not in paths.values():log('other subject file',f.name,sha(f))
for f in ['PREREG.md','analyze.py','poem.txt','rank.py','pool.jsonl','generation.log','ranking.log','edition.json','selection.jsonl','output.txt','index_line.txt','brief.md','checks.txt']:
    log('timeline',clock(mtime(f)),f)
start=datetime.fromisoformat(lines[0].split()[1]).timestamp(); ranking=datetime.fromisoformat(lines[34].split()[2]).timestamp()
assert mtime('PREREG.md')<mtime('analyze.py')<start<mtime('poem.txt')<mtime('rank.py')<mtime('pool.jsonl')<=mtime('generation.log')<ranking<=mtime('ranking.log')<mtime('edition.json')<mtime('selection.jsonl')<mtime('output.txt')<mtime('brief.md')<mtime('checks.txt')
assert 'time guard:' in read('PREREG.md').lower() and 'time.monotonic()-t0 >= 21*60' in read('analyze.py') and 'Time guard: use completed prefix; no new batches' in output
assert '38400' in read('PREREG.md') and '38400' in lines[7]
assert mtime('pool.jsonl')-start>=21*60
log('time guard permitted, code cutoff seconds',21*60,'last checkpoint',lines[25],'; log start to pool mtime seconds',round(mtime('pool.jsonl')-start,3))
log('PREREG to final checks minutes',round((mtime('checks.txt')-mtime('PREREG.md'))/60,3),'(file times corroborate, no external timestamp authority)')
# Parse coverage and rank eligibility from first principles. Scan Han runs,
# pair neighbors if punctuation is literal; separately split by every ~.
old={s for s in (D/'good-scrolls.txt').read_text().splitlines() if s and not s.startswith('#')}
assert len(old)==273
vocab=json.loads((W/'config.json').read_text())['vocab']; han={c for c in vocab if unicodedata.name(c,'').startswith('CJK UNIFIED IDEOGRAPH-')}
punc=set('，。？！'); ends=punc-{'，'}; separators=punc|set('~\n ')
assert not (set(vocab)-han-separators-{'＊'})
log('vocabulary',len(vocab),'Han',len(han),'non-Han',repr(sorted(set(vocab)-han)))
occ=Counter();excluded=Counter();discard=Counter();oldids=defaultdict(set); origins={'L':{},'S':{}};texts={}
def put(kind,seed,a,b):
    t=texts[seed][a:b]
    if t in old:
        excluded[kind]+=1;oldids[kind].add(t);return
    occ[kind]+=1;origins[kind].setdefault(t,(seed,a,b))
for i,q in enumerate(rows('pool.jsonl')):
    seed=q['seed'];s=q['text']; texts[seed]=s
    assert seed==81500000+i and len(s)==81 and s[0]=='~' and set(s)<=han|separators
    marks=[idx for idx,c in enumerate(s) if c=='~']
    for left,right in itertools.pairwise(marks):
        t=s[left+1:right]
        if t and t[-1] in ends:
            if any(c.isspace() for c in t):discard['whitespace']+=1
            elif len(t)>38: discard['long']+=1
            elif sum(c in han for c in t)<6:discard['few Han']+=1
            else:put('L',seed,left+1,right)
    cur=None;closed=[]
    for j,c in enumerate(s):
        if c in han:
            if cur is None:cur=j
        elif cur is not None:
            closed.append((cur,j,c));cur=None
    for (l,e,pm),(r,f,pf) in itertools.pairwise(closed):
        if pm not in punc or pf not in ends or r!=e+1 or not 4<=e-l==f-r<=7:continue
        if len(set(s[l:e])|set(s[r:f]))==2*(e-l):put('S',seed,l,f+1)
log('pool contiguous',len(texts),'seeds',min(texts),'through',max(texts),'draws each',len(s)-1,'new characters',sum(len(t)-1 for t in texts.values()),'complete batches',len(texts)//128,'planned',38400)
assert len(texts)==19328 and max(texts)==81519327 and len(texts)%128==0
cross=[int(row.split()[-1]) for row in lines if row.startswith('cached vs uncached')]
expect=[]
for base in range(0,len(texts),128):
    if base%9600==0:expect.extend([81500000+base,81500064+base])
    if (base+128)%9600==0:expect.append(81500000+base+127)
assert cross==expect
log('writer checkpoint replay seeds',len(cross),*cross)
log('leaf implementation screens applied sequentially',dict(discard))
lookup={};rankrefs={}
for kind in 'SL':
    by_text=origins[kind]
    log(kind,'old exact hits removed',excluded[kind],'distinct removed',len(oldids[kind]),'retained occurrences',occ[kind],'distinct retained',len(by_text))
    assert (occ[kind],len(by_text))=={'S':(5543,5495),'L':(38902,38660)}[kind]
    assert f'{kind} occurrences after exclusions {occ[kind]} distinct {len(by_text)}' in output
    assert by_text.keys().isdisjoint(old)
    rs=list(csv.DictReader(read('ranked-'+kind+'.tsv').splitlines(),delimiter='\t'))
    assert len(rs)==len(by_text) and {r['text'] for r in rs}==by_text.keys()
    last=None
    for j,r in enumerate(rs,1):
        key=r['id'];p=float(r['confidence']);z=r['text'];order=(-p,z)
        assert key==kind+str(j) and 0<p<1 and (last is None or last<order)
        last=order; lookup[key]=z
        assert tuple(map(int,[r['seed'],r['start'],r['stop']]))==by_text[z]
        rankrefs[key]=(*by_text[z],p,z)
    log(kind,'all first eligible occurrences, coverage and monotone rank IDs OK')
log('shared across streams',len(origins['S'].keys()&origins['L'].keys()),'union',len(set(lookup.values())))
assert len(set(lookup.values()))==43723
lists=defaultdict(list)
for f in sorted(A.glob('read-*.txt')):
    total=0;groups=0;seen=set()
    for para in f.read_text().strip().split('\n\n'):
        groups+=1; tag,*data=para.splitlines(); prev=0
        for line in data:
            for part in line.split('  '):
                k,t=part.split(' ');i=int(k[1:]); assert k[0]==f.name[5] and i>prev and t==lookup[k] and k not in seen
                if 'first' not in f.name:assert not re.search('我也|愛你|你的|名字|我愛|我的|聽見|聽到',t)
                prev=i;total+=1;seen.add(k);lists[k].append(f.stem+'/'+tag)
    log(f.name,'verified ranked motif groups',groups,'entries',total)
# Verify file content, quote order, and no external references without executing any HTML.
ed=json.loads(read('edition.json')); deck=json.loads(read('scrolls.json')); picks=rows('selection.jsonl')
md=read('anthology.md'); html=read('anthology.html'); cards=read('scrolls.html')
book=ET.fromstring(html); sheet=ET.fromstring(cards)
assert read('frontispiece.svg') in html and read('book.css') in html
for doc in (book,sheet):
    ids=[e.get('id') for e in doc.iter() if e.get('id')];assert len(set(ids))==len(ids)
    for node in doc.iter():
        assert node.tag.split('}')[-1] not in ['script','iframe','link','form','object','embed','image','img','video','audio']
        for key,value in node.items():
            assert key not in ('src','srcset','action') and not key.lower().startswith('on')
            if key.endswith('href'):assert value.startswith('#') and value[1:] in ids
    assert not re.search(r'@import|url\s*\(',doc.findtext('head/style'),re.I)
    assert doc.findtext('body/header/h1')==ed['title']==deck['title']
    assert deck['restriction'] in ''.join(doc.itertext()) and deck['credit'] in ''.join(doc.itertext())
    assert [i.findtext('h2') for i in doc.iter('section')]==[s['title'] for s in ed['sections']]
assert all(w in sheet.findtext('head/style') for w in ['writing-mode:vertical-rl','flex-direction:row-reverse'])
assert 'offline' in deck['restriction'] and 'non-commercial' in deck['restriction'] and deck['restriction'] in md
assert deck['recipe']=={'prompt':'~','temperature':.85,'pointer':False,'draws':80}
assert [a.get('id') for a in book.iter('article')]==[e['id'] for e in picks]
scroll=[e for e in picks if e['kind']=='scroll'];leaf=[e for e in picks if e['kind']=='leaf']
assert deck['scrolls']==scroll and [a.get('id') for a in sheet.iter('article')]==[e['id'] for e in scroll]
assert len(picks)==len({e['seed'] for e in picks})==len({e['zh'] for e in picks})==len({e['id'] for e in picks})
assert [s for s in md.splitlines() if s and set(s)<=han|punc]==[e['zh'] for e in picks]
assert [s for s in md.splitlines() if s.startswith(('Scroll · seed','Leaf · seed'))]==[f"{e['kind'].title()} · seed {e['seed']}" for e in picks]
mdblocks=md.strip().split('\n\n'); pos=3
assert mdblocks[:3]==['# '+ed['title'],deck['credit'],ed['intro']]
assert ed['intro'] in html and ed['afterword'] in html and ed['afterword'] in mdblocks
full_check=[]; line_uses=Counter();lens=Counter(); cover=Counter(); leaf_by=Counter();raw_ok=Counter();sheet_ids=[]
def exact(seed,a,b,z):return 0<a<b<=len(texts[seed]) and texts[seed][a:b]==z
for sec,sec_html,sec_cards in zip(ed['sections'],book.iter('section'),sheet.iter('section'),strict=True):
    assert mdblocks[pos]=='## '+sec['title'] and sec_html.get('id')==sec['slug'];pos+=1
    carditer=iter(sec_cards.iter('article'))
    for item,art in zip(sec['items'],sec_html.iter('article'),strict=True):
        e=picks[len(full_check)];k=e['id'];seed=e['seed'];z=e['zh'];a=e['start'];b=e['stop'];g=e['en'];p=e['confidence']
        assert k==item['id']==art.get('id') and (seed,a,b,p,z)==rankrefs[k] and e['kind']=={'L':'leaf','S':'scroll'}[k[0]]
        assert (e['theme'],e['heading'])==(sec['slug'],sec['title'])
        assert item['en']==g==art.findtext('p[@class="en"]') and item['match']==z==art.findtext('p[@class="zh"]')
        assert e['note']==item.get('note','')==(art.findtext('p[@class="note"]') or '')
        assert [s.text for s in art.findall('p[@class="meta"]/span')]==[e['kind'],'seed '+str(seed)]
        expected=[z,g]+(['*'+e['note']+'*'] if e['note'] else [])+[e['kind'].title()+' · seed '+str(seed)]
        assert mdblocks[pos:pos+len(expected)]==expected;pos+=len(expected)
        assert exact(seed,a,b,z) and z not in old
        src=texts[seed]; assert f' source {seed} '+json.dumps(src,ensure_ascii=False) in lines
        assert f'PASS {e["theme"]} {k} seed {seed} span [{a}:{b}] p {p} {z} | {g}' in lines
        raw_ok['punctuation']+=not exact(seed,a,b,z[:-1]+('。' if z[-1]!='。' else '！'))
        raw_ok['offset']+=not exact(seed,a-1,b,z)
        raw_ok['same length shift']+=not exact(seed,a-1,b-1,z)
        raw_ok['wrong seed']+=not exact(seed+1,a,b,z)
        if k[0]=='L':
            assert src[a-1]==src[b]=='~' and '~' not in z and not any(c.isspace() for c in z)
            assert sum(c in han for c in z)>=6 and len(z)<=38 and z[-1] in ends
            leaf_by[e['theme']]+=1
        else:
            card=next(carditer);sheet_ids.append(k)
            assert e['lines']==[n.text for n in card.findall('p[@class="lines"]/span')] and ''.join(e['lines'])==z
            assert item['site']==e['placement']==card.findtext('p[@class="where"]') and g==card.findtext('h3')
            assert card.findtext('p[@class="detail"]')==f'{k} · Seed {seed}'
            x,y=e['lines']; f=x[:-1];h=y[:-1]
            assert 4<=len(f)==len(h)<=7 and len(set(f+h))==len(f+h) and set(f+h)<=han
            assert x[-1] in punc and y[-1] in ends and src[a-1] in separators
            line_uses.update([f,h]);lens[len(f)]+=1;cover[e['theme']]+=1
        full_check.append(k)
        log('match',k,e['theme'],'seed',seed,f'[{a}:{b}]',p,z,'|',g,'| reading aid',','.join(lists.get(k,[])) or '(not found in saved sheets)')
    assert next(carditer,None) is None
assert mdblocks[pos]=='## On the text' and len(picks)==len(full_check)
assert len(picks)==24 and len(scroll)==15 and len(leaf)==9 and len(cover)==5 and set(cover.values())=={3}
assert set(line_uses.values())=={1} and len(line_uses)==30 and len(cover)>=4 and len(scroll)>=12 and len(leaf)>=4
log('picks',len(picks),'distinct seeds / texts / IDs; 9 whole stanzas and 15 scrolls across 5 themes; 3 scrolls per theme')
log('themes',dict(cover),'leaves',dict(leaf_by),'Han per line',dict(lens),'unique lines',len(line_uses),'reused',sum(line_uses.values())-len(line_uses))
log('picks found in saved shortlists',sum(k in lists for k in full_check),'of',len(full_check),'(motif groups locally ordered, not a global cutoff)')
log('all exact sources, gloss and seed order in HTML/MD',f'{len(full_check)}/{len(picks)}','plus deck and type proofs',f'{len(sheet_ids)}/{len(scroll)}','with exact placements, inline-only static checks; no rendering claim')
log('independent corruption check, each of',len(picks),dict(raw_ok),'writer-style punctuation and start-index defects caught',raw_ok['punctuation']+raw_ok['offset'],'of',2*len(picks))
assert raw_ok['punctuation']==raw_ok['offset']==len(picks)
# Check literal numbers AND require line-level matches to their correct sources.
for name in ['brief.md','index_line.txt','anthology.md','anthology.html','scrolls.html']:
    visible=read(name)
    if name.endswith('.html'): visible=' '.join(ET.fromstring(visible).find('body').itertext())
    nums=digits(visible);missing=[n for n in nums if n not in output]
    log(name,'numeric occurrences',len(nums),'distinct',len(set(nums)),'missing',missing,'values',*dict.fromkeys(nums))
    assert not missing
    checkline=next(r for r in read('checks.txt').splitlines() if 'Numeric strings found' in r and name+' PASS ' in r)
    assert set(nums)==set(checkline.split(' PASS ')[1].split())
for e in picks:
    if e['seed'] in [81502171,81507636,81508595]:
        assert all(s in read('brief.md') for s in [str(e['seed']),e['zh'],e['en']])
        if e['seed']==81502171: assert e['zh'] in read('index_line.txt') and e['en'] in read('index_line.txt')
assert '杯裡有你。' in texts[81507636] and '杯裏有我。' in texts[81508595]
# Each numeric occurrence must have a local citation by line, not an arbitrary substring hit elsewhere.
refs={2:[1],4:[1,47],5:[1],15:[61],19:[103,104,105,106,107,108,113],20:[6,8,29,30,53],21:[36,38,39,40],23:[110,111,112,127],29:[95,97]}
for name,cite in [('brief.md',refs),('index_line.txt',{1:[1,8,30,61,103,111]})]:
    count=0
    for nr,txt in enumerate(read(name).splitlines(),1):
        if not digits(txt):continue
        ns=digits(txt); count+=len(ns); citations=cite[nr];evidence='\n'.join(lines[n-1] for n in citations)
        assert all(x in evidence for x in ns),(nr,ns)
        log(name,'line',nr,'all numeric tokens',*ns,'| writer output lines',*citations)
    assert count==len(digits(read(name)))
log('Target 12 scrolls, 4 themes, 4 leaves met as a curated inventory, not a blind quality or recipe test.')
log('STATIC PASS')
