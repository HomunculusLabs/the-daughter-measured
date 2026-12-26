"""Check the actual book and the deck against the pool, not just the recipe's input. Run via dpy after bind.py."""
import sys
sys.dont_write_bytecode=True
from analyze import HERE, OLD, BASE, B, GOAL, RITUAL, load, check_model, replay, sha, gate, torch, Path, json
from collections import Counter, defaultdict
import re, math, csv, xml.etree.ElementTree as ET


def read(p):return Path(p).read_text(encoding='utf8')

def source_ok(src,row):
    a,b,s = row['start'],row['stop'],row['zh']
    if not (0<a<b<=len(src) and src[a:b]==s and src[a-1] in '~。？！ ，\n'):return False
    if row['kind']=='leaf':
        return (src[a-1]==src[b:b+1]=='~' and '~' not in s and s[-1] in '。？！' and len(s)<=38
                and len(re.findall('[\u3400-\u9fff]',s))>=6 and not re.search(r'\s',s))
    if row['kind']!='scroll':return False
    lines = row['lines']
    if len(lines)!=2 or ''.join(lines)!=s or lines[0][-1] not in '。，？！' or lines[1][-1] not in '。？！':return False
    u,v=[l[:-1] for l in lines]
    return (4<=len(u)==len(v)<=7 and len(set(u+v))==len(u+v) and bool(re.fullmatch('[\u3400-\u9fff]+',u+v)))


def run():
    gen,ranking=read('generation.log'),read('ranking.log')
    assert 'GENERATION COMPLETE' in gen and 'RANKING COMPLETE' in ranking
    assert sha('pool.jsonl') in gen
    assert sha(OLD/'good-scrolls.txt') in ranking
    reports=[gen.rstrip(),ranking.rstrip()]
    def say(*xs):
        line=' '.join(str(x) for x in xs);reports.append(line);print(line,flush=True)
    say('CHECK |',HERE.name, '| 2026-12-25 | starting weights sha256', gate())
    prereg=sha('PREREG.md');say('PREREG.md sha256 now',prereg);assert prereg in gen
    m=load(threads=1);check_model(m)
    assert m.generate('~',80,temperature=.85,seed=RITUAL)+'\n'==read('poem.txt')
    say('poem.txt stock ritual replay PASS',RITUAL)
    all_rows=[json.loads(s) for s in read('selection.jsonl').splitlines()]
    N=len(all_rows); assert N>0
    index={e['id']:e for e in all_rows}
    assert len(index)==len({e['seed'] for e in all_rows})==len({e['zh'] for e in all_rows})==N
    spec=json.loads(read('edition.json'));title=spec['title']
    say('BOOK',title)
    parts=spec['sections'];T=len(parts)
    assert [e['id'] for e in all_rows]==[e['id'] for sect in parts for e in sect['items']]
    for part in parts:
        for e in part['items']:
            picked=index[e['id']]
            assert picked['theme']==part['slug'] and picked['heading']==part['title']
            assert e['en']==picked['en'] and e.get('note','')==picked['note']
            if picked['kind']=='scroll':assert e['site']==picked['placement'] and e['site'].strip()
            if 'match' in e:assert e['match']==picked['zh']
    # Require order and rank, not just presence in the lists. All score keys monotone.
    for kind in 'SL':
        p='ranked-'+kind+'.tsv';assert sha(p) in ranking
        last=None;seen=set();used=0
        with open(p,encoding='utf8') as f:
            for i,r in enumerate(csv.DictReader(f,delimiter='\t'),1):
                s=r['text'];c=float(r['confidence']);ident=kind+str(i);k=(-c,s)
                assert 0<c<1 and r['id']==ident and (last is None or last<k) and s not in seen
                seen.add(s);last=k
                if ident in index:
                    e=index[ident];used+=1
                    assert (s,c)==(e['zh'],e['confidence']) and all(int(r[x])==e[x] for x in ['seed','start','stop'])
        assert used==sum(e['id'].startswith(kind) for e in all_rows)
        say('unique ordered ranks PASS',kind,i,'selected',used)
    seeds = {e['seed'] for e in all_rows}; texts={}; D35=set(read(OLD/'good-scrolls.txt').splitlines())
    with open('pool.jsonl',encoding='utf8') as src:
        for n,line in enumerate(src,1):
            row=json.loads(line); t=row['text'];seed=row['seed']
            assert seed==BASE+n-1 and len(t)==81 and t[0]=='~' and set(t)<=m.id.keys() and '＊' not in t
            if seed in seeds:texts[seed]=t
    assert len(texts)==N and n%B==0 and 0<n<=GOAL
    say('pool validated',n,'poems | configured maximum',GOAL,'| range',BASE,BASE+n-1,'| raw text length',len(t),'including initial ~')
    root=ET.fromstring(read('anthology.html'))
    assert root.tag=='html' and root.findtext('body/header/h1')==title
    assert [s.findtext('h2') for s in root.iter('section')]==[p['title'] for p in parts]
    ids=[e.get('id') for e in root.iter() if 'id' in e.attrib]
    assert len(set(ids))==len(ids) and all(a.get('href') in {'#'+x for x in ids} for a in root.iter('a'))
    assert not any(k in el.attrib for el in root.iter() for k in ['src','srcset','action'])
    assert not list(root.iter('script')) and not list(root.iter('link'))
    css=root.findtext('head/style'); assert 'url(' not in css and '@import' not in css and css.count('{')==css.count('}')
    assert root.find('.//{http://www.w3.org/2000/svg}svg') is not None
    md=read('anthology.md').splitlines();arts=list(root.iter('article'))
    assert len(arts)==N and [art.get('id') for art in arts]==[e['id'] for e in all_rows]
    assert [s for s in md if re.fullmatch('[\u3400-\u9fff，。？！]+',s)]==[e['zh'] for e in all_rows]
    assert [s for s in md if re.match('^(Scroll|Leaf) · seed ',s)]==[f"{e['kind'].capitalize()} · seed {e['seed']}" for e in all_rows]
    deck=json.loads(read('scrolls.json'))
    assert deck['recipe']=={'prompt':'~','draws':80,'temperature':0.85,'pointer':False}
    assert deck['scrolls']==[e for e in all_rows if e['kind']=='scroll'] and 'offline' in deck['restriction']
    assert all(e['theme']==p['slug'] for p,section in zip(parts,root.iter('section')) for art in section.iter('article') for e in [index[art.get('id')]])
    say('HTML well-formed; headings, anchors, inline art, offline dependencies, JSON fields, Markdown order PASS')
    s_count=0; lines=set(); lens=Counter();themes=defaultdict(Counter);diff=[];prev=-1
    for art,e in zip(arts,all_rows):
        s,g,seed=e['zh'],e['en'],e['seed'];text=texts[seed];ident=e['id']
        assert e['kind']=={'S':'scroll','L':'leaf'}[ident[0]]
        assert source_ok(text,e) and s not in D35
        assert not source_ok(text,{**e,'zh':s[:-1]+('！' if s[-1]!='！' else '。')})
        assert not source_ok(text,{**e,'start':e['start']-1})
        if e['kind']=='scroll':
            for phrase in e['lines']:
                assert phrase[:-1] not in lines;lines.add(phrase[:-1])
            lens[len(e['lines'][0])-1]+=1;s_count+=1
        themes[e['theme']][e['kind']]+=1
        assert art.findtext("p[@class='zh']")==s and art.findtext("p[@class='en']")==g
        assert (art.findtext("p[@class='note']") or '')==e['note']
        assert [v.text for v in art.findall("p[@class='meta']/span")]==[e['kind'],f'seed {seed}']
        idx=md.index(s);assert idx>prev and md[idx+2]==g;prev=idx
        if e['note']:assert md[idx+4]=='*'+e['note']+'*'
        # Uncached stock forward after ~, one span at a time. Compare with the batched confidence.
        ids=m.encode('~'+s);lp=m.forward(torch.tensor([ids[:-1]]))[0]
        val=math.exp(sum(float(lp[i,c]) for i,c in enumerate(ids[1:]))/len(s))
        diff.append(abs(val-e['confidence']));assert diff[-1]<1e-10
        # Stock Daughter.generate + pointer score mask, independent of D35's cached implementation.
        assert replay(m,seed)==text, (ident,seed)
        say('PASS',e['theme'],ident,'seed',seed,'span',f"[{e['start']}:{e['stop']}]",'p',repr(e['confidence']),s,'|',g)
        say(' source',seed,json.dumps(text,ensure_ascii=False))
    assert len(lines)==s_count*2 and len(themes)==T
    say('selection',N,'pieces |',N-s_count,'whole stanzas |',s_count,'scroll couplets |',T,'themes |',len(seeds),'different seeds')
    for motif,c in themes.items():say(motif,c['leaf'],'leaves',c['scroll'],'scrolls')
    say('scroll lengths in Han per line',dict(sorted(lens.items())))
    say('scroll lines',len(lines),'unique, 0 reused | D35 good-scrolls.txt exact piece matches 0')
    say('full source replay (uncached, pointer off)',f'{N}/{N}','| exact Chinese in both editions',f'{N}/{N}','| scroll export exact',f'{s_count}/{s_count}')
    say('score agreement',f'{N}/{N}','max absolute error',max(diff),'| changed punctuation and shifted offset caught',2*N,'of',2*N)
    Tscroll=sum(c['scroll']>0 for c in themes.values())
    say('editorial prediction: 12 scrolls in at least 4 themes and 4 leaves:', 'MET' if s_count>=12 and Tscroll>=4 and N-s_count>=4 else 'SHORTFALL','| scroll themes',Tscroll)
    say('No automatic test of Chinese sense, English fidelity, or typical quality. One non-blind model editor.')
    for name in ['analyze.py','rank.py','bind.py','verify.py','edition.json','book.css','frontispiece.svg','anthology.md','anthology.html','scrolls.json','selection.jsonl','poem.txt']:
        say(name,'sha256',sha(name))
    say('weights sha256 end',gate());say('MECHANICAL CHECKS PASS')
    Path('output.txt').write_text('\n'.join(reports)+'\n',encoding='utf8')
if __name__=='__main__':run()
