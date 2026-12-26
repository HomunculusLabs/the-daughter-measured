"""D101-v. Independent free poem audit. Split each stanza at all numeral glyphs."""
import sys
sys.dont_write_bytecode=True
import re,json,gzip
from collections import Counter
from engine import HOME,UP,NUM,DIG,COUNTERS,NOUNS,digest

SOURCES=[('D53','20261225-wave7-D53/poems.jsonl.gz',53_000_001,290_000),('D68 stock','20261225-xmas-D68/stock-poems.jsonl.gz',68_000_001,40_000)]
QUOTES={53065213:'三二一朵花落，歌裡的我',53238378:'~一二三百世，先是誰',53003759:'兩朵花落，我說過的'}
ASC=('一二三','二三四');DESC=('四三二','三二一')
SPLIT=re.compile('(['+NUM+'])')

def legal(s):
    if s.endswith('第'):s=s[:-1]
    s=s.rstrip('，。？！ \n')
    return len(s)<=2 and all('㐀'<=ch<='鿿' and ch not in NUM for ch in s)

def triples(text):
    offset=0
    for section in text.split('~'):
        tok=SPLIT.split(section)
        for i in range(1,len(tok)-4,2):
            x,g,y,h,z=tok[i:i+5]
            w=(x+y+z).replace('兩','二')
            if set(w) not in (set(ASC[0]),set(ASC[1])):
                yield None;continue
            pos=offset+sum(len(k) for k in tok[:i+4])
            yield w,(g==h and legal(g)),x+g+y+h+z,pos
        offset+=len(section)+1

def count(m):
    print('\nA: full corpus, no crossed poem or ~ boundary')
    for s,n in [('一朵花，兩朵花，三朵',1),('一，二三',0),('第一，第二，第三，第四',2),('一二~三',0),('一十，二十，三',0),('一二三四',2),('四三二一',2),('一山中花二山中花三',0),('一一二三',1)]:
        assert sum(1 for t in triples(s) if t and t[1])==n
    print('Gap scanner planted/rejection controls OK')
    inv=m.v
    missing=''.join(c for c in '零一二三四五六七八九十' if c not in inv)
    print('Alphabet ordinary consecutive stretch', ''.join(c for c in '一二三四五六' if c in inv),'missing',missing)
    assert missing=='零五六八九'
    census=(m.w['bias'].exp()*57714/len(inv)).round().long()-1
    assert (census==census[:1]).all()
    print('D17 count sum',int(census[0].sum()),'~',int(census[0,m.id['~']]))
    assert int(census[0].sum())==57330 and int(census[0,m.id['~']])==1689
    seen=set();glyph=Counter();hity=Counter();cls=Counter();keyed=Counter();unit=yn=yy=0
    loose=Counter();tight=Counter();lit=Counter();all3=0;byseed={};nstrict=set();replay={};hits=[]
    elig=set(zip(COUNTERS,NOUNS));vocab=set(inv)-{'＊'}
    for name,path,first,n in SOURCES:
        path=HOME.parent/path
        sig=digest(path);assert sig in (UP/'output.txt').read_text()
        starts=len(seen);steps=0;inpoems=0
        with gzip.open(path,'rt',encoding='utf8') as f:
            for number,line in enumerate(f,first):
                entry=json.loads(line)
                if name=='D53':
                    text=entry
                else:
                    assert number==entry['seed'] and entry['label']=='stock (original weights)'
                    text=entry['text']
                assert len(text)==81 and text.startswith('~') and vocab.issuperset(text) and number not in seen
                seen.add(number); steps+=len(text)-1
                if number-first in [0,n//3,n//2,n-1] or number in QUOTES: replay[number]=text
                if number in QUOTES:assert QUOTES[number] in text
                a=SPLIT.findall(text)
                if not a:continue
                inpoems+=1;glyph.update(a);unit+=any(x in DIG for x in a)
                yy+=text.count('一年')
                for hit in SPLIT.finditer(text):
                    i=hit.start()
                    if i>0 and text[i-1]=='第': hity[text[i]]+=1
                    if i+1<len(text):
                        if text[i+1] in NUM:yn+=1
                        if text[i+1] in COUNTERS:
                            cls[text[i:i+2]]+=1
                            if i+2<len(text) and text[i+2] in NOUNS:keyed[text[i:i+3]]+=1
                if len(a)<3:continue
                for found in triples(text):
                    all3+=1
                    if not found:continue
                    w,s,token,end=found
                    assert text[end-len(token)+1:end+1]==token
                    loose[w]+=1
                    if w in ASC+DESC:byseed.setdefault(('loose',w),number)
                    if s:
                        tight[w]+=1
                        if '兩' not in token:lit[w]+=1
                        if w in ASC+DESC:
                            byseed.setdefault(('strict',w),number)
                            hits.append((number,text,end,token));nstrict.add(number)
                            replay[number]=text
        assert len(seen)-starts==n
        print(name,path.name,sig,'range',first,'..',number,'size',n,'sampled characters',steps,'poems with numeral',inpoems)
        glyph['poems']+=inpoems
    total=len(seen);anynum=glyph.pop('poems');occ=glyph.total()
    print(f'{total} poems at bare ~ + 80 sampled characters, 0.85; {anynum}/{total} ({anynum/total:.3%}); 一={glyph["一"]}/{occ} ({glyph["一"]/occ:.3%}); 一年={yy}; unit poems={unit}')
    print('Counts',dict(glyph),'num-num',yn,'ordinal',hity.total(),'num-measure',cls.total(),'key-noun',keyed.total(),'canonical',sum(k for s,k in keyed.items() if tuple(s[1:]) in elig))
    print('within-stanza adjacent numeral slots (triples)',all3,'first ordered occurrences',byseed)
    for name,c in [('loose',loose),('strict',tight),('strict literal 二',lit)]:
        print(name,'forward='+str(sum(c[j] for j in ASC)),'reverse='+str(sum(c[j] for j in DESC)),'opportunities='+str(c.total()),'any order of 二三四:',sum(v for w,v in c.items() if '四' in w),sorted(c.items()))
    print('Strict hits',len(hits),'in',f'{len(nstrict)}/{total}','hits not contiguous',sum(len(w)!=3 for *_,w in hits))
    assert set(QUOTES)<=replay.keys()
    for seed,text in replay.items():
        assert text==m.generate(seed)
        if seed in QUOTES:print(seed,'exact excerpt',QUOTES[seed])
    print('Stock.generate() passed spread, hit, quote replay',len(replay),'seeds:',sorted(replay))
    lp,_=m.sample([text[:k] for seed,text,k,w in hits])
    for number,text,k,w in hits:
        row=lp[text[:k]];target=row[m.id[text[k]]]
        print(number,w,f'P={target.exp().item():.9f}', 'rank',int((row>target).sum())+1,'top',m.name(row),'context',repr(text[max(0,k-10):k+11]))
    assert m.generate(20261225)==(UP/'poem.txt').read_text()
    print('Ritual stock seed 20261225 reproduced')
