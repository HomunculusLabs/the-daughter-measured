"""Lightweight data shape check for the archived report, no models loaded."""
import sys
sys.dont_write_bytecode = True
import importlib.util, re, json, collections
from pathlib import Path
from html.parser import HTMLParser
print('has numpy', importlib.util.find_spec('numpy') is not None)
s = Path('Sources')
class HTML(HTMLParser):
    def __init__(self):
        super().__init__(); self.js = []; self.cur = False
    def handle_starttag(self, t, a): self.cur = t=='script'
    def handle_endtag(self, t): self.cur=False
    def handle_data(self, text):
        if self.cur:self.js.append(text)
p=HTML(); p.feed((s/'openai/openai-retrospective.html').read_text())
flight = []
for script in p.js:
    mark='self.__next_f.push('
    if mark not in script: continue
    item,end = json.JSONDecoder().raw_decode(script.split(mark)[-1])
    if item[0]==1:flight.append(item[1])
print('chunks', len(flight))
data=''.join(flight)
print('flight chars',len(data)); print('first',repr(data[:270])); print('end',repr(data[-200:]))
for token in ('"type":"add','"excerpts":','"data":{"figure"','我我我','年華','The star at noon','秉燭人間','34.5 bits','16 candidates','sixteen characters','16 choices','"sessions"','The agents described training progress'):
    index=data.find(token); n=data.count(token); print(token, n, index)
    if index>=0: print(repr(data[max(index-210,0):index+220]))
print('types',collections.Counter(re.findall('"type":"(add[A-Za-z]+)"',data)))
i=data.index('[{"type":"add'); rows, end=json.JSONDecoder().raw_decode(data,i); print('event context',data[i-130:i],data[end:end+120]); print('entries',len(rows),'types',collections.Counter(r['type'] for r in rows))
for j,obj in enumerate(rows):
    rec=json.dumps(obj,ensure_ascii=False,separators=(',',':'))
    if not re.fullmatch(r'\{"type":"add[A-Za-z]+","sourceId":\d+[^{}]*\}',rec):
        print('beyond filter',j,obj['type'],obj.get('sourceId'),obj.keys(), len(obj.get('text') or ''),str(obj.get('text'))[:44],re.findall(r'(?i)\b(?:steps?|checkpoint|training steps?|epochs?|age|ages|training|daughter|loss)\b',rec))
for m in re.finditer(r'"excerpts":',data):
    items,e=json.JSONDecoder().raw_decode(data,m.end()); print('excerpts type count',type(items).__name__,len(items),str(items)[:95]);
print('many matches on age',len(re.findall(r'(?i)\b(?:steps?|checkpoint|training steps?|epochs?|age|ages)\b',data)))
print('last section bytes',data[:80].encode())
print('sampler:')
p=HTML(); page=(s/'sampler/sampler-page.html').read_text(); p.feed(page)
for line in page.splitlines():
    if re.search('(?i)step|train|packed|meta = |parameters|model|1,689|vocab|491|639|638|atob',line): print(line[:210])
print('Hub search:')
mir=Path('../20261225-xmas-D60/mirror')
for f in sorted((mir/'meta').glob('*.json')):
    d=json.loads(f.read_bytes()); print(d['id'],len(d.get('siblings',[])),[(r['rfilename'],r['size']) for r in d.get('siblings',[]) if (1_800_000<=r.get('size',0)<=3_500_000 or re.search('step[ -]?[0-9]',r['rfilename']))][:8])
