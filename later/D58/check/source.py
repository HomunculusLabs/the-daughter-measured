"""Read the archived sources from this directory. Do not import either worker's code."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import html, re, json, base64, gzip, hashlib, math, struct, os, datetime
from collections import Counter, defaultdict
from html.parser import HTMLParser
from urllib.parse import unquote
HERE=Path.cwd(); assert HERE.name=='20261225-burn-D58-brief-v'
RUNS=HERE.parent; LANE=RUNS.parent
X=RUNS/'20261225-xmas-D58'; EDIT=RUNS/'20261225-burn-D58-brief'
V=Path('~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1'); S=V/'Sources'
W=Path('~/Projects/daughter-eim1/weights/daughter-eim1'); WEIGHT=W/'model.safetensors'
get=lambda p:p.read_text(encoding='utf8')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
readout=lambda d:get(RUNS/f'20261225-xmas-D{d}'/'output.txt')
orig=readout(58)
ret=S/'openai/openai-retrospective.html'; inc=S/'openai/openai-incident-report.html'; sample=S/'sampler/sampler-page.html'
marked=S/'openai/OpenAI retrospective - messages embedded in the page.md'; article=S/'openai/OpenAI retrospective - a sonnet for another machine.md'
class Paper(HTMLParser):
    def __init__(self,p):
        super().__init__(); self.raw=get(p); self.visible=[]; self.labels=[]; self.js=[]; self.count=0; self.skipped={'template','style','noscript','script'}; self.script=False
        self.feed(self.raw); self.close()
    def handle_starttag(self,t,a):
        if t=='script': self.script=True
        if t in self.skipped: self.count+=1
        if 'aria-label' in dict(a): self.labels.append(dict(a)['aria-label'])
    def handle_endtag(self,t):
        if t=='script': self.script=False
        if t in self.skipped: self.count-=1
    def handle_data(self,d):
        if self.count==0: self.visible.append(d)
        if self.script: self.js.append(d)
    def data(self):
        chunks=[]
        for s in self.js:
            if 'self.__next_f.push(' not in s: continue
            v=json.JSONDecoder().raw_decode(s.split('self.__next_f.push(',1)[1])[0]
            if len(v)>1 and type(v[1])==str: chunks.append(v[1])
        return ''.join(chunks)
A=Paper(ret); flight=A.data()
# Directly decode the JSON immediately following each component data key. No flattening of an entire React tree.
def embedded(k):
    for f in re.finditer('"'+k+'":(?=[{\\[])',flight):
        yield json.JSONDecoder().raw_decode(flight,f.end())[0]
components={v.get('figure','timeline' if 'events' in v else 'other'):v for v in embedded('data') if isinstance(v,dict)}
if __name__=='__main__':
    print('structure',len(A.visible),len(A.labels),len(A.js),len(flight))
    print({k:list(v) for k,v in components.items()})
    print('timeline',[(v['type'],list(v)) for v in components['timeline']['events'][:2]])
    print('artifact ref',[(v.get('timestamp'),[i.get('content','')[:12] for i in v.get('items',[])]) for v in components['timeline']['events'] if v['type']=='addArtifact'])
    R=components['reasons']['values']
    print('reason structure', [list(u) for u in (R,R['events'][0],R['rows'][0])]); print('event',R['events'][7]);
    dot={(row['agent'],round(q['minute'],4)) for row in R['rows'] for series in row['times'] for q in series}; ev={(q['agent'],round(q['minute'],4)) for e in R['events'] for q in e['excerpts']};print('distinct dots, unique event keys, event-only keys, merged',len(dot),len(ev),len(ev-dot),len(dot|ev));print('event-only keys',sorted(ev-dot))
    for k in ['drift','encoded','flags']:
        v=components[k]['values'];print('chart',k,list(v),next(iter(v['excerpts'].values()))[0])
    print('label 1',next(x for x in A.labels if 'thirteen kinds' in x))
    print('label 2',next(x for x in A.labels if 'earlier training set' in x))
    print('language',components['language']['values']['panels']['A'][-1]['values'][0]); print('recovered tables',[(i,j[:15]) for i,j in enumerate(A.visible) if '一丈' in j or '來我聽' in j]);
    for k in ('drift','flags','encoded'):
        u=components[k]['values']; print(k, 'starts',str(u['starts'])[:140], 'excerpt keys',list(u['excerpts'])[:7]);print(k,'events',str(u['events'])[:220])
    for k in ('bilingual','names'):
        print(k,str(components[k]['values'])[:2400]); print('copy', str(components[k].get('copy'))[:620])
    print('time labels:', [x[:70] for x in A.labels if 'Agent Beauvoir.' in x][:3]);print('clock samples:',next(x['timestamp'] for x in components['timeline']['events'] if x.get('timestamp')))
    print('mention count in charts',sum(len(e['excerpts']) for e in R['events'])); print('sources of date for labels:',[x for x in A.visible if 'December 18' in x and ('training' in x or 'trained' in x)][:2]); print('training terms:',str(components['training']['values'])[:260]);print('cutoff',datetime.datetime.fromtimestamp(1798216738).isoformat())
    olddirs=[x for x in RUNS.iterdir() if x.is_dir() and x.name.startswith('2026') and '-xmas-' not in x.name and '-burn-' not in x.name];print('old dirs',len(olddirs)); print('others', [x.name for x in RUNS.iterdir() if x.is_dir() and not x.name.startswith('2026')]);
    print('postcutoff files', [str(y.relative_to(RUNS)) for x in olddirs for y in x.iterdir() if y.suffix in ('.md','.txt','.json','.tsv') and y.stat().st_mtime>1798216738]);print('cwd', HERE)
