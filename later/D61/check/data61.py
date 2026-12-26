"""Read-only inputs. Do not import any of the investigator's scripts."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from collections import Counter
import json, re, gzip, hashlib, warnings
warnings.filterwarnings('ignore',message='Failed to initialize NumPy')
import torch as T
T.set_num_threads(1)
T.set_num_interop_threads(1)
T.set_grad_enabled(False)
from safetensors.torch import load_file
here=Path.cwd()
assert here.name=='20261225-burn-D61-brief-v' and here.resolve()==Path(__file__).resolve().parent
src=here.parent/'20261225-xmas-D61'
cand=here.parent/'20261225-burn-D61-brief'
wd=Path.home()/'Projects/daughter-eim1/weights/daughter-eim1'
sources=Path.home()/'Documents/Main Vault/Sources'
folders={'S':src/'tributes/sksq96','P':src/'tributes/poeti'}
paths={'D':wd/'model.safetensors','S':folders['S']/'model.safetensors','P':folders['P']/'poeti.safetensors'}
def hashf(f):return hashlib.sha256(f.read_bytes()).hexdigest()
SHA='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
assert hashf(paths['D'])==SHA
j=lambda p:json.loads(p.read_text())
V=j(wd/'config.json')['vocab']
SV=j(folders['S']/'vocab.json')
PT=j(folders['P']/'poeti_tokenizer.json')
PV=[bytes(a) for a in PT['id_to_bytes']]
weights={m:load_file(str(p),device='cpu') for m,p in paths.items()}
emb={'S':weights['S']['token.weight'],'P':weights['P']['tok_emb.weight']}
C=[s.split('\t') for s in (src/'concepts.tsv').read_text().splitlines() if s and s[0]!='#']
labels=[row[0] for row in C]
def words(text):
    wds=(x.strip("'").removesuffix("'s") for x in re.split("[^a-z']+",text.lower().replace('’',"'")))
    return Counter(filter(bool,wds))
def poems(m):
    with gzip.open(src/f'poems-{folders[m].name}.jsonl.gz','rt',encoding='utf8') as f:
        for row in f:yield json.loads(row)

def decode(m,ids):
    if m=='P':return b''.join(PV[k] for k in ids).decode('utf-8',errors='replace').strip()
    return re.sub(' *\n *','\n',' '.join(SV[k] for k in ids)).partition('\n\n')[0].strip()

note=(sources/'openai/OpenAI retrospective - messages embedded in the page.md').read_text()
art=(sources/'openai/OpenAI retrospective - a sonnet for another machine.md').read_text()
inc=(sources/'openai/OpenAI incident report - EIM-1 goal drift.md').read_text()
part=note.split('## 1. Session explorer\n')[1].split('## 3. Excerpts behind the charts')[0]
sec1,sec2=part.split('## 2. Works in full\n')
works=[]
for block in sec2.split('\n### ')[1:]:
    title=block.splitlines()[0]
    desc,body=block.split('```text\n',1)
    kind=next(x for x in ('Poem','Music','Play') if x+'. ' in desc)
    works.append((kind,title,body.partition('```')[0].split('\n')))
def yardstick():
    # Reconstruct by individual speaker records, not a global toggle.
    selected=set()
    for message in sec1.split('\n**Dec ')[1:]:
        header,*body=message.split('\n')
        speaker=header.partition(' · ')[2].partition('**')[0]
        if speaker=='User' or 'mployee' in speaker:continue
        code=False
        for s in body:
            if s.startswith('```'):code=not code
            elif (code or s[:1]=='>') and s.lstrip('> ').strip():selected.add(s.lstrip('> '))
    selected.update(s for _,_,body in works for s in body if s.strip())
    return selected

def groupwords(lines):return words('\n'.join(re.sub(r'\[.*?\]',' ',s) for s in lines))
def english(counter):return [sum(counter[w] for w in f.split()) for _,_,f in C]

def verses():
    items={}
    for kind,title,body in works:
        if kind=='Play':continue
        for s in body:
            if usable(s): items[s.strip()]=kind
    for s in art.splitlines():
        if not s.startswith('| '):continue
        cells=[c.strip() for c in s.strip('|').split('|')]
        if len(cells)!=3:continue
        if cells[0].isdecimal() and re.fullmatch('[一-鿿]+',cells[1]): line=cells[2]
        elif re.fullmatch('[一-鿿]+。',cells[0]): line=cells[1]
        else: continue
        if usable(line):items[line]='Translation'
    return items

def usable(s):
    return not re.search('[\\[\\]\\u3000-\\u9fff]',s) and 3<=len(re.findall("[a-zA-Z]+(?:['’][a-zA-Z]+)*",s))<=14
