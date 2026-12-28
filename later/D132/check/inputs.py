"""Read-only input and design checks for D132-v. Run using campaign dpy."""
import sys
sys.dont_write_bytecode=True
import re, csv, json, hashlib, gzip, random
from pathlib import Path
HERE=Path.cwd().resolve()
assert HERE.name=='20261227-burn-D132-v'
RUN=HERE.parent/'20261227-burn-D132'
OLD=HERE.parent/'20261225-burn-D84'
FRESH=HERE.parent/'20261225-burn-D47-repl'
sys.path.insert(0,str(HERE.parents[1]))
from tools.common import load, WDIR
import torch as t
t.set_grad_enabled(False)
t.set_default_dtype(t.float64)
PIN='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
WEIGHTS=Path(WDIR)/'model.safetensors'
IMG='月花春青日白風天輕晚夜枝雨落冬梨秋葉水雪光紅流朵吹雲空星霜舟冷山飛寒夏塵依荷桃香淚蝶漢潮樹煙草木橋江滴'
PERSON='我你妳君'
NON='~＊。，？！\n '
SEED=374700001
sizes={'main':1536,'four':512,'naturalT':512,'naturalN':512}
def digest(x):return hashlib.sha256(x.read_bytes() if isinstance(x,Path) else x).hexdigest()
def weightcheck():
    assert digest(WEIGHTS)==PIN
    print('stock SHA256',PIN)
def rng(s):return t.Generator(device='cpu').manual_seed(s)
def gz(path):
    with gzip.open(path,'rt') as f:return [json.loads(x) for x in f]
def txt(s):return (RUN/s).read_text()
def readrows(name):
    with (RUN/(name+'.tsv')).open() as f:return list(csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE))
def sites():
    groups={key:[] for key in sizes}
    for row in readrows('sites'):
        prefix=json.loads(row['prefix_json']); assert len(prefix)==int(row['prefix_length'])
        groups[row['group']].append((int(row['seed']),prefix,json.loads(row['original_next_json'])))
    assert {g:len(a) for g,a in groups.items()}==sizes
    return groups
def provenance():
    out=txt('output.txt'); reg=txt('PREREG.md'); src=txt('analyze.py')
    print('D132-v verifier PREREG.md',digest(HERE/'PREREG.md'))
    for name in sorted(RUN.iterdir()):
        sha=digest(name); print('D132',name.name,sha)
        if name.suffix=='.tsv' or name.name in ['analyze.py','diagnostics.py','PREREG.md']:assert sha in out
    assert 'FAIL' not in out and out.endswith('SUPPLEMENT COMPLETE\n')
    for label,part,targets in [('registration',reg.partition('\n## Dated')[0],[reg]),('pre-outcome',reg.partition('\n2026-12-27 12:17')[0],[out.partition('=== Decision')[0],reg]),('pre-supplement',out.partition('\n=== Exploratory addendum')[0],[out,reg])]:
        v=digest(part.encode());assert all(v in y for y in targets);print('chained digest',label,v)
    source=FRESH/'fresh-on.jsonl.gz'; meta=json.loads((FRESH/'generated.json').read_text())
    assert digest(source)==meta['hashes']['on'] and digest(source) in src and digest(source) in out
    print('D47-repl',meta['lines'][0],digest(source))
    oldsrc=(OLD/'analyze.py').read_text()
    assert IMG in src and IMG in oldsrc and IMG in reg and PERSON in oldsrc and PERSON in reg
    assert json.loads((OLD.with_name(OLD.name+'-v')/'VERDICT.json').read_text())['verdict']=='PASS'
    assert len(txt('index_line.txt').splitlines())==1
    follow=json.loads(txt('followups.json')); assert len(follow)<=2 and all(set(d)=={'title','goal'} and all(d.values()) for d in follow)
    print('schema: one-line index, followup count',len(follow))
    assert txt('brief.md').startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D132')
    assert re.findall('^## (.+)$',txt('brief.md'),re.M)==['Verified','What it means','Open questions']
    for name in ['brief.md','index_line.txt','followups.json']:
        ns=re.findall(r'L\d+[nH]\d+|D\d+|SHA256|[+-]?\d+(?:\.\d+)?(?:e-?\d+)?',txt(name))
        missing=[n for n in ns if n not in out and n!='SHA256'];assert not missing,missing
        print(name,'numeric/id tokens',len(ns),'missing',missing)

def select():
    data=gz(FRESH/'fresh-on.jsonl.gz'); assert len(data)==12000 and all(len(x)==81 and x[0]=='~' and '＊' not in x for x in data)
    prev=set()
    for label in ('primary','natural'):
        lines=(OLD/f'{label}-sites.tsv').read_text().splitlines()[1:]
        prev.update(json.loads(s.split('\t')[3]) for s in lines)
    assert all(s.endswith('。') for s in prev)
    saved=sites();seen=set();claimed=set();rand=random.Random(13201)
    for g,n in sizes.items():
        chosen=[]
        for ix,s in enumerate(data):
            if ix in claimed:continue
            eligible=[]
            for match in re.finditer('。',s):
                j=match.end(); left=s[:j];right=s[j:]
                if not right or j<12 or left in prev or left in seen:continue
                if g.startswith('natural'):
                    if len(right)<5 or right[0]!=('~' if g=='naturalT' else '\n') or right[1] in NON:continue
                    right=right[1:]
                else:
                    if right[0] in NON or not set(left.split('~')[-1]).difference(NON):continue
                    if g=='four' and (len(right)<4 or set(right[:4]).intersection(NON)):continue
                eligible.append((left,right[:4]))
            if eligible:
                prefix,rest=eligible[rand.randrange(len(eligible))]
                chosen.append((SEED+ix,prefix,rest));claimed.add(ix);seen.add(prefix)
                if len(chosen)==n:break
        assert chosen==saved[g],g
        print('site replay',g,len(chosen),'four words',sum(len(s)==4 and set(s).isdisjoint(NON) for _,p,s in chosen),'lengths',min(map(lambda v:len(v[1]),chosen)),max(map(lambda v:len(v[1]),chosen)))
    print('unique seeds',len(claimed),'distinct poems',len({data[i] for i in claimed}),'distinct prefixes',len(seen),'D84 main/natural overlap',len(prev&seen))
    assert len(seen)==len(claimed)==sum(sizes.values()) and len({data[i] for i in claimed})==len(claimed)
    # Stronger than frozen exclusions: separately recover earlier D84 discovery and D47 anchor sites.
    poems=gz(OLD.parent/'20261224-wave6-D47'/'poems-fresh-on.jsonl.gz')
    gen=rng(20261224+50)
    for natural in [False,True]:
        options=[]
        for i,s in enumerate(poems):
            for hit in re.finditer('。~' if natural else '。',s):
                j=hit.end()
                if j<len(s) and s[j] not in NON and (natural or set(s[:j].split('~')[-1])-set(NON)):
                    options.append((i,s[:hit.start()+1]))
        vals=t.rand(len(options),generator=gen).tolist(); singles={}
        for (i,pre),val in zip(options,vals):
            if i not in singles or val<singles[i][0]: singles[i]=(val,pre)
        texts=[v[1] for v in singles.values()]
        assert len(texts)==(8914 if natural else 9592)
        if not natural:print('D84 discovery 512 overlap',len(set(texts[:512])&seen))
        print('D84 D47 anchor',('natural' if natural else 'inside'),len(texts),'overlap',len(set(texts)&seen))
    return data,saved

def run():
    weightcheck();provenance();data,saved=select()
    model=load(threads=1); assert model.embed.dtype==t.float64 and t.get_num_threads()==1 and model.embed.device.type=='cpu'
    print('CPU float64 threads=1',t.__version__)
    desc=model.W['descriptors'];rule=(desc[[*range(32,39),92]]>.3).any(0)
    rule[model.encode('月花雪風雨雲星霜春秋冬山水夜晚梨桃荷蝶')]=True
    assert model.decode(rule.nonzero().flatten().tolist())==IMG
    assert not desc[:,model.encode('~\n。？！')].diff(dim=1).any()
    print('sign cards identical; image',len(IMG),IMG,'person',len(PERSON),PERSON,'word',len(set(model.vocab)-set(NON)))
    assert model.generate(seed=20261227)+'\n'==txt('poem.txt'); print('stock poem seed 20261227 exact')
    for g,rows in saved.items():
        ss=[rows[i][0] for i in (0,len(rows)//2,-1)]
        assert all(model.generate(seed=s)==data[s-SEED] for s in ss)
        print(g,'stock seed replays',ss,'match')
    weightcheck();print('INPUT CHECK COMPLETE')
if __name__=='__main__':run()
