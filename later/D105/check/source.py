"""D105-v: independent provenance, context and registered selection checks."""
import sys
sys.dont_write_bytecode=True
import json, csv, gzip, re, hashlib, os
from pathlib import Path
from collections import Counter, defaultdict
from contextlib import redirect_stdout
sys.path.insert(0,str(Path('../../tools').resolve()))
from common import load, WDIR, torch
assert Path.cwd() == Path(__file__).resolve().parent
orig=Path('../20261227-burn-D105')
prior=Path('../20261225-burn-D100')
corpus=Path('../20261225-wave7-D53/poems.jsonl.gz')
weight=Path(WDIR)/'model.safetensors'
log=(orig/'output.txt').read_text()
brief=(orig/'brief.md').read_text()
index=(orig/'index_line.txt').read_text()
subjects='我你'; neg='不沒別'; c='也還又只真再'; b='都就很曾總更'
markers=neg+c+b
slots=['']+list(markers)
P='我你妳她他君汝吾'; A='唱聽說寫走去來看見回喚問'; Z='~。\n， ？！'
classes={**dict.fromkeys(P,'P'),**dict.fromkeys(A,'A'),**dict.fromkeys(Z,'Z'),'要':'要','起':'起','':'end'}
frames=['想','想要','想起','要','起']

def sha(f):
    with open(f,'rb') as fd: return hashlib.file_digest(fd,'sha256').hexdigest()

def state():
    sources=[weight,weight.with_name('config.json'),Path(WDIR).parents[1]/'daughter.py',corpus,prior/'corpus.jsonl',prior/'panel.jsonl',Path('PREREG.md')]
    return {str(f):sha(f) for f in sorted([*sources,*orig.iterdir()]) if f.is_file()}

def integrity():
    assert sha(weight)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    assert sha('PREREG.md')=='64e68c6273e46857483c196c62a0aa88c3da566cb8868121bc1e518d40d649b1'
    assert sha(orig/'PREREG.md')=='9852682a32f6e8509096c4dacba63dc4efbe1893e2954ecded522a76f9eb239a'
    assert sha(corpus)=='fba3be7c1d77f2e0d7f32e5ca6f3966054b08d95fbebdb59dddadf861ab5f5cf'
    stamps=state()
    for file,h in stamps.items():
        path=Path(file); name=path.name
        print('snapshot',file,h)
        if path.parent==orig:
            if name in ['output.txt','brief.md','index_line.txt','followups.json','receipts.py']: continue
            if name=='explore.py': assert 'explore.py '+h in log;continue
            if name not in ['PREREG.md','analyze.py']:
                assert 'file '+name+' '+h in log;continue
        if path==Path('PREREG.md'):continue
        for phase in ['START','END']: assert f'{phase} {name} sha256 {h}' in log
    assert (orig/'PREREG.md').stat().st_mtime < (orig/'analyze.py').stat().st_mtime < (orig/'panel.jsonl').stat().st_mtime < (orig/'distances.tsv.gz').stat().st_mtime < (orig/'explore.py').stat().st_mtime < (orig/'output.txt').stat().st_mtime < (orig/'brief.md').stat().st_mtime
    print('mtime order consistent with registration and labeled post hoc addendum; not proof of unseen work')
    Path('snapshot.json').write_text(json.dumps(stamps,indent=2)+'\n')
    old=(prior/'output.txt').read_text()
    for f in ['corpus.jsonl','panel.jsonl']:
        assert sha(prior/f) in old
    for key in ['benchmark 想','benchmark six verbs','poems 8192']:
        print('D100:',next(line for line in old.splitlines() if line.startswith(key)))
    assert json.loads((prior.with_name(prior.name+'-v')/'VERDICT.json').read_text())['verdict']=='PASS'
    print('D53:',next(r for r in (corpus.parent/'output.txt').read_text().splitlines() if 'seeds 530' in r))
    assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D105')
    assert [r for r in brief.splitlines() if r.startswith('## ')]==['## Verified','## What it means','## Open questions']
    assert len(index.splitlines())==1
    leads=json.loads((orig/'followups.json').read_text());assert len(leads)<=2
    for q in leads:
        assert set(q)=={'goal','title'} and all(q.values());print('Follow-up',q)
    for f in ['brief.md','index_line.txt','followups.json']:
        count=0
        for lineno,row in enumerate((orig/f).read_text().splitlines(),1):
            numbers=re.findall(r'D\d+|[+-]?\d+(?:\.\d+)?(?:/\d+)?%?',row)
            if numbers:
                assert all(t in log for t in numbers),(f,lineno,[t for t in numbers if t not in log]);count+=len(numbers)
                print('lexical receipts',f,lineno,*numbers)
        print('literal grep incl IDs',f,'mentions',count,'missing 0')

def panel(texts):
    old=[json.loads(x) for x in (prior/'corpus.jsonl').read_text().splitlines()];assert len(old)==8192
    old_prefix={p[:n] for p in old for n in range(12,61)}
    used=set(); candidates=defaultdict(list)
    for seed,poem in enumerate(texts,53000001):
        match=re.search(r'(?<=[~\n。，])[我你]',poem[11:61]);
        if not match:continue
        x=poem[:11+match.start()]; who=match[0]
        assert 12<=len(x)<=60
        if x in used or x in old_prefix:continue
        used.add(x); candidates[who].append(dict(seed=seed,X=x,realized=who))
    selection=sum((candidates[k][:256] for k in subjects),[])
    assert len({row['seed'] for row in selection})==len({row['X'] for row in selection})==512
    assert not old_prefix.intersection(row['X'] for row in selection)
    assert selection==[json.loads(r) for r in (orig/'panel.jsonl').read_text().splitlines()]
    print('D105 matched selection independently identical:',len(selection),'candidate counts', {k:len(v) for k,v in candidates.items()},'strata',Counter(r['realized'] for r in selection),'old prefixes 0')
    print('length range',min(len(r['X']) for r in selection),max(len(r['X']) for r in selection),'boundary',Counter(r['X'][-1] for r in selection))
    return selection

def support(m,poems):
    print('spontaneous audit',len(poems),'poems, temperature 0.85')
    rows=defaultdict(Counter); extracts=defaultdict(dict)
    signs='~\n。，'
    def tally(name,g,tail):
        u=rows[name,g];u['sites']+=1
        y=classes.get(tail[:1],'else');u[y]+=1
        if y=='P':
            v=tail[1:2];typ=classes.get(v,'else')
            u['P'+('的' if v=='的' else typ if typ in ('Z','A','end') else 'else')]+=1
    n=0; hist=Counter()
    for f in frames[:3]:
        for seed,text in enumerate(poems,53010001):
            for match in re.finditer(f,text):
                left,right=text[:match.start()],text[match.end():]
                mk=left[-1] if left[-1] in markers else None
                stem=left[:-1] if mk else left
                gs=['ALL',mk or 'other']
                if mk:gs.append('N' if mk in neg else 'C' if mk in c else 'B')
                if stem and stem[-1] in subjects:
                    marker=mk or '∅';gs.extend((stem[-1]+marker,'S'+marker))
                    if len(stem)>=2 and stem[-2] in signs: gs.append('boundaryS'+marker)
                for g in gs:tally(f,g,right)
                hist[f,right[:1]]+=1
                if f!='想':continue
                n+=1
                tags=[classes.get(right[:1])]
                if mk in list(neg):tags.append(mk)
                for k in tags:
                    if k in list('PA要起'+neg) and len(extracts[k]) < (6 if k in neg else 12):
                        val=left[-12:]+'【想】'+right[:15]
                        extracts[k].setdefault(seed,(len(left),val.replace(' ','␣').replace('\n','⏎')))
    assert n==sum(t.count('想') for t in poems)
    allgroups=['ALL','other','N','C','B',*markers]+[s+(t or '∅') for s in ('S','我','你','boundaryS') for t in slots]
    keys={(f,k) for f in frames[:3] for k in allgroups}
    with open(orig/'support.tsv') as t:
        reader=csv.DictReader(t,delimiter='\t'); fields=reader.fieldnames[2:]
        assert fields=='sites P A Z 要 起 else end PZ P的 PA Pelse Pend'.split()
        for entry in reader:
            name=entry['frame'],entry['group'];keys.remove(name)
            assert all(rows[name][k]==int(entry[k]) for k in fields),entry
        assert not keys
    print('ALL support.tsv data checked',reader.line_num-1,'rows;',n,'想 sites, including overlaps and censoring')
    for key in [('想','ALL'),('想要','ALL'),('想起','ALL'),*(('想','boundaryS'+k) for k in neg)]:
        print(key,dict(rows[key]))
    ex=[];samp=[]
    for k in 'PA要起'+neg:
        for seed,(site,context) in extracts[k].items():
            ex.append(f'{k} {seed} {site} {context}');samp.append(seed)
    assert ex==[r for r in log.splitlines() if '【想】' in r]
    print('fixed local extracts in source order verified:',len(ex))
    for phrase in ['我想你。','我想你來。','想你的聲音。','我想唱你名字。','我不想叫了。','想起來了。']:
        count=sum(t.count(phrase) for t in poems)
        print('literal',phrase,count); assert 'literal '+phrase+' '+str(count)+'\n' in log and phrase in brief
        assert any(phrase in t.replace('【想】','想') for t in ex)
    v=rows['想','ALL'];den=v['P']-v['Pend']
    print('after 想P uncensored',den,*(f'{k} {v[k]}/{den} {v[k]/den:.2%}' for k in ['P的','PA']))
    for k in ('P的','PA'): assert f'{v[k]/den:.2%}' in brief
    lai=hist['想起','來'];tot=rows['想起','ALL']['A'];print('spontaneous 想起 A starts that are 來', f'{lai}/{tot}')
    assert all(f'{lai}/{tot}' in t for t in [brief,index])
    boundary=[rows['想','boundaryS'+k]['sites'] for k in neg];print('boundary + subject + 不/沒/別 + 想',boundary)
    assert f'{boundary[0]} instances with 不想, {boundary[1]} with 沒想 and {boundary[2]} with 別想' in brief
    return set(samp)

def check():
    integrity();m=load(threads=1)
    assert torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==torch.float64 and os.nice(0)>=15
    assert m.vocab[1]=='＊' and len(m.vocab)==len(set(m.vocab))==384
    assert {x for x in m.vocab if not '\u3400'<=x<='\u9fff'}==set(Z+'＊')
    assert set(subjects+markers+P+A+Z+'想要起的了歌')<=set(m.vocab)-{'＊'}
    with gzip.open(corpus,'rt') as source: poems=list(map(json.loads,source))
    assert len(poems)==290000 and all(len(s)==81 and s[0]=='~' for s in poems) and set(''.join(poems))<=set(m.vocab)-{'＊'}
    selected=panel(poems[:10000]);seeds=support(m,poems[10000:])
    seeds.update([53000001,53000002,53010000,53010001,53010106,53080001,53150001,53220001,53290000])
    seeds.update(x['seed'] for x in selected[::64]);seeds.update(x['seed'] for x in selected[255::256])
    for seed in sorted(seeds):
        assert m.generate('~',80,temperature=.85,seed=seed)==poems[seed-53000001],seed
    assert m.generate('~',80,temperature=.85,seed=20261227)==(orig/'poem.txt').read_text()
    print('Exact stock.generate replays at T=0.85:',len(seeds),'D53 seeds including all excerpt poems, plus separate poem.txt seed 20261227. 0 mismatches.')
    assert state()==json.loads(Path('snapshot.json').read_text());print('source stage PASS; hashes unchanged')
if __name__=='__main__':
    with open('output.txt','w',buffering=1) as f,redirect_stdout(f):check()
