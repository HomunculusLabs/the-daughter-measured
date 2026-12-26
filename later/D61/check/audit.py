"""Independent archive-to-statistics rerun. CPU and read-only; no import of either worker's analysis code."""
import sys
sys.dont_write_bytecode=True
from data61 import *
import math, struct, string
from collections import defaultdict
print('BEGIN independent archive audit, stock sha256',hashf(paths['D']))
D=weights['D']; tab=D['descriptors']
assert V==j(wd.parents[1]/'config.json')['vocab'] and len(V)==384
assert T.equal(D['bias'][0].expand_as(D['bias']),D['bias'])
# Read off counts by setting the least frequent entry to its add-one floor.
y=(D['bias'][0].double()-D['bias'].min().double()).exp()
assert (y-y.round()).abs().max()<0.01
true=dict(zip(V,(y.round().long()-1).tolist()))
ch=[x for x in V if '一'<=x<='鿿']
on=tab[:96]>.3
matches=0
for row in (sources/'descriptor-sheet/sheet.tsv').read_text().splitlines()[1:]:
    a,b,c,*_=row.split('\t'); a={'⏎':'\n','␣':' '}.get(a,a)
    assert [int(x) for x in c.split(',') if x]==on[:,V.index(a)].nonzero().flatten().tolist()
    matches+=int(b)==true[a]+1
print('Sheet matches',matches,'of',len(V),'bias sum',format(sum(true.values()),','),'Han',len(ch),format(sum(true[x] for x in ch),','),'all tag assignments match supplied descriptor rows.')
assert matches==384 and sum(true.values())==57330
print('Gates: archived Hub records, safe tensor shapes and aligned raw bytes')
for m,tag in [('S','sksq96--Daughter-600K'),('P','internalstate--poeti-600k')]:
    f=sources/'huggingface'; record=j(f/(tag+'__api.json'))
    mapping={v['rfilename']:v for v in record['siblings']}
    def check(path,name):
        content=path.read_bytes(); r=mapping[name]
        return len(content)==r['size'] and ((hashf(path)==r['lfs']['sha256']) if 'lfs' in r else hashlib.sha1(f'blob {len(content)}\0'.encode()+content).hexdigest()==r['blobId'])
    files=list(folders[m].iterdir()); ok=sum(check(file,file.name) for file in files)
    print(m,record['id'],'commit',record['sha'], 'files',ok,'of',len(files),'last modified',record['lastModified'],'licence',record['cardData'].get('license','unstated'))
    card=f/(tag+'__README.md'); assert check(card,'README.md') and ok==len(files)==6
    assert ('original agents’ poems or weights' in card.read_text() if m=='S' else 'tribute to the idea' in card.read_text())
assert '600k parameter language model' in inc and 'First posted: Dec 20, 2026' in inc and 'December 23, 2026' in art and 'Try the Daughter poetry sampler' in art
print('Incident Dec 20, 2026 (600k); retrospective December 23, 2026 with sampler; model cards match Hub records.')
# Compare every aligned position that could contain an exact run; use first word as an index, then compare packed bytes.
def patterns(t):return [struct.pack('<%df'%len(v),*v) for v in t.tolist()]
rows,cols=patterns(tab),patterns(tab.T)
for m,p in paths.items():
    contents=p.read_bytes(); data=contents[8+int.from_bytes(contents[:8],'little'):]
    w=weights[m]; assert all(t.dtype==T.float32 and T.isfinite(t).all() for t in w.values())
    assert len(data)==4*sum(t.numel() for t in w.values())
    def scan(pats):
        where=defaultdict(list)
        for k,b in enumerate(pats):where[b[:4]].append((k,b))
        found=set()
        for i in range(0,len(data),4):
            for k,b in where.get(data[i:i+4],()):
                if data.startswith(b,i):found.add(k)
        return len(found)
    nr,nc=scan(rows),scan(cols)
    rep={}
    for k,a in w.items():
        n=T.unique(a.view(T.int32),return_counts=True)[1]
        rep[k]=1-int((n==1).sum())/a.numel()
    size={'S':len(SV),'P':len(PV),'D':len(V)}[m]
    candidates=[k for k,a in w.items() if size in a.shape]
    high=sorted(k for k,v in rep.items() if v>=0.50)
    print(m,'total',format(len(data)//4,','),'rows',nr,'of 128; columns',nc,'of 384; high repeats >=0.50',high,'vocab-side tensors',[(k,list(w[k].shape),f'{rep[k]:.4f}') for k in candidates])
    if m=='D':
        assert nr==128 and high==['bias','descriptors','position.0','position.1','position.2']
        print('Other values',format(sum(t.numel() for k,t in w.items() if k not in high),','),'D15 evidence for trainable count:', '491,520 trainable parameters' in (src.parent/'20261224-wave2-D15/output.txt').read_text())
    else:
        assert nr==nc==0 and not high and max(rep.values())<0.05 and len(candidates)==1 and T.equal(w[candidates[0]],emb[m])
        assert all('bias' not in k and v.numel()!=size and not ({128,384}&set(v.shape)) for k,v in w.items())
        print(m,'no token bias, no aligned shape; NONE')
print('S all ASCII',all(v.isascii() for v in SV),'vocab entries',format(len(SV),','),'missing:',[v for v in ['daughter','wedding','year'] if v not in SV])
assert set(PV[5:261])==set(bytes([b]) for b in range(256)) and not any(max(seq)>127 for seq in PV[261:])
invalid=[b for b in range(256) if b in (192,193) or b>=245]
leads=sorted(set(c.encode()[0] for c in ch)); letters=list(string.ascii_lowercase.encode())
mapb={seq[0]:n for n,seq in enumerate(PV) if len(seq)==1}
E=emb['P'].double()[[mapb[x] for x in range(256)]]
ref=E[invalid].sum(0)
# 1 - cos via squared chord, with leave-one-out normalization.
unit=lambda x:x/x.norm(dim=-1,keepdim=True)
dist=lambda a,b:((unit(a)-unit(b))**2).sum(-1)/2
lim=dist(E[invalid],ref-E[invalid]).max().item()
delta=dist(E,ref)
print('P single bytes',len(mapb),'impossible',len(invalid),'max LOO distance',format(lim,'.10g'),'Han leads',','.join(f'{b:02x}:{delta[b]:.4g}' for b in leads),'letters outside',int((delta[letters]>lim).sum()),'of',len(letters))
assert len(leads)==6 and (delta[leads]<=lim).all() and (delta[letters]>lim).all()
assert len(C)==len(set(labels))==190
for vs in (''.join(row[1] for row in C),' '.join(row[2] for row in C).split()):assert len(vs)==len(set(vs))
print('Concept list unique characters and word forms;',C[labels.index('love')])
# Alternative average rank calculation: compress categories once, then accumulate counts in the bootstrap.
def ranks(v):
    counts=Counter(v); below=0; lookup={}
    for x,n in sorted(counts.items()):
        lookup[x]=below+(n+1)/2; below+=n
    return T.tensor([lookup[x] for x in v],dtype=T.double)
def rho(x,y):
    a=ranks(x); b=ranks(y); return float(unit(a-a.mean()) @ unit(b-b.mean()))
vec={'D':[sum(true[c] for c in han) for _,han,_ in C]}
print('D projected',format(sum(vec['D']),','))
ntok={}
for m in 'SP':
    total=0; n=0; texts=[]
    for row in poems(m):
        ids=row['ids']; t=decode(m,ids); assert row['text']==t
        texts.append(t); n+=1; total+=len(ids)
        assert set(ids).isdisjoint({0,1} if m=='S' else {0,2})
    ntok[m]=total
    body=''.join(texts); shared=set(body)&{c for c in V if true[c]>0}
    han=len(re.findall('[\u3400-\u9fff]',body)); assert han==0 and len(shared)<20
    counts=words('\n'.join(texts)); vec[m]=english(counts)
    print(m,'decoded and checked',f'{n:,} poems, {total:,} tokens, {len(body):,} characters, {sum(counts.values()):,} words, {sum(vec[m]):,} projected; Han',han,'shared',len(shared),sorted(shared),'UNDEFINED')
with gzip.open(src.parent/'20261224-wave3-D19/corpus-T1-star.txt.gz','rt',encoding='utf8') as f:
    sliced=''.join(row.rstrip('\n').removeprefix('~').replace('⏎','\n') for row in f)[:min(ntok.values())]
bag=Counter(sliced); r=rho([true[c] for c in ch],[bag[c] for c in ch]); assert r>.90
print('D19 T1-star, ＊ allowed, prompts removed, sample length',format(len(sliced),','),'Han rank correlation',f'{r:.9f} ({r:.3f})')
# Only the two public English frequency dictionaries, no user data or password lists.
base=Path.home()/'.config/chromium/ZxcvbnData/3'
plain=set().union(*[(base/f'{name}.txt').read_text().splitlines() for name in ('english_wikipedia','us_tv_and_film')])
missing=[label for label,_,f in C if f.split()[0] not in plain]
print('Plain lists: primary forms covered',len(C)-len(missing),'of',len(C),'love and moon missing:',{'love','moon'}<=set(missing))
selected=yardstick(); ag=groupwords(selected); vec['A']=english(ag)
print('D61 English proxy: lines',len(selected),'words',format(sum(ag.values()),','),'on concepts',format(sum(vec['A']),','))
# Hard provenance falsifiers: non-agent sentence(s) explicitly present in selected text, identified by the source archive.
notes=note.splitlines()
for k in [822,826,873,875,1244,1818,2087]:
    s=notes[k-1].lstrip('> ')
    assert s in selected
    print('embedded messages line',k,'included in English proxy: YES; words',sum(groupwords([s]).values()))
assert 'Mother! I give you' in art and 'the model wrote (translated)' in art
assert any(o['voice']=='DAUGHTER' and o['id']=='M169' and 'Mother! I give you' in o['text'] for o in map(json.loads,(src.parent/'20261225-xmas-D65/other-voices.jsonl').read_text().splitlines()))
print('875 is the translated Daughter answer, NOT agents’ own English (retrospective:574; D65 other-voices M169). 822/826 translated, 1244 pseudocode, 1818 editorial caption, 2087 in Translation block.')
record=(src/'concept-counts.tsv').read_text().splitlines()[1:]
for i,row in enumerate(record):
    assert list(map(int,row.split('\t')[2:]))==[vec[m][i] for m in 'DSPA'],(i,row,[vec[m][i] for m in 'DSPA'])
print('Independently recovered all concept-counts.tsv rows from raw data:',len(record))
for m in 'DSPA':
    i=labels.index('love'); print(m,'love count',vec[m][i],'average rank',ranks([-x for x in vec[m]])[i].item())

def boot(keys,seed,idx):
    # Resample paired concepts. Use category-count midpoints and scatter/gather; no searchsorted.
    N=len(idx); gen=T.Generator().manual_seed(seed)
    pick=T.randint(N,(10000,N),generator=gen)
    def norms(key):
        u=T.tensor([vec[key][i] for i in idx]); cat=T.unique(u,return_inverse=True)[1]
        value=cat[pick]
        n=T.zeros_like(value); n.scatter_add_(1,value,T.ones_like(n))
        mids=(2*n.cumsum(1)-n-N).gather(1,value)
        return unit(mids.double())
    z={m:norms(m) for m in set(''.join(keys))}
    bs={k:(z[k[0]]*z[k[1]]).sum(1) for k in keys}
    points={k:rho(*[[vec[m][i] for i in idx] for m in k]) for k in keys}
    for a,b in [('SP','SD'),('SP','PD'),('AS','AD'),('AP','AD')]:
        if a in keys and b in keys:
            bs[a+'-'+b]=bs[a]-bs[b]; points[a+'-'+b]=points[a]-points[b]
    print('Paired bootstrap',len(pick),'seed',seed,'concepts',N,'A = mixed English proxy')
    for key,v in bs.items():
        s=v.sort().values; lo=s[250]; hi=s[-251]; fmt='+.3f' if '-' in key else '.3f'
        print(key,format(points[key],fmt),f'[{lo:{fmt}}, {hi:{fmt}}]')
        if '-' in key:assert lo>0 if key.startswith('SP') else hi<0
    return points
for seed in (611225,20261225):
    pt=boot(('SP','SD','PD','AD','AS','AP'),seed,list(range(len(C))))
    boot(('SP','SD','PD'),seed,sorted(range(len(C)),key=lambda i:-vec['D'][i])[20:])
print('Operational C2 INDEPENDENT for both; English proxy reverses gap but below 0.70 TRANSLATED cutoff.')
print('Candidate numbers reflect datasets; deviations in label and scope require correction.')
print('C3 source composition',Counter(verses().values()),'unique lines',len(verses()))
print('END independent archive audit, stock sha256',hashf(paths['D']))
