"""D114-v. Run after replay.py using dpy from this folder.
Separate reconstruction; no worker functions used. Reuse the random streams for a
paired audit, not an independent experiment or a new statistical decision rule.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import csv, hashlib, json, re, math, random, itertools
from collections import defaultdict,Counter
import torch
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
base=Path(__file__).resolve().parent
assert Path.cwd()==base and base.name=='20261227-burn-D114-v'
root=base.with_name('20261227-burn-D114')
weights=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
raw=(root/'output.txt').read_text(); src=raw.splitlines()
ARMS=('stock','off','gate','random'); stock,off,gate,sham=range(4)
B=5000; G=torch.Generator
log=[]
def emit(*a): log.append(' '.join(map(str,a)))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return (root/p).read_text()
def source(s):
    assert s in raw,('missing receipt',s)
def freeze(): return {p.relative_to(root).as_posix():sha(p) for p in root.rglob('*') if p.is_file()}

def locks(tree):
    assert read('PREREG.md').endswith('None at registration.\n')
    assert tree['PREREG.md']=='524ac0235c4aab0ae1ceff6e164f2f5ad42e953555270f057c91929b68af5a09'
    assert tree['deck.sha256']=='6c9c0a1665d2d88ffc19b1735dcdf7e17f8a0a7f0f51f3539f0cf47116427c1e'
    for p in ['PREREG.md','analyze.py','crosscheck.py','poems.jsonl','structural.tsv','readings.tsv','deck.sha256']:
        source(tree[p])
    manifests=['deck.sha256']+[f'sealed{i}.sha256' for i in range(1,9)]
    count=0
    for f in manifests:
        source(tree[f]); rows=read(f).splitlines(); assert len(rows)==(30 if f=='deck.sha256' else 2)
        for r in rows:
            digest,name=r.split('  '); assert tree[name]==digest and (root/name).stat().st_mtime_ns<=(root/f).stat().st_mtime_ns
            count+=1
    checked=re.findall(r'^([0-9a-f]{64}) ([\w.]+)$',read('verify.txt'),re.M)
    assert len(checked)==12 and all(tree[p]==h for h,p in checked)
    assert raw.startswith(read('generation.txt')) and raw.split('\nBLIND DESIGN')[0]==read('mechanics.txt').split('structural.tsv SHA256')[0]
    mtime=lambda p:(root/p).stat().st_mtime_ns
    chain=['PREREG.md','generate.py','poems.jsonl','generation.txt','deck.sha256']
    assert list(map(mtime,chain))==sorted(map(mtime,chain))
    ids=set(); paths=set(); lane=read('reader_lane.sh')
    assert '1 3 5 7' in lane and '2 4 6 8' in lane and '--oneshot --ignore-user-config -t file -m gpt-6.3-astra --provider openai-codex --reasoning high --in "$folder"' in lane
    for j in range(1,9):
        name=f'reader{j}'; paths.add(name)
        assert {p.name for p in (root/name).iterdir()}=={'BRIEF.md','P.txt','S.txt','P.marks','S.marks'}
        assert tree[f'{name}/BRIEF.md']==tree['reader1/BRIEF.md']
        h=read(f'dispatch{j}.log').splitlines(); assert h[0].startswith('Session: ') and 'session_id: '+h[0].split()[1] in h
        ids.add(h[0]);
        for f in 'PS':
            assert mtime('deck.sha256')<mtime(f'{name}/{f}.marks')<=mtime(f'sealed{j}.sha256')<mtime('output.txt')
    assert len(ids)==len(paths)==8
    assert mtime('output.txt')<mtime('brief.md') and mtime('output.txt')<mtime('index_line.txt')
    emit('D114 input hashes, seals and local chronology PASS:',len(manifests),'manifests',count,'entries;',len(checked),'worker verify digests;',len(ids),'distinct session headers, same neutral prompt, no label or key in reader folders. Artifacts cannot prove access history.')
    emit('D114 brief SHA256',tree['brief.md'],'index',tree['index_line.txt'],'output',tree['output.txt'])
    emit('Registered samples and deck sealed before scoring, all grade locks before scored output. Early mechanics transcript agrees. Exploratory appendix not used in decision tests.')

# Characters other than these separators are the words. Read closed lines as
# runs of word characters with a following break (no implicit EOF closure).
seps='~。，？！ \n'
word=rf'[^{re.escape(seps)}]'
line=re.compile(word+r'+(?=['+re.escape(seps)+r'])')

def study(text):
    boundaries=[i for i,v in enumerate(text) if v=='~']; assert boundaries[0]==0
    closed=[]; heads=[]; poem=defaultdict(set); loop=set(); comp=trig=0
    for j,left in enumerate(boundaries):
        end=boundaries[j+1]+1 if j+1<len(boundaries) else len(text)
        item=text[left+1:end]; words=re.search(word,item)
        if not words: continue
        heads.append(words.group())
        if item.endswith('~'): closed.append(item[:-1].strip(' \n'))
        for l,n in Counter(line.findall(item)).items():
            if n>=3: loop.add(l)
            if len(l)>=3: poem[l].add(j)
        # For each bigram, its second start makes all later occurrences of
        # that cue at risk, including overlaps; merge starts by earliest such pair.
        cue={}; pairs=defaultdict(list)
        for found in re.finditer('(?=('+word+word+'))',item): pairs[found[1]].append(found.start())
        for (a,b),starts in pairs.items():
            if len(starts)>1:
                cue[a]=min(cue.get(a,len(item)),starts[1]+1)
                comp+=len(starts)-2
        for c,p in cue.items(): trig+=item[p:-1].count(c)
    good=[v for v in closed if 10<=len(v)<=30]
    ref={l for l,d in poem.items() if len(d)>1}; matches=sum(m==n for m,n in itertools.pairwise(heads))
    fields={'loop':bool(loop),'refrain':bool(ref),'clean':bool(ref) and not loop,'third':comp>0,'completion_n':comp,'trigger_n':trig,'never':len(boundaries)==1,'pairs':max(0,len(heads)-1),'hits':matches,'any_ana':matches>0,'no_closed':not closed,'missing':not good,'eligible_n':len(good)}
    return fields,loop,ref,good

def corpus():
    assert study('~月兒。月兒。月兒')[1]==set() and study('~月兒。月兒。月兒~')[1]=={'月兒'}
    assert study('~月月月月')[0]['completion_n']==1
    assert study('~無言歌，無言歌~無言歌~')[2]=={'無言歌'}
    rows=[json.loads(t) for t in read('poems.jsonl').splitlines()]
    assert len(rows)==3072 and all(r['seed']==114272001+i for i,r in enumerate(rows))
    table=iter(csv.DictReader(read('structural.tsv').splitlines(),delimiter='\t'))
    matrix=[]; views={'P':{},'S':{}}; kinds=[Counter() for _ in ARMS]; diverge=defaultdict(list)
    for i,row in enumerate(rows):
        s=row['seed']; text=row['text']; v=list(map(study,text)); cols=[]
        for a,(details,loops,refs,eligible) in enumerate(v):
            details['looplines_kept']=bool(loops & v[0][1]); details['reflines_kept']=bool(refs & v[0][2])
            details={k:int(x) for k,x in details.items()}; labels=list(details)
            cols.append(list(details.values()))
            assert [details['trigger_n'],details['completion_n']]==[row['stats'][a][j] for j in [0,5]]
            rec={'seed':str(s),'arm':ARMS[a],**{k:str(x) for k,x in details.items()},'looplines':' '.join(sorted(loops)),'reflines':' '.join(sorted(refs))}
            stored=next(table); assert rec==stored,(stored,rec)
            kinds[a].update({'single only':int(bool(loops) and max(map(len,loops))==1),'any longer':int(any(len(w)>1 for w in loops)),'月兒':int('月兒' in loops)})
        matrix.append(cols)
        for a,b in [(0,2),(0,3),(2,3),(0,1)]:
            if text[a]==text[b]: continue
            k=next(j for j,z in enumerate(zip(text[a],text[b])) if z[0]!=z[1]); diverge[a,b].append(k)
            if b!=1:
                hist=text[a][:k].rsplit('~',1)[-1]; assert hist and hist[-1] not in seps
                follows=Counter(y for x,y in itertools.pairwise(hist) if x==hist[-1] and y not in seps)
                assert max(follows.values())>=2
                if (a,b)==(0,2): assert follows[text[a][k]]>=2
        if i<len(rows)//2: form='P'; show=text
        else:
            if any(not z[3] for z in v): continue
            q=random.Random(s+84100279).random(); form='S'; show=[z[3][math.floor(q*len(z[3]))] for z in v]
        views[form][s]=[t.replace('\n','⏎') for t in show]
    assert next(table,None) is None
    emit('structural.tsv all fields PASS',len(rows)*len(ARMS),'records. Independent line/pair parsing, first differences only at permissible triggers, stock-to-gate first change always a blocked stock character.')
    for (a,b),k in diverge.items():
        rec=f'first split {ARMS[a]} {ARMS[b]} {len(k)}/{len(rows)} = {len(k)/len(rows):.5f}, same {len(rows)-len(k)}/{len(rows)}; mean position if split {sum(k)/len(k):.3f}'
        source(rec); emit(rec)
    x=torch.tensor(matrix,dtype=torch.float64); totals=x.sum(0).int()
    for i,arm in enumerate(ARMS):
        d=dict(zip(labels,totals[i].tolist())); m=dict(zip(labels,x[len(rows)//2:,i].sum(0).int().tolist()))
        source(f'arm counts {arm} {d}')
        emit(arm,d,'loop categories',dict(kinds[i]))
        pct=' '.join(f'{100*f:.2f}%' for f in [d['loop']/len(rows),d['refrain']/len(rows),d['hits']/d['pairs'],d['clean']/len(rows),d['third']/len(rows)])
        source(arm+' '+pct); emit(arm,'loop, refrain, opener, clean, third:',pct,'stock refrain kept',f"{d['reflines_kept']}/{totals[0,labels.index('refrain')].item()}")
        rec=f"{arm} no nonempty closed {m['no_closed']}/1536 no eligible {m['missing']}/1536 eligible {1536-m['missing']}/1536 eligible stanzas {m['eligible_n']}"
        source(rec); emit('S',rec)
        for key,value in kinds[i].items():
            source(f"('月兒', {value})" if key=='月兒' else f"{key.replace('single only','single-only')} {value}")
    emit('S joint',f"{len(views['S'])}/1536")
    p=totals[0,0].item()/len(rows); r=totals[2,0].item()/len(rows)
    rel=f'{100*(p-r)/p:.2f}%'; source('Loop relative reduction gate from stock '+rel)
    emit('Loop incidence',f'{totals[0,0]}/{len(rows)} to {totals[2,0]}/{len(rows)} relative drop {rel}')
    emit('Stock refrain proportion SE',f'{x[:,0,1].std().item()/math.sqrt(len(rows)):.6f}')
    return rows,x,labels,views

def deck(views):
    # Independently walk the assignment random stream. The only needed draws
    # are one reset-free shuffle per stratum, two permutations per block, then sheets.
    rand=random.Random(1147814); assigned=defaultdict(list); sizes={}; fgroups={}
    for form,pool in views.items():
        strata=[[],[],[]]
        for seed,(s,o,g,r) in pool.items(): strata[2 if s==g==r else 1 if g==r else 0].append(seed)
        cap=[len(z)//8 for z in strata]; want=[min(c,d) for c,d in zip(cap,(16,8,8))]
        while sum(want)<32:
            j=next(i for i in range(3) if want[i]<cap[i]); want[j]+=1
        counts=list(map(len,strata)); take=[t*8 for t in want]; sizes[form]={'population':counts,'sample':take}; fgroups[form]=strata
        emit(form,'strata N',counts,'selected',take,'total',sum(take),'of',sum(counts),'gate vs stock / random changed',*[f'{sum(w[gate]!=w[c] for w in pool.values())}/{len(pool)}' for c in (stock,sham)])
        for k,z in enumerate(strata):
            rand.shuffle(z)
            for b in range(take[k]//4):
                shift=list(range(4)); aorder=shift[:]; rand.shuffle(shift); rand.shuffle(aorder)
                for n in range(4):
                    s=z[4*b+n]
                    for a in range(4):
                        reader=(aorder.index(a)-shift[n])%4+4*(b%2)
                        assigned[reader,form].append((s,a,k,f'{form}_{k}_{b}'))
    metadata,key=json.loads(read('key.json')); assert metadata==sizes
    recs=iter(key); tsv=iter(csv.DictReader(read('readings.tsv').splitlines(),delimiter='\t'))
    grouped=defaultdict(dict); latin=Counter(); allmarks=0
    for reader in range(8):
        seen=set()
        for f in 'PS':
            z=assigned[reader,f]; rand.shuffle(z)
            pfx=f'reader{reader+1}/{f}'; content=read(pfx+'.txt').splitlines(); rates=read(pfx+'.marks').splitlines()
            assert len(z)==len(content)==len(rates)==128
            for j,((s,a,k,b),txt,mark) in enumerate(zip(z,content,rates),1):
                assert s not in seen; seen.add(s); code=f'{f}{j:03d}'; disp=views[f][s][a]
                assert txt==code+' '+disp
                ident,score=mark.split(); assert ident==code and re.fullmatch('2|[01][rsh]',score)
                rec=dict(reader=reader,id=code,form=f,seed=s,arm=a,stratum=k,team=reader//4,block=b,display=disp)
                assert rec==next(recs)
                report=dict(reader=str(reader+1),id=code,form=f,seed=str(s),arm=ARMS[a],stratum=str(k),block=b,rating=score,display=disp)
                assert report==next(tsv)
                assert a not in grouped[f,b,k,reader//4,s]; grouped[f,b,k,reader//4,s][a]=score
                latin[b,reader,a]+=1; allmarks+=1
    assert next(recs,None) is next(tsv,None) is None
    assert all(v==1 for v in latin.values()) and len(latin)==allmarks==2048
    assert all(len(scores)==4 for scores in grouped.values())
    emit('Reconstructed random choices, Latin blocks, deck, key, sealed response and readings.tsv:',f'{allmarks}/{allmarks}','matches; no seed repeated within reader. Ratings 0–2. Groups 256 per form. Stratum weights fixed at pool frequencies.')
    return grouped,sizes

# Directly average resampled rows rather than applying a bootstrap-count matrix.
# Keep the worker's stream and block order to test every reported interval.
def boot(x,seed):
    g=G().manual_seed(seed); n=len(x); sample=[x.mean(0,keepdim=True)]
    chunk=50 if n>500 else 200
    for _ in range(B//chunk):
        ix=torch.randint(n,(chunk,n),generator=g)
        sample.append(x[ix].mean(1))
    return torch.cat(sample)

def ci(a):
    b=a[1:].sort().values; assert len(b)==B
    def q(p):
        k,m=divmod((len(b)-1)*p,1); k=int(k)
        return (b[k]*(1-m)+b[k+1]*m).item()
    return a[0].item(),q(.025),q(.975)

# Match reported tables by arm label and contrast, including precision claims.
tried=0; max_error=0
def match(line,actual):
    global tried,max_error
    nums=list(map(float,re.findall(r'[-+]?\d+\.\d+',line)))
    assert len(nums)==len(actual),(line,actual)
    err=max(abs(x-y) for x,y in zip(nums,actual)); assert err<=.00000500001,(line,actual,err)
    max_error=max(err,max_error); tried+=len(nums)

def stat(s): return next(row.strip() for row in src if row.strip().startswith(s+' '))

def test_summary(label,a,mde=False):
    match(stat(label+' stock'),sum((list(ci(a[:,i])) for i in range(4)),[]))
    for i,j in [(gate,stock),(gate,sham),(gate,off),(sham,stock),(off,stock),(sham,off)]:
        name=f'{label} {ARMS[i]} - {ARMS[j]}'; x=a[:,i]-a[:,j]; v=list(ci(x))
        if mde: v.append(2.80*x[1:].std().item())
        match(stat(name),v)
        if i==gate and (label in ['mechanical loop','mechanical refrain','mechanical anaphora','fixed','P pooled mark','P pooled r','P pooled good','P pooled broken','P raw mark','P raw r','S pooled mark','S raw mark'] or label.endswith('_loss') and j==0):
            emit(name,f'{v[0]:+.5f} [{v[1]:+.5f}, {v[2]:+.5f}]',(f'80% approximate MDE {v[3]:.5f}' if mde else ''))
        if i==gate and label in ('mechanical loop','mechanical refrain','mechanical anaphora','P pooled r'):
            rec=name+' '+' '.join(f'{u*100:+.3f}' for u in v[:3])+' pp'; source(rec); emit(rec)

def mechanics(rows,x,labels):
    emit('95% intervals, 5000 paired bootstrap draws. Plate order stock, off, gate, random.')
    b=boot(x,11879); m={label:b[:,:,j] for j,label in enumerate(labels)}
    m['anaphora']=m['hits']/m['pairs']
    for name in ['loop','refrain','clean','anaphora','third','never','completion_n','trigger_n','any_ana','pairs']: test_summary('mechanical '+name,m[name])
    for name,d in [('looplines','loop'),('reflines','refrain')]:
        kept=m[name+'_kept']/m[d][:,stock,None]
        match(stat('conditional on stock has '+name),[v for j in range(4) for v in ci(kept[:,j])])
    y=boot(x[1536:],11404)
    for label in ['no_closed','missing']: test_summary('S '+label,y[:,:,labels.index(label)])
    stats=torch.tensor([r['stats'] for r in rows],dtype=torch.float64)
    t=boot(stats[:,0][:,[0,6,11,9,10]],91148)
    test_summary('fixed',t[:,1:]/t[:,:1]); d=boot((stats[:,2,2]-stats[:,3,2])/80,18112)
    match(stat('Deleted mass gate - random'),ci(d))
    def diff(k,j): return ci(m[k][:,gate]-m[k][:,j])
    tests={}
    tests['A']=all(diff('loop',j)[0]<=-margin and diff('loop',j)[2]<0 for j,margin in [(stock,.04),(sham,.01)])
    for test,name,margin in [('B','refrain',.02),('C','anaphora',.01)]:
        tests[test]=diff(name,stock)[1]>-margin and diff(name,off)[1]>0
    emit('A: 4 and 1 pp with negative upper limits; B, C: 2 and 1 pp noninferiority, positive lower limits vs off.',tests)
    return tests

names=['mark','good','broken','r','s','h','r_loss','s_loss','h_loss']
def ratings(mark):
    n=int(mark[0]); f=mark[1:]; d=[int(f==code) for code in 'rsh']
    return [n,int(n==2),int(n==0)]+d+[(2-n)*v for v in d]

def reader(form,groups,sizes,views):
    blocks=defaultdict(dict); same=agree=0; pop=sizes[form]['population']; count=sizes[form]['sample']
    alt=torch.zeros(4,9); alt_raw=torch.zeros_like(alt)
    for (f,block,k,team,s),grades in groups.items():
        if form!=f: continue
        disp=views[f][s]; rawgrade=torch.tensor([ratings(grades[a]) for a in range(4)],dtype=torch.float64)
        # Row-stochastic incidence kernel for indistinguishable copies of the same display.
        q=torch.tensor([[float(t==u) for t in disp] for u in disp]); q/=q.sum(-1,keepdim=True)
        pooled=q@rawgrade
        for i,j in itertools.combinations(range(4),2):
            if disp[i]==disp[j]: same+=1; agree+=grades[i][0]==grades[j][0]
        blocks[k,team,block][s]=torch.stack([pooled,rawgrade])
        w=pop[k]/(sum(pop)*count[k]); alt+=w*pooled; alt_raw+=w*rawgrade
    assert len(blocks)==64 and all(len(d)==4 for d in blocks.values())
    source('exact grade '+f'{agree}/{same}'); emit(form,'duplicate grade agreement (overlapping pairs)',f'{agree}/{same}','blocks',len(blocks))
    total=torch.zeros((B+1,2,4,9))
    for k,team in itertools.product(range(3),range(2)):
        z=[]
        for (strat,squad,block),items in sorted(blocks.items()):
            if (strat,squad)==(k,team): z.append(sum(items.values())/4)
        assert len(z)*8==count[k]
        total+=boot(torch.stack(z),47904+100*ord(form)+10*k+team)*(pop[k]/sum(pop)/2)
    assert (total[0]-torch.stack([alt,alt_raw])).abs().max()<1e-12
    for j,a in enumerate(ARMS):
        t=alt[j]; rec=f'{form} {a} {t[0]:.5f} '+' '.join(f'{v*100:.2f}%' for v in t[1:6])+' '+' '.join(f'{v:.5f}' for v in t[6:])
        source(rec); emit('mean; good broken stuck wording fit; losses r s h:',rec)
    for mode,kind in enumerate(['pooled','raw']):
        for j,tag in enumerate(names if mode==0 else names[:4]): test_summary(f'{form} {kind} {tag}',total[:,mode,:,j],j in (0,3))
    return total[:,0]

def decide(tests,p,s):
    def dif(z,i,j=0): return z[:,gate,i]-z[:,j,i]
    r=ci(dif(p,3)); marks=ci(dif(p,0)); stanza=ci(dif(s,0)); gain=ci(dif(p,0)-dif(s,0))
    tests['D']=r[0]<=-.03 and r[2]<0 and ci(dif(p,3,sham))[2]<0
    tests['E']=marks[0]>=.080 and marks[1]>0 and ci(dif(p,0,sham))[1]>0
    tests['F']=tests['E'] and gain[0]>=.080 and gain[1]>0 and stanza[1]>-.1 and stanza[2]<.1
    match(stat('poem minus stanza effect'),[*gain,(dif(p,0)-dif(s,0))[1:].std().item()*2.8])
    emit('poem minus stanza effect',f'{gain[0]:+.5f} [{gain[1]:+.5f}, {gain[2]:+.5f}]')
    emit('D stock 3 pp rule',r[0]<=-.03 and r[2]<0,'vs random',ci(dif(p,3,sham))[2]<0,'E stock 0.080',marks[0]>=.08,'vs random',ci(dif(p,0,sham))[1]>0,'F separation >=0.080',gain[0]>=.08,'stanza inside ±0.100',stanza[1]>-.1 and stanza[2]<.1)
    verdict='PARTIAL' if 0<sum(tests.values())<6 else 'SUPPORTED' if all(tests.values()) else 'REFUTED'
    v=f'VERDICT {verdict} {sum(tests.values())}/{len(tests)} {tests}'; source(v); emit(v)
    emit('Numerical checks on source estimates, endpoints and MDEs:',tried,'matched within half the printed resolution. Maximum absolute residual',max_error)

# Link every number to a relevant receipt (not an arbitrary occurrence elsewhere).
def tokens():
    assert read('brief.md').startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D114')
    assert re.findall(r'^## .+',read('brief.md'),re.M)==['## Verified','## What it means','## Open questions']
    assert len(read('index_line.txt').splitlines())==1
    follow=json.loads(read('followups.json')); assert len(follow)==1 and set(follow[0])=={'title','goal'}
    assert '月兒' in follow[0]['goal']
    rows={2:[1],4:[1],8:[423],12:[4],16:[433],17:[435],18:[436],19:[434],21:[33,37,437,472,473,475,478,520],23:[123,125,126,129],25:[159,185,440,455,520],29:[442,457],30:[444,459],31:[445,460],32:[443,458],34:[496,497,520],36:[5,212,213,214,215,520],38:[328,420,520,5],40:[4,137,156],44:[138],45:[140],46:[141],47:[139],51:[433,434,435,436],53:[447,448,462],55:[5,198,275,314,520],57:[8,9],61:[433,435]}
    emit('Numeric receipts: original file line -> D114/output.txt lines | literals')
    for path in ['brief.md','index_line.txt','followups.json']:
        n=0
        for i,st in enumerate(read(path).splitlines(),1):
            nums=re.findall(r'[+-]?\d+(?:\.\d+)?(?:/\d+)?(?:e[+-]?\d+)?%?',st)
            if not nums: continue
            targets=rows[i] if path=='brief.md' else ([1,423,433,435,436,442,444,212,213,328] if path=='index_line.txt' else [1,433,435])
            for u in nums:
                source(u); assert any(u in src[j-1] for j in targets),(path,i,u)
            emit(path,i,'->',','.join(map(str,targets)),'|',*nums); n+=len(nums)
        emit(path,'numeric occurrences',f'{n}/{n}','PASS')

if __name__=='__main__':
    replay=Path('replay.txt').read_text(); assert replay.endswith('PASS end model checks\n')
    orig=freeze(); locks(orig)
    rows,x,labels,views=corpus(); groups,sizes=deck(views); tests=mechanics(rows,x,labels)
    p=reader('P',groups,sizes,views); s=reader('S',groups,sizes,views); decide(tests,p,s); tokens()
    assert orig==freeze() and sha(weights)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    emit('Final source bytes unchanged across audit',len(orig),'files. Weights SHA256',sha(weights))
    emit('PASS end audit')
    text=replay+'\n'+'\n'.join(log)+'\n'; Path('output.txt').write_text(text); print(text)
