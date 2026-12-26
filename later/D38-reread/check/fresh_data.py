"""D38 reread verifier, fresh evidence pass. Run with dpy from the verifier directory.
No code or data from the earlier verification is used. Join on verbatim text, not a key supplied by the reader.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from collections import Counter,defaultdict
import csv,gzip,json,re,math,hashlib,random
from contextlib import redirect_stdout
import torch
sys.path.insert(0,str(Path.cwd().parents[1]))
from tools.common import load, WDIR
R=Path('../20261225-burn-D38-reread')
O=Path('../20261224-wave4-D38')
D=Path('../20261224-wave3-D24')
W=Path(WDIR)/'model.safetensors'
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
def h(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def stamp(): return {f.name:h(f) for f in R.iterdir() if f.is_file()}
def anchor(t): return re.sub('[~。，？！ ⏎]','',t)[:2]
def lines(path): return path.read_text().splitlines()
def check_seals():
    print('D38-reread-v fresh check 2026-12-25 | own PREREG.md',h(Path('PREREG.md')))
    print('Start stock sha256',h(W)); assert h(W)==expected
    target=(R/'output.txt').read_text(); original=(O/'PREREG.md').read_text()
    for base in R,O:
        log=base/'marks-locked.sha256'; hashes={}
        for l in lines(log):
            sig,fn=l.split('  '); assert fn not in hashes and h(base/fn)==sig
            hashes[fn]=sig
        if base==R:
            assert set(hashes)=={'S.txt','P.txt','PREREG.md','blind.py','lock.py','setup.json'}|{p.name for p in R.glob('*.marks')}
        print('LOCK',base,len(hashes),'files pass',h(log))
    meta=json.loads((R/'setup.json').read_text()); assert meta['weight_start']==expected
    for grp,folder in [('local',R),('source',Path('..'))]:
        for name,digest in meta[grp].items():
            assert h(folder/name)==digest
            if name.startswith(O.name+'/') and 'poems.json.gz' not in name: assert digest in original
    assert meta['key_sha256']==h(R/'key.json')
    for loc in ['PREREG.md','analyze.py','marks-locked.sha256','setup.json','key.json','poem.txt','confidence.json','paired.tsv']:
        assert h(R/loc) in target
        print('Matched output digest',loc,h(R/loc))
    assert h(O/'analyze.py') in original and h(O/'dial.py') in original and h(O/'output.txt') in target
    print('Source pins:',len(meta['source']),'local pins:',len(meta['local']),'D38 PREREG.md sheet/rating/guess pins and final analysis match')
    def when(f): return (R/f).stat().st_mtime_ns
    times=[p.stat().st_mtime_ns for p in R.glob('*.marks')]
    assert when('PREREG.md')<when('blind.py')<when('S.txt')<when('key.json')<=when('setup.json')<min(times)<=max(times)<when('marks-locked.sha256')<when('unblind.py')<when('confidence.json')<when('output.txt')<when('brief.md')
    print('Mtimes compatible with registration > setup > marking > seal > unblind script > analysis. Not proof of access order.')
    print('Stanza files modified after P361:',[f.name for f in sorted(R.glob('S*.marks')) if when(f)>when('P361.marks')]); print('Pre-lock fixes logged S179 S619 S711, not independently diffable.')
    print('Original D38 output.txt',h(O/'output.txt'),'Reread brief.md',h(R/'brief.md'),'Reread output.txt',h(R/'output.txt'))

def plants():
    src=(D/'output.txt').read_text().split('SHEET 1 UNBLINDED',1)[1].split("\nthe brief's example",1)[0].splitlines()
    match=[]; heat=[]; lookup={}
    for j,line in enumerate(src):
        if not line.startswith('#'): continue
        _,kind,_,sd,*_=line.split(); s=int(sd); (match if kind=='matched' else heat).append(s)
        for item in src[j+1:j+3]:
            a,b,t=re.fullmatch(r'  (\w+) +([012])  (.*)',item).groups()
            lookup[s,a]=(int(b),t)
    assert len(heat)==60 and len(match)==120
    match.remove(240001); prng=random.Random(38); prng.shuffle(heat*2); prng.shuffle(match)
    out={}
    for j,s in enumerate(match[:30]):
        a='OFF' if j%2 else 'ON'; b,t=lookup[s,a]; out[s]=(t,[0 if j%2 else 4],b)
    return out

def cache():
    # Infer all D38 (seed,setting) labels from the unshuffled cache, using the second stored generator route as a gate.
    with gzip.open(O/'poems.json.gz','rt') as stream: z=json.load(stream)
    db={}; stock=[*z['stock'],z['stock 3']]; disp={}; plants0=plants()
    for q in [1,2,3]:
        rows=z[f'sheet {q}']; saved=stock[q-1]
        series={390001+j:[x[0] for x in cell] for j,cell in enumerate(zip(*rows))} if q==1 else dict(rows)
        assert list(series.values())==saved and len(series)==[0,80,100,120][q]
        sets={}
        for s,texts in series.items():
            assert len(texts)==(3 if q==3 else 5)
            items=[]
            for a,t in enumerate(texts):
                assert len(t)==81 and t.startswith('~'); db[q,s,a]=t
                if q>1:
                    parts=[x.strip(' \n') for x in t.split('~')[1:-1]]
                    t=[x for x in parts if len(x) in range(10,31)][-1]
                items.append(t.replace('\n','⏎'))
            sets[s]=items
            for text in set(items):
                assert text not in disp
                disp[text]=(q,s,[i for i,v in enumerate(items) if v==text],None)
        ids=list(sets); additions=[]
        if q==1:
            for s,(t,ats,b) in plants0.items():
                assert t not in disp
                disp[t]=(1,s,ats,b); additions.append(t)
        # Rebuild the old Latin-square blocks using their RNG, independently of the new blind permutation.
        gen=random.Random(382023+q); gen.shuffle(ids); gen.shuffle(additions)
        blocks=[]; seen=set(); k=len(saved[0]); number=0
        for block in range(k):
            group=[sets[s][(block+j)%k] for j,s in enumerate(ids)]; group=[x for x in group if x not in seen]; seen.update(group)
            group.extend(additions[block::k]); gen.shuffle(group); blocks.append(f'== block {block+1} ==')
            for t in group:
                number+=1; blocks.append(f'{number}  {t}')
        assert ('\n'.join(blocks)+'\n').encode()==(O/f'sheet{q}.txt').read_bytes()
        print('D38 sheet',q,'original bytes reproduced; displays',number,'D24 controls',len(additions),'main seed range',min(ids),max(ids),'seeds',len(ids),'dial cells',len(ids)*k)
    print('Cached D38 two-route match',len(db),'cells; prompt ~ temperature 0.85 generated length 80; last closed stanza 10–30 chars; unambiguous textual IDs',len(disp))
    return db,disp

def mark_join(disp):
    # Join via unique displayed strings, then check against both the unblinded D38 report and the unopened-until-lock key.
    source={}
    for q in [1,2,3]:
        sheet=[line.split('  ',1) for line in lines(O/f'sheet{q}.txt') if not line.startswith('==')]
        guess=[]
        for line in lines(O/f'guess{q}.txt'):
            if not line: continue
            pos,*chunks=line.split(); assert len(guess)+1==int(pos);guess+=list(map(int,''.join(chunks)))
        assert len(guess)==len(sheet)
        for row in lines(O/f'ratings{q}.txt'):
            if not row:continue
            idx,v,why,ck=row.split(); i=int(idx); i0,t=sheet[i-1]; assert idx==i0 and ck==anchor(t)
            q0,sd,ats,d24=disp[t]; assert q==q0 and t not in source and re.fullmatch('2-|[01][srh]',v+why)
            source[t]=dict(q=q,seed=sd,arms=ats,old=i,opus=int(v),why0=why,guess=guess[i-1],d24=d24)
    assert source.keys()==disp.keys()
    byid={}; positions=defaultdict(list)
    for p in 'SP':
        raw=lines(R/f'{p}.txt'); print('Blind',p,len(raw),'rows')
        for j,row in enumerate(raw,1):
            index,t=row.split(' ',1); assert str(j)==index
            a=source[t]; assert (a['q']==1)==(p=='P'); ident=p+index
            positions[a['seed']].append(j); byid[ident]=dict(a,id=ident,text=t)
    gap=min(y-x-1 for group in positions.values() for x,y in zip(group,group[1:]))
    assert gap>=20 and len(byid)==len(source)==len({a['text'] for a in byid.values()})
    for f in sorted(R.glob('*.marks')):
        for l in lines(f):
            if not l.strip(): continue
            i,*marks=l.split()
            for n,m in enumerate(marks,int(i)):
                ident=f.name[0]+str(n); row=byid[ident]
                v,why,ck=re.fullmatch('([01])([rhs])(..)',m).groups() if m[0]!='2' else ('2','-',m[1:])
                assert ck==anchor(row['text']) and 'astra' not in row
                row.update(astra=int(v),why1=why)
    assert all('astra' in r for r in byid.values()); print('Matched raw marks and text anchors',len(byid),'minimum intervening rows',gap)
    key=json.loads((R/'key.json').read_text()); assert list(byid)==[r['id'] for r in key]
    for r,k in zip(byid.values(),key):
        assert k==dict(id=r['id'],sheet=r['q'],old=r['old'],seed=r['seed'],text=r['text'],at=r['arms'],plant=r['d24'] is not None)
    found=set()
    for line in lines(O/'output.txt'):
        if line.startswith('SHEET ') and ' UNBLINDED' in line:q=int(line.split()[1]);continue
        if not line.startswith('#') or ' at ' not in line:continue
        pre,post=line.split(': ',1); grade,t=post.split('  ',1); j,s,_,*at=pre.split(); v,w,_,g=grade.split(); a=source[t]
        assert t not in found; found.add(t)
        assert (q,int(j[1:]),int(s),int(v),w,float(g)*4)==tuple(a[k] for k in ['q','old','seed','opus','why0','guess'])
        if a['d24'] is None: assert [float(x)*4 for x in at[0].split('+')]==a['arms']
        else: assert at==['plant','ON' if a['arms']==[4] else 'OFF','D24',str(a['d24'])]
    assert found==set(source)
    print('D38 unblinded labels + new key',str(len(found))+'/'+str(len(source)),'match by text, not by assuming row order')
    return byid

@torch.inference_mode()
def model(rows,db):
    m=load(threads=1); assert m.embed.device.type=='cpu' and torch.get_num_threads()==1
    print('Loaded via dpy stock CPU, threads=1; computing scores by equal-length batches')
    doc=json.loads((R/'confidence.json').read_text()); old=doc['scores']; errors=[]
    assert doc['score_py']==h(R/'score.py') and doc['weights_start']==doc['weights_end']==expected and doc['cpu_threads']==1
    assert set(old)=={k for k in rows if k[0]=='S'}
    groups=defaultdict(list)
    for r in rows.values():
        if r['q']!=1: groups[len(r['text'])].append(r)
    for length,batch in groups.items():
        xs=torch.tensor([[m.id[c] for c in ('~'+r['text'].replace('⏎','\n'))] for r in batch]);assert not (xs==1).any()
        logdist=m.forward(xs[:,:-1]); assert (logdist.logsumexp(2).abs()<1e-10).all()
        losses=torch.nn.functional.nll_loss(logdist.transpose(1,2),xs[:,1:],reduction='none')
        for r,cost in zip(batch,losses.tolist()):
            r['prob']=math.exp(-math.fsum(cost)/length); errors.append(abs(r['prob']-old[r['id']]))
    print('Stock confidence checked',len(errors),'max absolute difference',max(errors)); assert max(errors)<1.e-12
    assert m.generate('~',80,.85,20261225)==doc['ritual']==(R/'poem.txt').read_text().removesuffix('\n')
    print('Seed 20261225 ritual exact')
    # Independent replay without a dial monkeypatch or autoregressive cache. At each known prefix, undo part of the copied mass;
    # normalize after temperature and resample via public multinomial. All tokens must match by induction.
    data=list(db.items()); matched=0
    for start in range(0,len(data),16):
        group=data[start:start+16]; inputs=torch.tensor([m.encode(t) for _,t in group]); ctx=inputs[:,:-1]; aux={}
        full=m.forward(ctx,cache=aux).exp(); knock=torch.tensor([1.-a/4 for (_,_,a),_ in group],dtype=full.dtype)
        ptr=aux['copy']*knock[:,None,None]; vocab=full.scatter_add(2,ctx[:,None,:].expand_as(ptr),-ptr)
        assert float(vocab.min())>-1e-13
        vocab[:,:,1]=0; scaled=vocab.clamp(min=0).pow(1/.85)
        for ((q,s,a),t),dist in zip(group,scaled):
            rng=torch.Generator().manual_seed(s)
            got='~'+m.decode([int(torch.multinomial(p,1,generator=rng)) for p in dist]); assert t==got,(q,s,a)
            matched+=1
    print('Independent full-prefix sampler replay',matched,'of',len(db),'D38 cached settings x seeds, no regenerated texts used in judging')
    print('End stock sha256',h(W)); assert h(W)==expected

def confirm_export(rows):
    selected=defaultdict(list)
    for q,n,k in [(2,100,5),(3,120,3)]:
        gaps=[]
        for i in range(k):
            rs=sorted([r for r in rows.values() if r['q']==q and i in r['arms']],key=lambda r:-r['prob']); assert len(rs)==n
            gaps.append(rs[n//3-1]['prob']-rs[n//3]['prob'])
            for r in rs[:n//3]:selected[r['id']].append(i)
        print('Sheet',q,'minimum top-third cutoff gap',min(gaps)); assert min(gaps)>1.e-11
    with (R/'paired.tsv').open(newline='') as f: tab=list(csv.DictReader(f,delimiter='\t'))
    assert len(tab)==len(rows)
    for rec,(idx,r) in zip(tab,rows.items()):
        assert rec['id']==idx and rec['text']==r['text']
        for field in ('seed','opus','astra','old'): assert int(rec[field])==r[field]
        assert rec['sheet']==str(r['q']) and rec['orig_fault']==r['why0'] and rec['fault']==r['why1'] and float(rec['guess'])==r['guess']/4
        assert rec['plant']==str(r['d24'] is not None) and rec['D24']==('' if r['d24'] is None else str(r['d24']))
        settings=lambda p: [float(a)*4 for a in rec[p].split('+') if a]
        assert settings('setting')==r['arms'] and settings('selected')==selected[idx]
        t=r['text']; pairs=Counter(t[i:i+2] for i in range(len(t)-1))
        assert abs(float(rec['cue'])-sum(n-1 for n in pairs.values())/(len(t)-1))<1e-15
        if r['q']==1:assert rec['conf']==''
        else: assert abs(float(rec['conf'])-r['prob'])<1e-12
    print('Export check all fields',len(tab),'rows; model ranks, settings and selected memberships agree')
    for i in ('S646','S21'):
        r=rows[i]; print(i,'Opus',r['opus'],r['why0'],'Astra',r['astra'],r['why1'],r['text'])

def run():
    before=stamp(); check_seals(); db,items=cache(); rows=mark_join(items); model(rows,db); confirm_export(rows)
    assert stamp()==before
    Path('fresh_rows.json').write_text(json.dumps(rows,ensure_ascii=False))
    print('No change in',len(before),'reread source file digests; all checks passed')

if __name__=='__main__':
    with Path('fresh_data.txt').open('w',buffering=1) as f,redirect_stdout(f):run()
    print(Path('fresh_data.txt').read_text())
