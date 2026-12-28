"""Run dpy analyze.py AFTER generate.py, deck.py, and the two reader lanes.
No model jobs in this stage. Source deck always reconstructed exactly before decoding grades.
Outputs: output.txt (receipts), readings.tsv (unblinded per-display records), structural.tsv.
No hidden dependency on numpy/scipy. See PREREG.md for the decision rule.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import math,random,json,hashlib,re,itertools,statistics,csv
from collections import defaultdict,Counter
import torch
from deck import sha,build,eligible,shown,SEP,ARMS
ROOT=Path(__file__).resolve().parent
assert Path.cwd()==ROOT
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.set_grad_enabled(False)
WF=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
WANT='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
BOOT=5000
S,O,G,R=range(4)
CONTRASTS=[(G,S),(G,R),(G,O),(R,S),(O,S),(R,O)]

def say(*args):
    print(*args,file=log,flush=True)

def check_digest(file):
    for line in Path(file).read_text().splitlines():
        digest,f=line.split('  '); assert sha(f)==digest, f

def matched(values,seed):
    # Return point estimate followed by BOOT paired, with-replacement bootstrap replicates.
    n=len(values); g=torch.Generator().manual_seed(seed)
    flat=values.reshape(n,-1); rows=[flat.mean(0,keepdim=True)]
    for off in range(0,BOOT,200):
        i=torch.randint(n,(min(200,BOOT-off),n),generator=g)
        w=torch.zeros(i.shape).scatter_add_(1,i,torch.ones(i.shape))
        rows.append((w @ flat)/n)
    return torch.cat(rows,0).reshape(BOOT+1,*values.shape[1:])

def ci(a):
    assert len(a)==BOOT+1 and torch.isfinite(a).all()
    lo,hi=torch.quantile(a[1:],torch.tensor([.025,.975])).tolist()
    return a[0].item(),lo,hi

def render(a,extra=False):
    v,l,h=ci(a)
    out=f'{v:+.5f} [{l:+.5f}, {h:+.5f}]'
    if extra: out+=f' approximate_80pct_MDE={2.80*a[1:].std().item():.5f}'
    return out

def summary(name,z,detail=False):
    say(name, ' | '.join(f'{a} {render(z[:,i])}' for i,a in enumerate(ARMS)))
    for i,j in CONTRASTS:
        say(f'  {name} {ARMS[i]} - {ARMS[j]}',render(z[:,i]-z[:,j],detail))

def parse(text):
    assert text.startswith('~') and '＊' not in text
    # Independent streaming check on all trigger and completion counts. Last symbol
    # observed but not used to predict a new symbol beyond the 80-draw window.
    openers=[]; line=''; by_line=defaultdict(Counter); seen=set(); st=0
    twice=set(); counts=Counter(); prev=''; trigger=actual=closed=0
    for pos,ch in enumerate(text):
        if pos and prev in twice: trigger+=1
        if ch in SEP:
            if line: by_line[line][st]+=1
            line=''; prev=''
            if ch=='~':
                if st in seen: closed+=1
                st+=1; twice.clear(); counts.clear()
            continue
        if st not in seen: openers.append(ch); seen.add(st)
        if prev:
            key=prev+ch; counts[key]+=1
            if counts[key]==2: twice.add(prev)
            if counts[key]>=3: actual+=1
        prev=ch; line+=ch
    loops={s for s,d in by_line.items() if max(d.values())>=3}
    refs={s for s,d in by_line.items() if len(s)>=3 and len(d)>=2}
    hits=sum(x==y for x,y in zip(openers,openers[1:]))
    return dict(loop=int(bool(loops)),refrain=int(bool(refs)),clean=int(bool(refs and not loops)),
        third=int(actual>0),completion_n=actual,trigger_n=trigger,never=int('~' not in text[1:]),
        pairs=max(0,len(openers)-1),hits=hits,any_ana=int(bool(hits)),no_closed=int(closed==0),
        missing=int(not eligible(text)),eligible_n=len(eligible(text)),looplines=loops,reflines=refs)

def mechanics(rows):
    toy=parse('~我愛你。我愛你。我愛你。~我愛你。~天')
    assert toy['looplines']==toy['reflines']=={'我愛你'} and toy['pairs']==2 and toy['hits']==1
    assert not parse('~來來。來來。來來')['loop'] and parse('~來來來來')['third']
    data=[]; pairs=Counter(); first=Counter(); first_example={}
    all_records=[]
    for r in rows:
        assert all(len(t)==81 for t in r['text'])
        measured=list(map(parse,r['text']))
        for a,(d,stats) in enumerate(zip(measured,r['stats'])):
            assert (stats[0],stats[5])==(d['trigger_n'],d['completion_n']), (r['seed'],a)
            assert 0<=stats[3]<=stats[1]+1e-10
            assert abs(stats[2]-[0,stats[7],stats[1],stats[1]][a])<1e-10
            for label in ['looplines','reflines']:
                d[label+'_kept']=int(bool(d[label]&measured[S][label]))
            record={'seed':r['seed'],'arm':ARMS[a],**d}
            for k in ['looplines','reflines']: record[k]=' '.join(sorted(d[k]))
            all_records.append(record)
        for a,b in [(S,G),(S,R),(G,R),(S,O)]:
            pos=next((i for i,(x,y) in enumerate(zip(r['text'][a],r['text'][b])) if x!=y),None)
            if pos is None: continue
            pairs[a,b]+=1; first[a,b]+=pos
            if O not in (a,b):
                # They MUST only diverge after an at-risk prefix.
                x=r['text'][a][:pos].split('~')[-1]
                assert x and x[-1] not in SEP
                copies=Counter(y for u,y in zip(x,x[1:]) if u==x[-1] and y not in SEP)
                assert max(copies.values(),default=0)>=2
                if (a,b)==(S,G):
                    assert copies[r['text'][a][pos]]>=2
        if measured[S]['loop'] and not measured[G]['loop'] and measured[G]['reflines']&measured[S]['reflines']:
            first_example.setdefault('illustration (post hoc first stock loop lost, same refrain retained)',r)
        data.append(measured)
    with open('structural.tsv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(all_records[0]),delimiter='\t',lineterminator='\n'); w.writeheader(); w.writerows(all_records)
    say('\nMECHANICAL | all seeds; joint paired seed bootstrap, indicators except where noted')
    say('Independent streaming triggers/completions and amounts agree for all',len(all_records),'records. Fixtures and all first divergence checks PASS')
    keys=[k for k,v in data[0][0].items() if isinstance(v,int)]
    A=torch.tensor([[[d[k] for k in keys] for d in v] for v in data],dtype=torch.float64)
    boot=matched(A,11879); M={k:boot[:,:,i] for i,k in enumerate(keys)}
    M['anaphora']=M['hits']/M['pairs']
    for i,name in enumerate(ARMS):
        c=dict(zip(keys,A[:,i].sum(0).int().tolist()))
        say('arm counts',name,c)
        say(f"{name} loop {c['loop']}/{len(rows)} refrain {c['refrain']}/{len(rows)} anaphora {c['hits']}/{c['pairs']} ",
            f"stock loop line kept in {c['looplines_kept']}/{int(A[:,0,keys.index('loop')].sum())} stock refrain retained in {c['reflines_kept']}/{int(A[:,0,keys.index('refrain')].sum())}")
    for k in ['loop','refrain','anaphora','clean','third','never','completion_n','trigger_n','any_ana','pairs']:
        summary('mechanical '+k,M[k])
    for k in ['looplines','reflines']:
        den=M['loop' if k=='looplines' else 'refrain'][:,S:S+1]
        say('conditional on stock has',k,'same sequence retained:',' | '.join(f'{arm} {render(M[k+"_kept"][:,a]/den[:,0])}' for a,arm in enumerate(ARMS)))
    for (a,b),n in pairs.items():
        say('first split',ARMS[a],ARMS[b],f'{n}/{len(rows)} = {n/len(rows):.5f}, same {len(rows)-n}/{len(rows)}; mean position if split {first[a,b]/n:.3f}')
    for label,item in first_example.items():
        say(label,item['seed']);
        for name,text in zip(ARMS,item['text']): say(name,shown(text))
    say('\nDELETION | raw pre-mask pre-temperature; shares per draw unless otherwise specified')
    stats=torch.tensor([r['stats'] for r in rows]); t=stats.sum(0)
    for a,arm in enumerate(ARMS):
        w=t[a]; n=len(rows)*80
        say(f'{arm} triggers {int(w[0])}/{n} = {w[0]/n:.6f}, observed completions {int(w[5])}/{int(w[0])} = {w[5]/w[0]:.6f}, raw copy mass {w[7]/n:.6f}, renormalized copy {w[8]/n:.6f}, deleted {w[2]/n:.6f}, gate budget {w[1]/n:.6f}, random overlap fraction {w[3]/w[1]:.6f}')
    say('Deleted mass gate - random on own paths',render(matched((stats[:,G,2]-stats[:,R,2])/80,18112)))
    say('Fixed stock at-risk prefixes: same trigger, same mass; conditional probability of completing third+ pair, after sampler')
    p=stats[:,S,[6,11,9,10,0]]; b=matched(p,91148)
    summary('fixed',b[:,:4]/b[:,4:])
    # Additional diagnostics: arm-specific missingness, no complete case substitution.
    say('\nS pool ONLY | uniform 10–30 trimmed between consecutive ~; yield denominators include all assigned seeds')
    H=A[1536:]; bs=matched(H,11404)
    for a,name in enumerate(ARMS):
        c=dict(zip(keys,H[:,a].sum(0).int().tolist()))
        say(name,'no nonempty closed',f"{c['no_closed']}/1536",'no eligible',f"{c['missing']}/1536",'eligible',f"{1536-c['missing']}/1536",'eligible stanzas',c['eligible_n'])
    for k in ['no_closed','missing']: summary('S '+k,bs[:,:,keys.index(k)])
    ok=1-H[:,:,keys.index('missing')]; complete=int(ok.prod(1).sum())
    say('S joint coverage',f'{complete}/1536 = {complete/1536:.5f}, joint exclusions {1536-complete}/1536; by # eligible arms',torch.bincount(ok.sum(1).long(),minlength=5).tolist())
    def delta(k,j): return ci(M[k][:,G]-M[k][:,j])
    v,l,h=delta('loop',S); u,x,y=delta('loop',R)
    tests={'A':v<=-.040 and h<0 and u<=-.010 and y<0,'B':delta('refrain',S)[1]>-.020 and delta('refrain',O)[1]>0,
           'C':delta('anaphora',S)[1]>-.010 and delta('anaphora',O)[1]>0}
    say('A stock leg',v<=-.040 and h<0,'random leg',u<=-.010 and y<0, 'A/B/C',tests)
    return tests,complete

MARK_KEYS=['mark','good','broken','r','s','h','r_loss','s_loss','h_loss']
def vec(code):
    grade=int(code[0]); reasons=[int(code[1:]==s) for s in 'rsh']
    return [grade,int(grade==2),int(grade==0),*reasons,*[(2-grade)*x for x in reasons]]

def getmarks(key):
    expected={(a['reader'],a['id']) for a in key}; got={}
    for i in range(1,9):
        lock=Path(f'sealed{i}.sha256')
        if not lock.exists(): say('MISSING lock',i); continue
        check_digest(lock); say('reader',i,'lock PASS',sha(lock))
        for form in 'PS':
            f=Path(f'reader{i}/{form}.marks')
            if not f.exists(): continue
            assert sha(f)+'  '+str(f) in lock.read_text().splitlines()
            ids=[]
            for row in f.read_text().splitlines():
                if not row.strip(): continue
                id_,code=row.split(); k=(i-1,id_)
                assert id_.startswith(form) and k in expected and k not in got and re.fullmatch('2|[01][srh]',code), (k,code)
                ids.append(id_); got[k]=code
            say('reader',i,form,'marks',len(ids),'ordered',ids==sorted(ids),'sha256',sha(f))
    say('valid unique marks / displays',f'{len(got)}/{len(expected)}','missing',len(expected)-len(got))
    with open('readings.tsv','w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n'); w.writerow(['reader','id','form','seed','arm','stratum','block','rating','display'])
        for a in key:
            a['code']=got.get((a['reader'],a['id']))
            w.writerow([a['reader']+1,a['id'],a['form'],a['seed'],ARMS[a['arm']],a['stratum'],a['block'],a['code'],a['display']])
    return len(got)

def form_analysis(form,info,key):
    say('\nBLIND',form,'poststrata (gate != random; gate == random != stock; all three same)',info)
    kk=[a for a in key if a['form']==form]; blocks=defaultdict(list); readers=defaultdict(list); seeds=defaultdict(list)
    for a in kk:
        blocks[a['block']].append(a); readers[a['reader']].append(a); seeds[a['seed']].append(a)
    assert len(seeds)==sum(info['sample']) and all(len(v)==4 and len({a['reader'] for a in v})==len({a['arm'] for a in v})==4 for v in seeds.values())
    for z in blocks.values():
        assert len(z)==16 and len({(a['reader'],a['arm']) for a in z})==16
    for i,items in sorted(readers.items()):
        assert len(set(a['seed'] for a in items))==len(items)
        codes=[a['code'] for a in items if a['code'] is not None]
        if codes: say(f'{form} reader {i+1}: {len(codes)} mean {statistics.mean(int(x[0]) for x in codes):.4f}, arms',dict(sorted(Counter(a['arm'] for a in items).items())),'marks',dict(sorted(Counter(codes).items())))
    keep={k for k,v in blocks.items() if all(a['code'] for a in v)}
    say(form,'complete matched four-seed blocks',f'{len(keep)}/{len(blocks)}')
    if not keep: return None
    by=defaultdict(list); agree=Counter(); raw_by=[Counter() for _ in range(4)]; equal_seeds=Counter(); byarm=[]
    for block in sorted(keep):
        z=blocks[block]; bv=[]
        for s in sorted({a['seed'] for a in z}):
            arms=sorted(seeds[s],key=lambda a:a['arm']); codes=[a['code'] for a in arms]; labels=[a['display'] for a in arms]
            for i,j in itertools.combinations(range(4),2):
                if labels[i]==labels[j]:
                    agree['pairs']+=1; agree['same_grade']+=int(codes[i][0]==codes[j][0]); agree['same_code']+=int(codes[i]==codes[j]); agree['severe']+=int(abs(int(codes[i][0])-int(codes[j][0]))==2)
            raw=torch.tensor([vec(x) for x in codes],dtype=torch.float64); pooled=raw.clone()
            for i in range(4):
                raw_by[i][codes[i]]+=1
                ii=[j for j in range(4) if labels[i]==labels[j]]
                if len(ii)>1: pooled[i]=raw[ii].mean(0)
            for j in [S,R,O]: equal_seeds[j]+=int(labels[j]==labels[G])
            assert (pooled[:,0]+pooled[:,6:].sum(1)-2).abs().max()<1e-10
            bv.append(torch.stack([pooled,raw])); byarm.append(bv[-1])
        by[z[0]['stratum'],z[0]['team']].append(torch.stack(bv).mean(0))
    say(form,'unweighted identical gate displays vs stock random off',*[equal_seeds[i] for i in [S,R,O]],'of',len(byarm))
    say(form,'same display pairs (non-independent)',dict(agree),'exact grade',f"{agree['same_grade']}/{agree['pairs']}")
    for j in range(4): say(form,'unweighted raw counts',ARMS[j],dict(sorted(raw_by[j].items())))
    population=info['population']; denom=sum(population[k] for k in range(3) if any(by[k,t] for t in range(2)))
    say(form,'represented mass',f'{denom}/{sum(population)}','omitted',sum(population)-denom)
    group_est=[]; bsum=0
    for k in range(3):
        count=sum(len(by[k,t]) for t in range(2)); weight=population[k]/denom
        if not count: continue
        for team in range(2):
            z=by[k,team]
            if not z: continue
            weight_t=weight*len(z)/count
            arr=torch.stack(z); avg=arr.mean(0)
            say(form,'stratum',k,'team',team,'nblocks',len(z),'weight',f'{weight_t:.6f}','pooled marks',*[f'{v:.4f}' for v in avg[0,:,0]],'r',*[f'{v:.4f}' for v in avg[0,:,3]])
            bsum=bsum+weight_t*matched(arr,47904+100*ord(form)+10*k+team)
        group_est.append((k,count))
    # Never treat raw enriched counts as population rates.
    say(form,'weighted paired estimates, primary = pool identical displays within seed, sensitivity = raw')
    for mode,label in enumerate(['pooled','raw']):
        for j,k in enumerate(MARK_KEYS):
            x=bsum[:,mode,:,j]
            if mode==0 or k in ['mark','r','good','broken']:
                summary(form+' '+label+' '+k,x,k in ['mark','r'])
    if denom!=sum(population): say(form,'OPEN for full pool; omitted stratum'); return None
    return {k:bsum[:,0,:,j] for j,k in enumerate(MARK_KEYS)}

def reading(rows,complete):
    say('\nBLIND DESIGN | gpt-6.3-astra high, 8 sessions, 2 at once maximum; scores 0 1 2')
    info,key,files=build(rows); assert info['S']['population'] and sum(info['S']['population'])==complete
    assert [info,key]==json.loads(Path('key.json').read_text())
    for name,text in files.items(): assert Path(name).read_text()==text, name
    assert len({(a['seed'],a['reader']) for a in key})==len(key)
    say('Reconstructed all decks and key; unique reader/seed pairs',len(key),'PASS. Arm order',*ARMS)
    n=getmarks(key)
    P,H=[form_analysis(x,info[x],key) for x in 'PS']
    tests={'D':None,'E':None,'F':None}
    if P is not None:
        def diff(Z,k,arm): return Z[k][:,G]-Z[k][:,arm]
        for k,limit,sign,label in [('r',.03,-1,'D'),('mark',.08,1,'E')]:
            d=ci(sign*diff(P,k,S)); u=ci(sign*diff(P,k,R))
            tests[label]=d[0]>=limit and d[1]>0 and u[1]>0
            say('decision',label,'stock leg',d[0]>=limit and d[1]>0,'random leg',u[1]>0)
        if H is not None:
            delta=diff(P,'mark',S)-diff(H,'mark',S); q=diff(H,'mark',S)
            say('poem minus stanza effect gate - stock',render(delta,True))
            v,lo,hi=ci(q); eq=lo>-.1 and hi<.1
            say('stanza equivalent',eq,'material gain',v>=.1 and lo>0)
            tests['F']=tests['E'] and ci(delta)[0]>=.08 and ci(delta)[1]>0 and eq
    say('reader votes',tests)
    return tests

def main():
    assert sha(WF)==WANT
    assert sha('deck.sha256')=='6c9c0a1665d2d88ffc19b1735dcdf7e17f8a0a7f0f51f3539f0cf47116427c1e'
    check_digest('deck.sha256')
    say(Path('generation.txt').read_text()); say('Input locks PASS; deck manifest SHA256',sha('deck.sha256'))
    rows=[json.loads(x) for x in Path('poems.jsonl').read_text().splitlines()]
    assert [r['seed'] for r in rows]==list(range(114272001,114275073))
    votes,complete=mechanics(rows)
    if not mechanical_only:
        votes.update(reading(rows,complete))
        k=sum(x is True for x in votes.values()); m=sum(x is not None for x in votes.values())
        result='OPEN' if m<6 else 'SUPPORTED' if k==6 else 'PARTIAL' if k else 'REFUTED'
        say('VERDICT',result,f'{k}/{m}',votes)
        say('readings.tsv SHA256',sha('readings.tsv'))
    say('structural.tsv SHA256',sha('structural.tsv'))
    say('analyze.py SHA256',sha('analyze.py')); say('weights final',sha(WF)); assert sha(WF)==WANT
    say('End integrity PASS')
if __name__=='__main__':
    mechanical_only='--mechanics' in sys.argv
    with open('mechanics.txt' if mechanical_only else 'output.txt','w') as log: main()
    print('Analysis complete',log.name,sha(log.name))
