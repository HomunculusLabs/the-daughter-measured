"""D184. From run dir: dpy generate.py, then dpy analyze.py. CPU torch only.
All written texts are new. Two passes: independent prefix replay and paired free outcomes.
"""
import sys
sys.dont_write_bytecode=True
import math, json, re, csv, time, os
from collections import Counter,defaultdict
from pathlib import Path
import torch
import generate as g
from generate import T,V,TEMP,MOON,SEP,START,N,NC,lines,opportunities,ranklines,oracle,law,unif,sha
BOOT=4000
BSEED=184550184

def say(*args):
    print(*args,file=log,flush=True)

def pct(z): return f'{z*100:.3f}%'
def interval(z):
    assert z.shape==(BOOT+1,)
    a=z[1:][torch.isfinite(z[1:])]
    if len(a)<BOOT*.99: return float(z[0]),float('nan'),float('nan')
    lo,hi=torch.quantile(a,torch.tensor([.025,.975])).tolist()
    return float(z[0]),lo,hi

def ci(z):
    x,l,h=interval(z); return f'{x:.5f} [{l:.5f}, {h:.5f}]'

def resample(features):
    # Integer weights of paired seed bootstraps. Same random-index matrix for every column and line.
    gen=torch.Generator().manual_seed(BSEED)
    x=torch.stack(list(features.values()),dim=1).contiguous(); assert len(x)==N
    parts=[x.sum(0,keepdim=True)]
    for b in range(0,BOOT,80):
        ids=torch.randint(N,(min(80,BOOT-b),N),generator=gen)
        w=torch.zeros(ids.shape).scatter_add_(1,ids,torch.ones(ids.shape))
        parts.append(w@x)
    arr=torch.cat(parts,0)
    return {k:arr[:,i] for i,k in enumerate(features)}

def wilson_upper(lost):
    z=1.6448536269514722; p=lost/N
    return (p+z*z/(2*N)+z*math.sqrt(p*(1-p)/N+z*z/(4*N*N)))/(1+z*z/N)

def signp(a,b):
    d=a+b; return min(1.,2*sum(math.comb(d,i) for i in range(min(a,b)+1))/2**d)

def read_inputs():
    manifest=Path('generation.txt').read_text(); say(manifest.rstrip()); assert 'GENERATION PASS' in manifest
    for name in ['PREREG.md','generate.py','cal.jsonl','calibration.json','eval.jsonl','evaluation.json','extra.jsonl']:
        assert sha(name) in manifest,name
    assert sha(g.WF)==g.EXPECTED
    say('D184 analyze.py SHA256',sha('analyze.py'),'EXPLORATORY.md SHA256',sha('EXPLORATORY.md'))
    say('CPU threads',torch.get_num_threads(),'nice',os.nice(0),'paired two-sided pointwise 95% percentile intervals',BOOT,'seed',BSEED)
    say('Thresholds: 200 G opportunity seeds, 80 S and 80 G positives, 40 expected G; survival >=0.60 lower>0.50; opening drops >=0.50 lower>0.35; alternative retain >=0.80 lower>0.65; endings >=0.20 lower>0.10; specificity >=0.05 lower>0 p<0.05 discordant>=10; collateral 10 per 10000 >=40 positives. 2 close supported controls for superiority, >=40 risk seeds, >=15 triples. Approximate 80% power sizing 9.78 per 10000 at 0.002 discordance.')
    cal=json.loads(Path('calibration.json').read_text()); ev=json.loads(Path('evaluation.json').read_text())
    stock={}; gated={}; extra=defaultdict(dict)
    for line in Path('eval.jsonl').read_text().splitlines():
        s,a,b=json.loads(line); stock[s]=a; gated[s]=b
        assert len(a)==len(b)==T+1 and a.startswith('~') and b.startswith('~') and '＊' not in a+b
    assert list(stock)==list(range(START,START+N))
    for line in Path('extra.jsonl').read_text().splitlines():
        xy,s,t,r,stats=json.loads(line); assert s not in extra[xy]; extra[xy][s]=(t,r,stats)
    rank=ranklines(cal); panel=[MOON]+rank[:3]; f,_,b=cal[MOON]
    def close(xy): return .5<=cal[xy][0]/f<=2 and abs(cal[xy][2]-b)<=.15
    close_set={xy for xy in rank if close(xy)}
    say('\nMATCH calibration stock F=poems with closed XY; starts=boundary X with space for Y; B=mean vocabulary-only Y at those starts')
    say('eligible other strings',len(rank),'caliper pass',len(close_set),sorted(close_set),'factor 2, absolute 0.15')
    for j,xy in enumerate([MOON]+rank):
        f1,n1,p1=cal[xy]; f2,n2,p2=ev.get(xy,[0,0,float('nan')]); d=math.log2(f1/f)**2+((p1-b)/.15)**2
        say(f'{j} {xy} cal_F={f1}/{NC} starts={n1} B={p1:.6f} delta_B={p1-b:+.6f} F_ratio={f1/f:.5f} distance2={d:.5f} close={close(xy)} eval_F={f2}/{N} eval_starts={n2} eval_B={p2:.6f}')
    return cal,rank,panel,close_set,stock,gated,extra

# Independent, regex-driven parser. Prior positions store the actual first characters of closed lines.
SIGNS=re.compile('['+re.escape(SEP)+']')
def collect(texts,candidates):
    out=defaultdict(list); count=Counter()
    for s,text in texts.items():
        prev=-1; repeated=set(); at=defaultdict(list); seen=set()
        for hit in SIGNS.finditer(text):
            t=hit.start(); token=text[prev+1:t]
            if token in candidates:
                at[token].append(prev+1)
                if len(at[token])==2: repeated.add(token)
                else: repeated.discard(token)
            if text[t]=='~': repeated.clear(); at.clear()
            prev=t
            if t>T-3: break
            for xy in sorted(repeated):
                assert g.SPL.split(text[:t+1].rsplit('~',1)[-1]).count(xy)==2
                first=xy not in seen; seen.add(xy)
                out[xy].append((s,t,tuple(at[xy]),first)); count[xy]+=first
    return out,count

def predict(m,tasks,word):
    # Each task is one unselected (by NEXT draw) opportunity. Right pad AFTER forcing XY.
    # Reconstruct vocabulary/slot split from unaltered full stock forward + cache.
    stats=[]; ucache={}; mx=0.
    for k in range(0,len(tasks),32):
        chunk=tasks[k:k+32]; rows=[]; ts=[]; goals=[]; positions=[]; us=[]; bans=[]
        for label,xy,s,text,t,prior,first in chunk:
            prefix=text[:t+1]; x,y=m.encode(xy); assert prefix[-1] in SEP and 1 not in (x,y)
            full=prefix+xy; rows.append(m.encode(full)); ts.append(t); goals.append((x,y))
            positions.append(prior if prior else (0,0))
            if s not in ucache: ucache[s]=unif(s)
            us.append(float(ucache[s][t])); bans.append([oracle(prefix),oracle(prefix+xy[0]),oracle(full)])
            assert not bans[-1][0]
            if prior: assert xy[1] in bans[-1][1]
        length=max(map(len,rows)); n=len(chunk); ids=torch.tensor([r+[0]*(length-len(r)) for r in rows]); cache={}
        ri=torch.arange(n); tt=torch.tensor(ts)[:,None]+torch.arange(3)
        pp=m.forward(ids,cache)[ri[:,None],tt].exp(); cp=cache['copy'][ri[:,None],tt]
        slot_ids=ids[:,None,:].expand(-1,3,-1); copied=torch.zeros_like(pp).scatter_add_(2,slot_ids,cp)
        v=pp-copied; assert v.min()>-1e-12; v=v.clamp_min(0.)
        mx=max(mx,float((v+copied-pp).abs().max()))
        mask=torch.zeros_like(pp,dtype=torch.bool); want=torch.zeros_like(mask)
        for i,ban in enumerate(bans):
            for j,sym in enumerate(ban):
                for c in sym: mask[i,j,m.id[c]]=True
        X,Y=torch.tensor(goals).T; want[ri,0,X]=True; want[ri,1,Y]=True; want[:,2,m.encode(SEP)]=True
        cg=copied.masked_fill(mask,0.); assert not (mask & ~word).any()
        assert not (cg[ri,1,Y]*torch.tensor([bool(a[5]) for a in chunk])).any()
        # D removes event copies left under G; in step 3 the event is all separators.
        D=cg.masked_fill(want,0.)
        def prob(p): return (law(p)*want).sum(-1)
        ps={a:prob(v+c) for a,c in [('S',copied),('G',cg),('D',D)]}; ps['V']=prob(v)
        # Same sham on the same prefix, even if the free trajectory split.
        budget=copied[ri,0,X,None]; eligible=word[ids]*cp[:,0]; cuts=g.arc(eligible,budget,torch.tensor(us)[:,None])
        mismatch=(cuts.sum(1,keepdim=True)-budget).abs().max(); assert mismatch<1e-10 and not (cuts*~word[ids]).any()
        mx=max(mx,float(mismatch)); over=(cuts*(ids==X[:,None])).sum(1)
        rawr=v[:,0].scatter_add(1,ids,cp[:,0]-cuts); rp=law(rawr)[ri,X]
        pos=torch.tensor(positions); source=cp[:,0].gather(1,pos).sum(1)
        firstmass=(cp[:,0]*(ids==X[:,None])*torch.cat((torch.zeros((n,1),dtype=torch.bool),~word[ids[:,:-1]]),1)).sum(1)
        for i,(label,xy,s,text,t,prior,first) in enumerate(chunk):
            real=text[t+1:t+4]; r1=int(real[0]==xy[0]); r2=int(real[:2]==xy); r3=int(r2 and real[2] in SEP)
            row=dict(label=label,xy=xy,seed=s,t=t,first=int(first),boundary=repr(text[t]),realX=r1,realXY=r2,realLine=r3)
            for a,values in ps.items():
                aa,b,c=values[i].tolist(); row.update({a+'a':aa,a+'b':b,a+'c':c,a+'ab':aa*b,a+'abc':aa*b*c})
            a,b,c=ps['G'][i].tolist(); row['Ra']=float(rp[i]); row['Rentry']=row['Ra']*b*c
            for j,q in enumerate('abc'):
                for name in 'DVS':
                    p=[a,b,c]; p[j]=row[name+q]; row[name+'at'+q]=math.prod(p)
            row.update(copyX=float(budget[i]),vocabX=float(v[i,0,X[i]]),openingX=float(firstmass[i]),pairX=float(source[i]) if prior else 0.,overlap=float(over[i]),GcopyY=float(cg[i,1,Y[i]]),ScopyY=float(copied[i,1,Y[i]]),vocabY=float(v[i,1,Y[i]]))
            if prior:
                assert row['GcopyY']==0 and row['Gb']==row['Db'] and row['pairX']<=row['openingX']+1e-12
                assert row['Da']<=a+1e-12 and row['Dc']<=c+1e-12
            stats.append(row)
    return stats,mx

def fixed_data(m,cal,rank,panel,stock,gated,extra):
    word=torch.tensor([c not in SEP+'＊' for c in m.vocab]); gop,gn=collect(gated,set(rank)|{MOON}); sop,sn=collect(stock,set(panel))
    loc=[xy for xy in rank if .5<=cal[xy][0]/cal[MOON][0]<=2 and gn[xy]>=10]
    exp=[xy for xy in rank if gn[xy]>=40]; tasks=[]
    for label,texts,op in [('G',gated,gop),('S',stock,sop)]:
        todo=sorted(set(panel+loc+exp)) if label=='G' else panel
        for xy in todo:
            if xy in panel:
                byseed=defaultdict(list)
                for s,t,_,_ in op[xy]: byseed[s].append(t)
                if label=='G': assert set(byseed)==set(extra[xy])
                for s,t in texts.items(): assert byseed.get(s,[])==opportunities(t,xy)
            for s,t,pos,first in op[xy]:
                if label=='G' and first and xy in exp+[MOON]:
                    b=pos[0]-1; assert texts[s][b+1:b+3]==xy and texts[s][b+3] in SEP
                    tasks.append(('E',xy,s,texts[s],b,(),True))
                if xy in panel or xy in loc or first: tasks.append((label,xy,s,texts[s],t,pos,first))
    print('paired pages including baseline sensitivity',len(tasks),flush=True)
    raw,err=predict(m,tasks,word)
    grouped=defaultdict(list)
    for r in raw: grouped[r['label'],r['xy']].append(r)
    with open('pages.tsv','w') as f:
        w=csv.DictWriter(f,list(raw[0]),delimiter='\t',lineterminator='\n'); w.writeheader(); w.writerows(raw)
    say('\nIndependent parser agreement on all panel S,G texts; complete G exposure sets match extra.jsonl. Forced G Y copy zero at every third opportunity. PASS')
    say('pages.tsv',len(raw),sha('pages.tsv'),'max reconstruction or arc error',err)
    say('Panel distinct G risk seeds',[(x,gn[x]) for x in panel],'S',[(x,sn[x]) for x in panel]); say('local controls',loc,'exploratory candidates',exp)
    return grouped,loc,exp

def fixed_table(xy,label,rows):
    say('\nFIXED',xy,'pages from',label,'seeds',sum(r['first'] for r in rows),'openings',len(rows))
    if not rows: return None
    keys=list(rows[0])[6:]; a=torch.zeros(N,len(keys)+1)
    z=torch.tensor([[1.]+[float(r[k]) for k in keys] for r in rows]); ids=torch.tensor([r['seed']-START for r in rows]); a.index_add_(0,ids,z)
    b=resample(dict(zip(['n']+keys,a.T))); n=b['n']
    say('Observed boundary -> X -> XY -> closed',int(n[0]),*[int(b[k][0]) for k in ('realX','realXY','realLine')])
    say('G exposure per separator',dict(Counter(r['boundary'] for r in rows)) if label=='G' else 'S sensitivity')
    for mode in ['S','G','V','D']:
        u,v,w,uv,uvw=[b[mode+k] for k in ['a','b','c','ab','abc']]
        say(mode,'plain means X/Y/close',*(f'{float(d[0]/n[0]):.6f}' for d in (u,v,w)),'chain X',ci(u/n),'Y|X',ci(uv/u),'end|XY',ci(uvw/uv),'hazard',ci(uvw/n),f'sum={uvw[0]:.4f}')
    main=b['Gabc']
    for k in ['Data','Vata','Rentry','Sata','Datb','Vatb','Satb','Datc','Vatc','Satc','Vabc','Sabc']:
        say(k,'switch mean hazard',ci(b[k]/n),'loss relative G',ci(1-b[k]/main))
    say('same-page R start',ci(b['Ra']/n),'R minus T hazard / G',ci((b['Rentry']-b['Data'])/main))
    say('raw before mask/temperature: mean masses',*(f'{k}={float(b[k][0]/n[0]):.6f}' for k in ('vocabX','copyX','openingX','pairX','overlap','vocabY','ScopyY','GcopyY')))
    say('raw copy X fraction of raw X',ci(b['copyX']/(b['copyX']+b['vocabX'])),'share from earlier X openings',ci(b['openingX']/b['copyX']),'share from two current-stanza XY starts',ci(b['pairX']/b['copyX']),'sham overlap/deleted',ci(b['overlap']/b['copyX']))
    return dict(n=int(n[0]),seeds=sum(r['first'] for r in rows),expected=float(main[0]),T=1-b['Data']/main,V=1-b['Vata']/main,end=1-b['Vatc']/main)

def summarize_matching(grouped,loc,exp):
    def describe(table,fields):
        cells=defaultdict(lambda:[[],[]])
        for r,k in table: cells[k][int(r['xy']!=MOON)].append(r)
        total=sum(len(z[0]) for z in cells.values()); u,v=[],[]
        for z,y in cells.values():
            if not z or not y: continue
            u.extend((row,1.) for row in z); v.extend((row,len(z)/len(y)) for row in y)
        say('coverage',len(u),'/',total,'controls',len(v),'controls by line',dict(Counter(r['xy'] for r,w in v)))
        if not u: say('NO OVERLAP'); return
        ess=len(u)**2/sum(w*w for r,w in v)
        say(f'coverage fraction={len(u)/total:.5f} effective control size={ess:.2f} shared bins={sum(bool(z and y) for z,y in cells.values())}')
        for lab,rows in [('moon',u),('matched',v)]:
            def wm(k):return sum(w*r[k] for r,w in rows)/len(u)
            say(lab,*(f'{k}={wm(k):.6f}' for k in fields+['Vb','Gabc','Data']),f'T relative loss={1-wm("Data")/wm("Gabc"):.5f}')
    say('\nREGISTERED local G match F within factor 2; ≥10 opportunity seeds, .05 P_V bins, ≥50% coverage for interpretation')
    pairs=[(r,math.floor(r['Vb']/.05)) for xy in [MOON]+loc for r in grouped['G',xy]]
    describe(pairs,[])
    say('EXPLORATORY ONLY (EXPLORATORY.md): first natural G episode; coarsened baseline stock local frequency x baseline Vb x opportunity Vb; 50% coverage and effective size 40 required')
    pairs=[]
    for xy in [MOON]+exp:
        baseline={r['seed']:r for r in grouped['E',xy]}
        for r in grouped['G',xy]:
            if not r['first']: continue
            b=baseline[r['seed']]; a=b['Sabc']; v=b['Vb']
            pairs.append((dict(r,baseF=a,baseB=v),(math.floor(math.log2(a)),math.floor(v/.05),math.floor(r['Vb']/.05))))
    describe(pairs,['baseF','baseB'])

# Closed-line sets, not substring searching. Within-stanza triples and across-stanza returns are separate events.
def outcomes(text,xy):
    table=lines(text); trip=int(max(table.get(xy,{0:0}).values())>=3)
    other={x for x in table if x.startswith('月') and x!=MOON}
    inside={x for x in table if '月' in x and x!=MOON}
    ret={x for x in table if len(table[x])>=2}; long={x for x in ret if len(x)>=3}
    sets={'other':other,'contains':inside,'moonreturn':{MOON}&ret,'refrain':long,'otherreturn':other&ret,'anyreturn':ret}
    count={'trip':trip}
    if xy==MOON:
        count.update({k:int(bool(val)) for k,val in sets.items()})
        count['other_n']=sum(sum(table[x].values()) for x in other)
        count['contains_n']=sum(sum(table[x].values()) for x in inside)
        count['moon_n']=sum(table.get(MOON,{}).values())
        count['otherret_n']=len(sets['otherreturn'])
    return count,sets

def free_table(xy,stock,gated,extra,writer):
    labels=['S','G','T','R']; keys=list(outcomes('~',xy)[0]); iof={k:i for i,k in enumerate(keys)}
    arr=torch.zeros(N,4,len(keys)); exp=torch.zeros(N,dtype=torch.bool); flow=Counter(); byarm=Counter(); diffs=Counter(); exact=Counter()
    for s in stock:
        a,b=stock[s],gated[s]; c,d,z=extra[xy].get(s,(b,b,None)); exposed=z is not None
        exp[s-START]=exposed
        res=[outcomes(t,xy) for t in [a,b,c,d]]
        assert exposed or not res[1][0]['trip']
        arr[s-START]=torch.tensor([list(h.values()) for h,_ in res])
        for j,(item,sets) in enumerate(res):
            if exposed and j>=2:
                txt=(c,d)[j-2]; name=labels[j]; assert int(z[j-2][0])==len(opportunities(txt,xy))
                for k,value in zip(['triggers','budget','overlap','removed'],z[j-2]): byarm[name,k]+=value
                diffs[name]+=txt!=b
                if txt!=b:
                    p=next(t for t in range(len(b)) if txt[t]!=b[t]); assert p-1 in opportunities(b,xy)
                    if j==2: assert b[p]==xy[0]
                if xy==MOON:
                    for k,bset in res[1][1].items():
                        exact[name,k,'Gstrings']+=len(bset); exact[name,k,'lost']+=len(bset-sets[k]); exact[name,k,'new']+=len(sets[k]-bset)
                        exact[name,k,'anyloss']+=int(bool(bset-sets[k]))
            if xy==MOON or exposed or item['trip']:
                writer.writerow([xy,s,labels[j],int(exposed)]+[item.get(key,'') for key in list(outcomes('~',MOON)[0])])
        if exposed: diffs['TR']+=c!=d
    say('\nFREE',xy,'G risk seeds',int(exp.sum()),'/',N,'different texts vs G (TR means T vs R)',dict(diffs))
    for name in ['T','R']:
        vals=[byarm[name,k] for k in ('triggers','budget','overlap','removed')]
        say(name,'own triggers',int(vals[0]),'own budget/overlap/removed',*(f'{v:.6f}' for v in vals),'overlap/deleted',f'{vals[2]/vals[1]:.5f}' if vals[1] else 'NA')
    for j,label in enumerate(labels):
        cnt=arr[:,j].sum(0); cc=arr[exp,j].sum(0)
        say(label,'full counts',dict(zip(keys,cnt.int().tolist())),'G-exposed counts',dict(zip(keys,cc.int().tolist())))
        say(label,'tripled',f'{int(cnt[0])}/{N}',pct(float(cnt[0])/N),'G-exposed',f'{int(cc[0])}/{int(exp.sum())}',pct(float(cc[0]/exp.sum())))
    if not exp.any(): return None
    b=resample({(k,l):arr[:,j,i] for j,l in enumerate(labels) for i,k in enumerate(keys)})
    s,g0,t,r=[b['trip',l] for l in labels]; valid_s=s[0]>0; valid_g=g0[0]>0
    out={'S':int(s[0]),'G':int(g0[0]),'T':int(t[0]),'R':int(r[0]),'seeds':int(exp.sum())}
    if valid_s:
        out['surv']=g0/s; say('G/S incidence ratio',ci(g0/s))
    if valid_g:
        out['loss']=1-t/g0; out['specific']=(r-t)/g0
        say('T loss vs G',ci(1-t/g0),'R loss vs G',ci(1-r/g0),'specificity (R-T)/G',ci((r-t)/g0))
    for k in keys:
        pairs=[('S','G'),('G','T'),('G','R'),('R','T')] if k=='trip' else [('G','T'),('G','R')]
        for a,h in pairs:
            delta=(b[k,h]-b[k,a])*10000/N
            detail=''
            if not k.endswith('_n'):
                y=arr[:,labels.index(a),iof[k]]; z=arr[:,labels.index(h),iof[k]]
                lost=int((y>z).sum()); gain=int((y<z).sum()); p=signp(lost,gain)
                detail=f'lost={lost} new={gain} discordant={lost+gain} p={p:.8g} gross WilsonU/10000={10000*wilson_upper(lost):.5f}'
                if k=='trip' and a=='R':
                    out.update(discord=lost+gain,p=p)
                    say('R-T approximate 80% MDE per 10000',f'{2.80*delta[1:].std():.5f}')
                if k in ('other','moonreturn','refrain') and h=='T':
                    out[k]='OPEN' if y.sum()<40 else ('PASS' if interval(delta)[1]>-10 and wilson_upper(lost)*10000<10 else 'MISS')
            say(k,h+'-'+a,'per 10000',ci(delta),detail)
    if xy==MOON:
        for k in ['other','contains','moonreturn','refrain','otherreturn','anyreturn']:
            for lab in 'TR': say('G-exposed specific strings (one per seed,distinct text)',k,lab,*(f'{v}={exact[lab,k,v]}' for v in ['Gstrings','lost','new','anyloss']))
    return out

def verdict(panel,close,free,fixed):
    say('\nDECISIONS D184. Individual margins; support before interpretation.')
    def above(z,minpt,minlo):
        v,l,h=interval(z); return v>=minpt and l>minlo
    def enough(x):
        f=free[x]; return bool(f and f['seeds']>=40 and f['G']>=15 and fixed[x,'G'])
    for xy in panel:
        say('control-style support',xy,enough(xy),'close calibration control',xy in close)
    q=free[MOON]; z=fixed[MOON,'G']
    if not q or not z or q['seeds']<200 or min(q['G'],q['S'])<80 or z['expected']<40:
        say('MAIN OPEN support'); return
    a=above(z['T'],.50,.35) and above(z['V'],.50,.35); b=above(q['loss'],.50,.35)
    v=all(above(1-xx,.8,.65) for xx in (z['T'],z['V'],q['loss']))
    result='SUPPORTED pointer-driven re-entry' if a and b else 'PARTIAL' if a or b else 'VOCABULARY-SUFFICIENT' if v else 'MIXED/UNRESOLVED'
    say('survival',above(q['surv'],.60,.50),'A',a,'B',b,'vocabulary sufficient',v,'ending V loss material',above(z['end'],.20,.10))
    say('VERDICT',result)
    spec='OPEN' if q['discord']<10 else 'PASS' if above(q['specific'],.05,0) and q['p']<.05 else 'MISS'
    say('C specificity',spec,'D other',q['other'],'moonreturn',q['moonreturn'],'refrain',q['refrain'])
    ctr=[x for x in panel[1:] if x in close and enough(x)]
    if len(ctr)<2: say('Stronger than matched lines OPEN: supported close controls',len(ctr),'required 2')
    else:
        dx=z['T']-sum(fixed[x,'G']['T'] for x in ctr)/len(ctr); dy=q['loss']-sum(free[x]['loss'] for x in ctr)/len(ctr)
        say('matched excess T loss',ctr,'fixed',ci(dx),'free',ci(dy),'passes',above(dx,.1,0) and above(dy,.1,0))

def main():
    t0=time.monotonic(); cal,rank,panel,close,stock,gated,extra=read_inputs(); m=g.load(threads=1)
    grouped,loc,exp=fixed_data(m,cal,rank,panel,stock,gated,extra)
    say('S=stock G=pair gate V=no copy D=remove target-event copies under G at each step (X,Y,any separator). R randomized opening only. a,b,c = start,complete,terminate. Data=D at a=T; Vatc=V at c etc. Switched hazards keep other steps at G.')
    fixed={(xy,a):fixed_table(xy,a,grouped[a,xy]) for xy in panel for a in 'GS'}
    summarize_matching(grouped,loc,exp)
    with open('free.tsv','w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n'); w.writerow(['xy','seed','arm','exposed_G',*outcomes('~',MOON)[0]])
        free={xy:free_table(xy,stock,gated,extra,w) for xy in panel}
    say('free.tsv SHA256',sha('free.tsv'),'all moon seeds, controls for exposed or positive rows; all texts in eval.jsonl + extra.jsonl')
    verdict(panel,close,free,fixed)
    say('weights after',sha(g.WF)); assert sha(g.WF)==g.EXPECTED
    say('END PASS integrity, elapsed analysis s',round(time.monotonic()-t0,2))
if __name__=='__main__':
    with open('output.txt','w') as log: main()
    print('Analysis finished',sha('output.txt'))
