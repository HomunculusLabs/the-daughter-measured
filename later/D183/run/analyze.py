"""D183. dpy analyze.py after answers.lock. All tables rebuilt from individual sealed predictions."""
import sys,math,io,csv,contextlib,os,statistics
sys.dont_write_bytecode=True
from design import *
from seal import direct,parse
from features import contrast,score,short
from power import planning
import torch
torch.set_num_threads(1)
assert os.nice(0)>=15 and P.cwd()==P(__file__).resolve().parent

def test(k,n):
    return min(1.,(2*sum(math.comb(n,h) for h in range(min(k,n-k)+1)))/(1<<n))

def holm(p):
    adj={}; last=0
    for i,k in enumerate(sorted(p,key=p.get)):
        last=max(last,min(1.,(len(p)-i)*p[k])); adj[k]=last
    return adj

def rate(a):
    n=len(a); k=sum(a)
    if not n:return '0/0 undefined'
    p=k/n; z=1.95996398454; den=1+z*z/n
    c=(p+z*z/(2*n))/den; w=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return f'{k}/{n} = {100*p:.2f}% [{100*(c-w):.2f}, {100*(c+w):.2f}]'

def paired(d):
    x=torch.tensor(d,dtype=torch.float64)
    g=torch.Generator().manual_seed(183)
    a=torch.cat([x[torch.randint(len(x),(500,len(x)),generator=g)].mean(1) for _ in range(20)]).sort().values
    return f'{100*x.mean():+.2f} pp [{100*a[250]:+.2f}, {100*a[9749]:+.2f}]'

def comparisons(a,keys):
    ds={k:[x-y for x,y in zip(a[k[0]],a[k[1]],strict=True)] for k in keys}
    p={k:test(d.count(1),d.count(1)+d.count(-1)) for k,d in ds.items()}; adj=holm(p); verdict={}
    for k,d in ds.items():
        x,y=d.count(1),d.count(-1); verdict[k]=('positive' if x>y else 'inverse') if adj[k]<.05 else 'unresolved'
        print(f'{k[0]} minus {k[1]}: first-only {x}, second-only {y}, discordant {x+y}; {paired(d)} raw p={p[k]:.8g} Holm p={adj[k]:.8g} {verdict[k]}')
    return verdict

def prior(model):
    f=D111/'joined.tsv'; assert sha(f)=='6a09c8973389a55fe06b78e0d0aab62b0ffe7ff90f783288d3afdab07628f3a4'
    with f.open() as r: v=[x for x in csv.DictReader(r,delimiter='\t') if x['fmt']=='V']
    old=[int(t['guess']==t['cut_side']) for t in v]; assert len(v)==192 and sum(old)==112 and sum(x['basis']=='s' for x in v)==166
    print('Historical D111 V only (not fresh). Correct',rate(old),'reported fresh start/topic shifts',sum(x['basis']=='s' for x in v),'not used as causal evidence; D111-v corrected brief. joined.tsv',sha(f))
    for code in 'BSEF':
        dec=[]; agree=[]; hits=[]
        for w,h in zip(v,old):
            a,b=w['cuttext'],w['ontext']; d=first(a,b)
            assert len(a)==len(b)==73 and d<=40
            if code=='B': s=short(a)-short(b)
            else: s=score(a,b,d,code,model)  # E & S invariant to anonymizing Han
            r=int(s>0 or s==0 and w['cut_side']=='A'); hits.append(r); agree.append(int(r==h))
            if s: dec.append(int(r==h))
        print('  D111',code,'correct',rate(hits),'agreement with old guesses',rate(agree),'non-tie agreement',rate(dec))

def audit():
    assert sha('PREREG.md')==PRE and sha(WEIGHT)==WH
    print('D183 / EIM-1 / D34 / D111 / runner-astra')
    print('Hard rule 11: no additional agent permission. 3 isolated non-agent statistical sessions; 1 direct worker sheet, not 3 Astra sessions.')
    print(P('calibration.txt').read_text().strip()); print(P('generation.txt').read_text().strip())
    t0,t1,t2=[check(f) for f in ('freeze.lock','generation.lock','answers.lock')]; assert t0<t1<t2
    for nm in ['freeze.lock','generation.lock','answers.lock']:
        print(nm,sha(nm),check(nm))
    print('feature specification',sha('features.py'),'calibration',sha('calibration.json'))
    for k in '123':
        a=read(f'cpu{k}/reader.lock'); assert t1<a['start']<a['end']<t2
        for p,h in a['files'].items(): assert sha(p)==h
        print('  process',k,a['pid'],a['start'],a['end'],sha(f'cpu{k}/responses.txt'))
    records,v=ledger(); paper=schedule(v,int(P('entropy.txt').read_text(),16))
    for nm,text in material(paper).items(): assert P(nm).read_bytes()==text.encode(),nm
    print('Assignment reconstructed exactly; first difference d is supplied in all 3 formats, 1-based, including punctuation and /.')
    for group in ['123','abc']:
        sheets=[{s:(c,f) for s,c,f,*_ in paper[k]} for k in group]
        assert all(len(sheet)==len(paper[group[0]]) for sheet in sheets)
        counts=Counter(tuple(p[s] for p in sheets) for s in sheets[0]); n=len(sheets[0])
        assert len(counts)==48 and set(counts.values())=={n//48}
        assert all(set(f for c,f in row)==set(FMT) for row in counts)
        print(group,n,'unique seeds per sheet; 6 format permutations x 8 side triples x',n//48,'each; each sheet',n//3,'per format',n//6,'per CUT side/format')
    print('Reconstructed pages: every Han hidden in S; E is bijective within each pair and mark-preserving, d exact; F full. No seed repeated within a sheet.')
    return records,v,paper,read('calibration.json')

def unblind(records,v,paper,model):
    preds={s:{} for s in v}; audit_ct=0
    for k in '123':
        for j,((s,c,f,d,x,y),(g,u)) in enumerate(zip(paper[k],parse(k),strict=True),1):
            assert u==score(x,y,d,f,model) and score(y,x,d,f,model)==-u
            orig=v[s][:2] if c=='B' else v[s][:2][::-1]
            assert contrast(x,y,d,f,model['lex'])==contrast(*orig,d,f,model['lex'])
            assert contrast(x,y,d,'S',None)==contrast(skeleton(x),skeleton(y),d,'S',None)
            if f=='E':
                # independent canonical labelling by order of first appearance
                code={z:chr(0xe000+i) for i,z in enumerate(dict.fromkeys(x+y)) if z not in SIG}
                q,r=(t.translate(str.maketrans(code)) for t in (x,y))
                assert score(q,r,d,f,model)==u
            audit_ct+=1; assert f not in preds[s]
            preds[s][f]=dict(session=k,row=j,side=c,pick=g,hit=int(g==c),margin=u if c=='A' else -u)
    print('antisymmetry and no-hidden-Han checks',f'{audit_ct}/{len(v)*3}','E relabelings invariant',len(v))
    eyes={}
    for i,((s,c,f,d,x,y),g) in enumerate(zip(paper['a'],direct(),strict=True),1):
        b=short(x)-short(y); assert s not in eyes
        eyes[s]=dict(eye_row=i,eye_side=c,eye_fmt=f,eye_pick=g,eye_hit=int(c==g),eye_B=int(c==('A' if b>=0 else 'B')),eye_B_non_tie=int(b!=0))
    table=[]
    for s,ok,rawon,rawcut in records:
        if not ok: continue
        on,cut,d=v[s]; z=preds[s]; assert set(z)==set(FMT)
        p=first(rawon,rawcut)-1; a,b=rawon[p],rawcut[p]
        split='cut_tilde' if b=='~' else 'on_tilde' if a=='~' else 'neither'
        sx,sy=skeleton(on),skeleton(cut); c=z['S']['side']
        # lag evidence: sign or Han matches to the other string one glyph later
        def lag(t,u,sign):
            return sum(x==y and (x in SIG)==sign for x,y in zip(t[d-1:],u[d:]))
        row=dict(seed=s,d=d,raw_split=split,prior_stop=int(rawon[p-1]=='。'),same_S=int(sx==sy),
                 hidden_d=int(sx[d-1]==sy[d-1]),short_on=short(on),short_cut=short(cut),
                 lag_sign=lag(cut,on,True)-lag(on,cut,True),lag_word=lag(cut,on,False)-lag(on,cut,False))
        for f in FMT:
            for key,val in z[f].items(): row[f+'_'+key]=val
        q=short(sy)-short(sx); assert q==short(cut)-short(on)
        assert q==sum(1<=len(t)<=5 for t in re.split('[。，？！/]',cut)[:-1])-sum(1<=len(t)<=5 for t in re.split('[。，？！/]',on)[:-1])
        row['B_hit']=int(q>0 or q==0 and c=='A'); row['B_margin']=q
        xx=score(sy,sx,d,'X',model); row['X_hit']=int(xx>0 or xx==0 and c=='A'); row['X_margin']=xx
        table.append(row)
    table.sort(key=lambda x:x['seed']); assert len(table)==N
    buf=io.StringIO(); w=csv.DictWriter(buf,fieldnames=list(table[0])+list(next(iter(eyes.values()))),delimiter='\t',lineterminator='\n');w.writeheader()
    for r in table:
        r.update(eyes.get(r['seed'],{})); w.writerow(r)
    save('joined.tsv',buf.getvalue()); print('fresh joined.tsv',sha('joined.tsv'))
    return table

def analyze(t):
    a={k:[r[k+'_hit'] for r in t] for k in 'SEFBX'}
    print('\nForced identification by seed: 95% Wilson; 2-sided exact fair-coin p, Holm family S E F. Constant A control.')
    ps={k:test(sum(a[k]),N) for k in FMT}; adj=holm(ps)
    for k in 'SEFBX':
        ties=sum(r[k+'_margin']==0 for r in t); half=sum(.5 if r[k+'_margin']==0 else r[k+'_hit'] for r in t)
        print(k,rate(a[k]),'ties',ties,f'tie-half {half:g}/{N} = {half/N:.2%}',f'p={ps[k]:.8g} Holm p={adj[k]:.8g}' if k in ps else 'nominal p=%.8g'%test(sum(a[k]),N))
        if k in FMT:
            left=[r for r in t if r[k+'_side']=='A']; right=[r for r in t if r[k+'_side']=='B']
            assert len(left)==len(right)==N//2
            print('  always A',len(left),'/',N,f'= {len(left)/N:.2%}','hits CUT-left / CUT-right',sum(r[k+'_hit'] for r in left),sum(r[k+'_hit'] for r in right),'A guesses',sum(r[k+'_pick']=='A' for r in t))
            print('  by session',[(s,sum(r[k+'_hit'] for r in t if r[k+'_session']==s)) for s in '123'],'out of',N//3)
    print('B benchmark: more 1–5 Han runs ending in 。 ， ？ ！ / (ties A on S). Across ON and CUT totals',sum(r['short_on'] for r in t),sum(r['short_cut'] for r in t))
    nt=[r for r in t if r['B_margin']]; print('B non-ties',rate([r['B_hit'] for r in nt]))
    for k in FMT:
        print(k,'agreement with B when B decides',rate([int(r[k+'_hit']==r['B_hit']) for r in nt]))
    print('\nPrimary format changes: exact 2-sided McNemar, Holm within three, paired seed percentile 95% bootstrap 10000 draws generator 183 sorted indices 250 and 9749')
    v=comparisons(a,['ES','FE','FS']); print('Increment verdict:',{(1,1):'BOTH',(1,0):'E ONLY',(0,1):'F ONLY',(0,0):'NEITHER'}[v['ES']=='positive',v['FE']=='positive'])
    print('Secondary versus count rule: separate Holm family'); comparisons(a,['SB','EB','FB'])
    print('\nDescriptive checks (X is S without explicit shifted matches). S-X',paired([x-y for x,y in zip(a['S'],a['X'])]))
    print('d min/max',min(r['d'] for r in t),max(r['d'] for r in t),'d hidden by S',sum(r['hidden_d'] for r in t),'S identical pairs',sum(r['same_S'] for r in t),'first raw difference follows 。',sum(r['prior_stop'] for r in t))
    print('stratum | n / all, share; hits S E F X B; mean lag+1 matches CUT minus ON, signs and words; E-S, F-E')
    for label,ss in [('all',t),('S identical',[r for r in t if r['same_S']]),('d hidden',[r for r in t if r['hidden_d']]),('d retained',[r for r in t if not r['hidden_d']])]+[(q,[r for r in t if r['raw_split']==q]) for q in ['cut_tilde','on_tilde','neither']]:
        if not ss: print(label,0); continue
        n=len(ss); k=[sum(r[f+'_hit'] for r in ss) for f in 'SEFXB']
        print(label,f'{n}/{N} = {n/N:.2%}',*k,'lag',*(f"{statistics.mean(r['lag_'+q] for r in ss):+.4f}" for q in ['sign','word']),f"{100*(k[1]-k[0])/n:+.2f} pp {100*(k[2]-k[1])/n:+.2f} pp")
    print('Direct informed supplementary Astra sheet: one label-blind worker, 192 distinct seeds, no crossed Astra comparison, descriptive only.')
    for f in ['all',*FMT]:
        ss=[r for r in t if 'eye_hit' in r and (f=='all' or r['eye_fmt']==f)]; n=len(ss)
        def fits(r): return r[r['eye_fmt']+'_hit']
        direct_hits=[r['eye_hit'] for r in ss]; bs=[r['eye_B'] for r in ss]; paired_cpu=[fits(r) for r in ss]
        print(f,'direct',rate(direct_hits),'picked A',sum(r['eye_pick']=='A' for r in ss),'B matched side',sum(bs),'decoder',sum(paired_cpu),'agree B non-ties',rate([int(r['eye_B']==r['eye_hit']) for r in ss if r['eye_B_non_tie']]),'agree decoder',sum(x==y for x,y in zip(direct_hits,paired_cpu)),'of',n)
    print('No attribution from self-reported codes. No direct-reader inference from statistical sessions.')

if __name__=='__main__':
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf):
        args=audit(); table=unblind(*args); planning(); prior(args[-1]); analyze(table)
        assert sha(WEIGHT)==WH
        from appendix import REGCODE,REGOUT,appendix
        assert sha('registered/analyze.py')==REGCODE and sha('registered/output.txt')==REGOUT
        print('analysis sha256',REGCODE,'weight SHA256 final unchanged',sha(WEIGHT))
        assert buf.getvalue().encode()==P('registered/output.txt').read_bytes()
        appendix(*args,table,paired)
    target=P('output.txt')
    if target.exists() and sha(target)==REGOUT:
        with target.open('ab') as out: out.write(buf.getvalue().encode()[P('registered/output.txt').stat().st_size:])
    save('output.txt',buf.getvalue()); print(buf.getvalue().split('POST HOC |')[-1],end='')
