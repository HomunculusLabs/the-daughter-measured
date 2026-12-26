"""D95-v counting pass. Run dpy audit.py after replay.py. Uses token-level summaries,
not model code or the other worker's logic. D95 output is used only for comparison.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib,re
from collections import Counter
import torch as t
t.set_num_threads(1)
orig=Path('../20261225-burn-D95')
raw=(orig/'output.txt').read_text().splitlines()
pre=(orig/'PREREG.md').read_text()
first=Path('output.txt').read_text().partition('REPLAY COMPLETE\n')[0]
assert 'REPLAY COMPLETE\n' in Path('output.txt').read_text()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha('measurements.pt') in first and sha(orig/'output.txt') in first
s=t.load('measurements.pt',weights_only=True,map_location='cpu')
r=s['test']; train=s['fit']; vocab=s['vocab']; K=len(vocab)
x=r['x'];y=r['y']; N,T=x.shape
assert (N,T,K)==(2048,80,384) and train['x'].shape==(1536,80)
report=[];miss=[];matched=0
def add(*args):report.append(' '.join(map(str,args)))
def pct(x):return f'{float(x)*100:.2f}%'
def rate(a,where):return a[where].double().mean().item()
def check(prefix,*fields):
    global matched
    found=[s for s in raw if s.startswith(prefix)]
    assert len(found)==1,(prefix,found)
    line=found[0][len(prefix):]
    for value in fields:
        v=str(value)
        if v not in line:
            miss.append((prefix,v,line));return
        line=line.split(v,1)[1];matched+=1

def sources():
    for path in [orig/'PREREG.md',orig/'analyze.py',orig/'poem.txt',Path('../../tools/common.py'),Path('~/Projects/daughter-eim1/daughter.py'),Path('~/Projects/daughter-eim1/weights/daughter-eim1/config.json')]:
        assert any(sha(path) in row for row in raw) and sha(path) in first
    chrono=['PREREG.md','analyze.py','output.txt','index_line.txt','brief.md']
    ts=[(orig/p).stat().st_mtime_ns for p in chrono]
    assert ts==sorted(ts)
    add('Chronology consistent (mtime, ns)',*zip(chrono,ts))
    assert all('FAIL ' not in ln and not re.search(r'\b(nan|inf)\b',ln,re.I) for ln in raw)
    assert raw[-1].startswith('D95 COMPLETE')
    for ln in first.splitlines():
        if ln.startswith('Validation '):
            _,tr,st,*tail=ln.split()
            vals=tail[:7]; best=tail[-1]
            assert min(range(7),key=lambda j:float(vals[j]))==int(best)
            check(tr+' stage='+st[-1]+' ',*vals,'selected '+best)
    add('Checked input hashes, chronology and validation minima including epoch 0')
sources()
# Class definitions taken from prereg and D47, not inferred from D95's data rows.
old=Path('../20261224-wave6-D47/output.txt').read_text()
sets={'stanza':'~','stop':'。','marks':'，？！\n ','person':re.search(r'persons \(4\): (\S+);',old)[1],
      'image':re.search(r'images \(51\): (\S+)',old)[1],'particle':'的了嗎呀呢啊吧啦嘛兮','verb':'愛疼唱喚叫喊呼聽見記忘想念問說答來去歸'}
assert set(sets['image'])==set(re.search(r'images `([^`]+)`',pre)[1])
assert sets['person']=='我你妳君' and all(sets[k] in pre for k in ['person','verb','particle'])
labels={vocab.index(c):k for k,spec in sets.items() for c in spec}
assert len(labels)==sum(map(len,sets.values()))
sets['other']=''.join(c for j,c in enumerate(vocab) if j not in labels and j!=1)
for k,cs in sets.items():add('class',k,len(cs),cs.replace('\n','⏎').replace(' ','␠'))
def groups(w):
    masks={k:t.tensor([c in letters for c in vocab])[w] for k,letters in sets.items()}
    assert t.stack(list(masks.values())).sum(0).eq(1).all()
    return masks
univ=t.ones_like(x,dtype=t.bool)
override=r['M1']!=r['V1']
late=t.arange(1,T+1).expand_as(x)>=8
cls={a:groups(r[a+'1']) for a in 'VM'}
cls['x']=groups(x);cls['y']=groups(y)

def baseline(src,track):
    truth=src[track] if track in src else src[track+'1']
    table=t.zeros(K,K,dtype=t.int64)
    table.index_put_((src['x'].flatten(),truth.flatten()),t.ones(truth.numel(),dtype=t.int64),accumulate=True)
    answer=table.max(dim=1).indices
    answer[table.sum(1)==0]=table.sum(0).argmax()
    return answer[x]

def chance(pred,truth):
    # Exact finite-population expectation via one current-symbol x prediction
    # contingency table per position band, with donors NOT selected on outcome.
    exp=t.empty_like(x,dtype=t.double)
    for j in range(0,T,10):
        sl=(slice(None),slice(j,j+10))
        cues=x[sl].flatten(); guesses=pred[sl].flatten()
        counts=t.zeros(K,K,dtype=t.double)
        counts.index_put_((cues,guesses),t.ones_like(cues,dtype=t.double),accumulate=True)
        prob=counts/counts.sum(1,keepdim=True).clamp_min(1)
        exp[sl]=prob[x[sl],truth[sl]]
    return exp

book={}; controls={}
def summaries():
    for tr in 'VM':
        z=r[tr+'1']; strong=r[tr+'1strong']
        simple=baseline(train,tr);ceil=baseline(r,tr)
        controls[tr]={'bias':z==s['bias_pick'],'lookup':z==simple,'ceiling':z==ceil}
        assert (ceil==z).sum()>=(simple==z).sum()
        scopes={'all':univ,'inputs>=8':late,'strong':strong,'override':override,'same':~override}
        for k,w in scopes.items():
            f=[pct(rate(u,w)) for u in controls[tr].values()]
            check('CONTROLS '+tr+' '+k+' ','n='+str(int(w.sum())),*f)
            add(tr,k,'bias / fit lookup / full test lookup',*f)
        for kind in 'rt':
            key=tr+kind
            eh=r[key+'E']==z; ah=r[key+'0']==z
            # Bits 2 and 1 = matching at E and L0. Label 2 is the reversal.
            pair=2*eh.long()+ah.long()
            stage=t.tensor([2,1,2,0])[pair]
            assert t.equal(stage<=1,ah) and (stage==2).sum()==((pair==0).sum()+(pair==2).sum())
            pieces=[stage==j for j in range(3)]
            expected=chance(r[key+'0'],z)
            book[key]=dict(E=pieces[0],new=pieces[1],last=pieces[2],returned=pair==2,firstever=pair==0,hit=ah,sh=expected)
            slices={**scopes,**{'by-'+tr+'1 '+k:v for k,v in cls[tr].items()},**{'by-input '+k:v for k,v in cls['x'].items()}}
            if kind=='t':
                for label,sub in [('strong',strong),('inputs>=8',late)]:
                    slices.update({'by-'+tr+'1-'+label+' '+k:v&sub for k,v in cls[tr].items()})
            for label,w in slices.items():
                n=int(w.sum()); bins=t.bincount(pair[w],minlength=4).tolist()
                assert n==sum(bins)
                rates=[pct(v/n) for v in [bins[3],bins[1],bins[0]+bins[2],bins[3]+bins[2],bins[3]+bins[1],bins[2]]]
                med='E' if 2*bins[3]>=n else ('L0' if 2*(bins[3]+bins[1])>=n else 'L1')
                kl=[f'{rate(r[key+d+"kl"],w):.5f}' for d in 'E0']
                sh=pct(rate(expected,w))
                check(key+' '+label+' ',f'n={n}',f'majority={med}','stable='+' '.join(rates[:3]),'Ehit='+rates[3],'L0hit='+rates[4],'return='+rates[5],'KLE='+kl[0],'KL0='+kl[1],'shuffle0='+sh)
                if label in scopes or label.startswith('by-'+tr+'1 '):
                    add(key,label,'n',n,'stable E/new-L0/late-L1',*rates[:3],'at-E/by-L0/returns',*rates[3:],'first-ever-L1',pct(bins[0]/n),'[miss both, new at L0, return, stable E]',bins,'KL',*kl,'shuffle',sh)
            assert (pair==2).any()
            if tr=='V':
                assert eh.sum()<=controls[tr]['ceiling'].sum()
                cue_pairs=t.unique(x*K+r[key+'E'])
                assert cue_pairs.numel()==t.unique(x).numel(), 'V E must be a deterministic function of the input symbol'
    for name,w in {'all':univ,'inputs>=8':late,'strong':r['M1strong'],**cls['M']}.items():
        ov=override&w
        f=[pct(rate(r[k]==r['M1'],ov)) for k in ['MrE','Mr0','MtE','Mt0']]
        frac=pct(rate(override,w)); sh=pct(rate(book['Mt']['sh'],ov))
        check('overrides '+name+' ',f'n={int(ov.sum())}/{int(w.sum())}',frac,*f,'Mt0-shuffle='+sh)
        add('override',name,int(ov.sum()),'of',int(w.sum()),frac,'raw and tuned E/L0 hits',*f,'expected tuned L0 under shuffle',sh)
    for name,w in {'all':univ,'inputs>=8':late,'strong':r['M1strong'],'override':override,**cls['M']}.items():
        for style in 'rt':
            hits=[r['V'+path]==r['M1'] for path in (style+'E',style+'0','1')]
            e,a,b=hits
            vals=[pct(rate(vec,w)) for vec in [e&a&b,~e&a&b,~a&b,~b,*hits]]
            check('V'+style+'->M1 '+name+' ',f'n={int(w.sum())}',*vals)
            if name=='all':add('Local V'+style+' vs M1, E/L0/L1 agreement',*vals[4:])
    for label,where in {'all':univ,**cls['y']}.items():
        fields=[]
        for tr in 'VM':
            for option in ['rE','r0','tE','t0','1']:
                k=tr+option
                fields.append(f'{k}={pct(rate(r[k]==y,where))}/{rate(r[k+"nll"],where):.4f}')
        check('sample '+label+' ',f'n={int(where.sum())}',*fields)
        add('Draws',label,int(where.sum()),'sample hit / NLL nats at 0.85',*fields)
summaries()

def spelling_rows():
    for name,truth in [('M',r['M1']),('V',r['V1'])]:
        for style in ['r','t']:
            if name=='V' and style=='r':continue
            # Use compact per-ID reductions; every detail row has independently counted denominators.
            tr=name+style
            for stage in ['E','new','last']:
                hist[tr+stage]=t.bincount(truth[book[tr][stage]],minlength=K).tolist()
    hist['ov']=t.bincount(r['M1'][override],minlength=K).tolist()
    ct=[t.bincount(a.flatten(),minlength=K).tolist() for a in [r['M1'],r['V1'],y]]
    total=0
    for j,c in enumerate(vocab):
        nm,nv,ns=[vec[j] for vec in ct]
        if not (nm or nv):continue
        total+=1
        tag=labels.get(j,'other'); rep=c.replace('\n','⏎').replace(' ','␠')
        f=[str(nm),str(nv),str(ns)]
        f += ([pct(hist['ov'][j]/nm)]+[pct(hist[style+bin][j]/nm) for style in ['Mr','Mt'] for bin in ['E','new','last']]) if nm else ['NA']
        f += [pct(hist['Vt'+bin][j]/nv) for bin in ['E','new','last']] if nv else ['NA']
        check(f'{j} {rep} {tag} ',' '.join(f))
        if tag=='marks':add('Mark M1/V1/draw counts, override, Mr, Mt, Vt',j,rep,*f)
    add('Spellings checked (any final wins)',total)
hist={};spelling_rows()

# Direct draw-index gather on poem totals, paired by construction. Percentiles via
# sorted linear interpolation, not a bootstrap weights matrix or torch.quantile.
idx=t.randint(N,(1000,N),generator=t.Generator().manual_seed(95002))
add('Paired whole-poem 1000 draws, seed 95002; 95% central percentile limits, maps/shuffle fixed')
def resample(totals):return t.cat((totals.sum().reshape(1),totals[idx].sum(1)))
def dist(q,mask=univ):
    denom=resample(mask.sum(1).double())
    assert denom.min()>0
    return resample(q.double().masked_fill(~mask,0).sum(1))/denom

def ci(a):
    vals=sorted(a[1:].tolist())
    def quant(u):
        j,frac=divmod(u*(len(vals)-1),1)
        return (1-frac)*vals[int(j)]+frac*vals[int(j)+1]
    return a[0].item(),quant(.025),quant(.975)

def triple(a,unit):
    fmt={'pct':pct,'pp':lambda x:f'{100*x:+.2f}','nats':lambda x:f'{x:.5f}'}[unit]
    mid,low,high=map(fmt,ci(a))
    return f'{mid}{" pp" if unit=="pp" else ""} [{low}, {high}]'

def bet(name,q,bar,unit,*masks):
    sizes=[(int(w.sum()),int((w.sum(1)>0).sum())) for w in masks]
    enough=all(n>=500 and np>=100 for n,np in sizes)
    win=enough and ci(q)[1]>=bar
    summary=triple(q,unit)
    add(name,summary,'bar',100*bar,unit,'steps/poems',sizes,'power',enough,'pass',win)
    check(name+' ',summary,f'lower>= {bar*100:.2f} {unit}',f'steps/poems={sizes}',f'power={enough}',f'PASS={win}')
    return win

def extra(name,q,unit='pct'):
    s=triple(q,unit);add(name,s);check('estimate '+name+' ',s)

vt=book['Vt'];mt=book['Mt'];mr=book['Mr']
lookup=dist(controls['V']['lookup']);extra('V lookup',lookup)
strong=r['M1strong'];change=dist(mt['hit'],override);null=dist(mt['sh'],override)
extra('Mt0 shuffle on override',null)
def gap(tr,mask):return dist(book[tr+'t']['E'],mask&cls[tr]['person'])-dist(book[tr+'t']['E'],mask&cls[tr]['stop'])
rawkl=dist(r['Mr0kl']);tunedkl=dist(r['Mt0kl']);rawhit=dist(mr['hit']);tunedhit=dist(mt['hit'])
for name,vec in [('Mr0 hit',rawhit),('Mt0 hit',tunedhit),('Mr0 KL',rawkl),('Mt0 KL',tunedkl)]:extra(name,vec,'nats' if name.endswith('KL') else 'pct')
results=[all([bet('H1a',dist(vt['hit']),.75,'pct',univ),bet('H1b',dist(vt['hit'])-lookup,.08,'pp',univ)]),
         all([bet('H2a',dist(override),.15,'pct',univ),bet('H2b',change,.50,'pct',override),bet('H2c',change-null,.10,'pp',override)]),
         bet('H3',gap('M',univ),.10,'pp',cls['M']['person'],cls['M']['stop']),
         all([bet('H4a',tunedhit-rawhit,.05,'pp',univ),bet('H4b',1-tunedkl/rawkl,.20,'pct',univ)])]
verdict='SUPPORTED' if all(results) else 'PARTIALLY SUPPORTED' if any(results) else 'REFUTED'
add('VERDICT',verdict,f'{sum(results)}/4','H1 H2 H3 H4',results)
check('VERDICT ',verdict,f'{sum(results)}/4',str(results))
for tr in 'VM':
    for k,w in {'all':univ,**cls[tr]}.items():
        extra(tr+'t E-stable '+k,dist(book[tr+'t']['E'],w))
        extra(tr+'t by-L0 '+k,dist(book[tr+'t']['hit'],w))
    for key,w in [('strong',r[tr+'1strong']),('inputs>=8',late)]:
        extra(tr+'t E person-stop '+key,gap(tr,w),'pp')
        if tr=='V':extra('Vt0 minus lookup '+key,dist(vt['hit'],w)-dist(controls[tr]['lookup'],w),'pp')
        else:
            extra('override '+key,dist(override,w))
            extra('Mt0 minus shuffle on override '+key,dist(mt['hit'],override&w)-dist(mt['sh'],override&w),'pp')
            extra('Mt0 minus Mr0 '+key,dist(mt['hit'],w)-dist(mr['hit'],w),'pp')
            extra('M0 relative KL reduction '+key,1-dist(r['Mt0kl'],w)/dist(r['Mr0kl'],w))

# Challenge the controls. A favourable test-fitted V cue cannot reach either H1 bar.
# A shuffle's expectation over M overrides is also checked by explicit donor counts.
add('Adversarial power checks (verifier only):')
add('V best last-char test rule vs H1a, H1b',triple(dist(controls['V']['ceiling']),'pct'),triple(dist(controls['V']['ceiling'])-lookup,'pp'))
add('V same-cue shuffle vs H1a, H1b',triple(dist(vt['sh']),'pct'),triple(dist(vt['sh'])-lookup,'pp'))
add('M fit last-char vs H2b',triple(dist(controls['M']['lookup'],override),'pct'))
donors=Counter();counts=Counter();hits=0.;num=0
for j,(a,b) in enumerate(zip(x.flatten().tolist(),r['Mt0'].flatten().tolist())):
    band=(j%T)//10;counts[a,band]+=1;donors[a,band,b]+=1
for j,(a,b,c) in enumerate(zip(x.flatten().tolist(),r['M1'].flatten().tolist(),override.flatten().tolist())):
    if c:
        band=(j%T)//10;num+=1;hits+=donors[a,band,b]/counts[a,band]
assert abs(hits/num-null[0].item())<1e-10
add('M override shuffle, all donors independently counted',num,pct(hits/num))
add('Challenge to first-agreement language: tuned M')
for k in ['last','returned','firstever']:
    add(k,int(mt[k].sum()),'of',x.numel(),pct(rate(mt[k],univ)))
assert t.equal(mt['last'],mt['returned']|mt['firstever']) and not (mt['returned']&mt['firstever']).any()
add('Comparisons to original output, ordered field groups matched',matched,'unmatched rows',len(miss))
for row in miss:add('MISMATCH',*row)
add('Counting pass code SHA256',sha(__file__))
Path('output.txt').write_text(first+'REPLAY COMPLETE\n'+'\n'.join(report)+'\n')
print('\n'.join(line for line in report if line.startswith(('H','VERDICT','Comparisons','MISMATCH','last ','returned ','firstever ','V best','M fit'))))
