"""Run after replay.py with the campaign dpy. Independent statistics on stock rescores.
Outputs: local output.txt (append), numeric_map.tsv.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import csv, re, hashlib, statistics, math, traceback
from datetime import datetime
import torch
torch.set_num_threads(1)
R=Path('../20261225-burn-D39-repl')
O=Path('../20261224-wave5-D39')
assert Path.cwd().name=='20261225-burn-D39-repl-v'
assert 'REPLAY PASS' in Path('output.txt').read_text()
LOG=(R/'output.txt').read_text(); lines=LOG.splitlines()
old=(O/'output.txt').read_text().splitlines()
F=open('output.txt','a',buffering=1)
def say(*a): print(*a,file=F,flush=True); print(*a,flush=True)
def ck(ok,*explain):
    if not ok: raise AssertionError(explain)
def line(n): return lines[n-1]
def study(n,*pieces):
    ck(all(s in line(n) for s in pieces),n,pieces,line(n))
    say('source result',n,'verified:',line(n))

def numeric():
    # Map each literal in the study brief to its relevant output line(s), not a free grep.
    refs={2:[1],4:[1],8:[1,85,87,123,127,142,156],10:[87],12:[15,17,18,19,36,37,44,47,48,49,71],14:[85,87],16:[15,85,87],18:[27,123],19:[28,124],20:[29,125],21:[30,126],23:[1,96,106,107,114,118,119,120,129,130,131],25:[74,76,80,81,82],27:[111,159,160,162,164],29:[168,169,170,172],31:[177,207,208,209,210,211],33:[92,215],37:[137],39:[87,111,112,177,199,200]}
    index=[1,71,87,123,124,125,177,208,209,211]
    text=(R/'brief.md').read_text(); hdr='---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# '
    ck(text.startswith(hdr) and all(('\n## '+part+'\n') in text for part in ['Verified','What it means','Open questions']),'sections')
    ck(len((R/'index_line.txt').read_text().splitlines())==1,'index length')
    pat=r'[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?'
    count=0
    with open('numeric_map.tsv','w') as fh:
        print('file','line','literal','study_output_lines',sep='\t',file=fh)
        for fn in ['brief.md','index_line.txt']:
            total=0
            for i,t in enumerate((R/fn).read_text().splitlines(),1):
                numbers=re.findall(pat,t)
                if not numbers: continue
                records=[]
                for val in numbers:
                    sources=refs[i] if fn=='brief.md' else index
                    hits=[str(n) for n in sources if val in line(n)]
                    ck(bool(hits),'unreceipted',fn,i,val,t)
                    print(fn,i,val,','.join(hits),sep='\t',file=fh)
                    records.append(val); total+=1
                say(fn,'line',i,'numeric mentions:',*records)
            say(fn,'receipted numbers',total); count+=total
    say('total numeric mentions (including identifiers and repeated values)',count)
    for n in [1,6,7,15,17,18,19,26,71,85,87,89,96,156,159,177,215,217]: study(n)
    logs=[line(j) for j in range(90,95)]
    gaps=[float(t.split('|ΔlnP| ')[1].split()[0]) for t in logs]
    ck(max(gaps)==9.77e-15 and all(t.endswith('positions 240') for t in logs),'reported checked discrepancy')
    say('fresh reader validation, largest checked lnP discrepancy (log; first 3 poems × 80 positions per model, not a bound over all fresh draws)',max(gaps))
    for j in (14,16,86,88,176): ck('stock generate exact 2/2' in line(j),j)
    for j in [*range(20,25),*range(90,95),*range(178,183)]:
        ck(float(line(j).split('|ΔlnP| ')[1].split()[0])<1e-9 and line(j).endswith('positions 240'),j)
    ck('PHASE 1 ANCHOR PASS' in line(72) and 'VERDICT REPLICATED' in line(217),'decision')

def data(name):
    with open(name+'.tsv') as f: rows=list(csv.DictReader(f,delimiter='\t'))
    return {k:torch.tensor([float(r[k]) for r in rows],dtype=torch.float64) for k in rows[0]}

def points(x,first):
    sums={k:float(v.sum()) for k,v in x.items()}; n=len(x['seed']); size=80*n
    ck(sum(sums[k] for k in ['D','C','S','none','tie'])==size,'partition')
    for i,k in enumerate(('D','C','S','none','tie')):
        pct=100*sums[k]/size; study(first+1+i,f'{k} {int(sums[k])} {pct:.6f}% ({pct:.1f}%)')
    for i,k in enumerate(('open','late','love','other','tilde','nl','sign','word')):
        code=f'{k} {int(sums[k])}'
        for w in ['S','D']:
            num=sums[k+'_'+w]; pct=100*num/sums[k]
            code+=f' {w} {int(num)} {pct:.4f}% ({pct:.1f}%)'
        study(first+6+i,code)
    study(first+14,f"opening C {int(sums['after_open_C'])} {100*sums['after_open_C']/sums['open']:.4f}% signs hold {100*sums['sign_S']/sums['S']:.1f}% of S")
    for i,k in enumerate('DCS'):
        v=sums['hurt_'+k]/size; study(first+15+i,f'mean hurt {k} {v:+.7f} ({v:+.3f}) nats')
    for i,k in enumerate(['tilde','nl']):
        v=sums[k+'_avg']/sums[k]; study(first+18+i,f'avg twin cost on {k} {v:+.6f} ({v:+.3f}) nats')
    study(first+20,f"D at masked argmax {int(sums['argmaxD'])} {100*sums['argmaxD']/size:.4f}% ({100*sums['argmaxD']/size:.1f}%) match emitted {100*sums['topmatch']/size:.4f}%")
    def ratio(a,b): return sums[a+'_S']*sums[b]/(sums[a]*sums[b+'_S'])
    t2,t3=ratio('open','late'),ratio('love','other')
    study(first+21,f'T2 {t2:.6f} ({t2:.2f}) T3 {t3:.6f} ({t3:.2f})')
    for i,k in enumerate(('aini','aini_Coff')):
        if k in sums: study(first+22+i,f"free 愛你 {k} {int(sums[k])} / {n} = {sums[k]/n:.6f} ({sums[k]/n:.3f}) per poem")
    if 'aini_Coff' in sums: study(first+24,f"free 愛你 reduction {100-100*sums['aini_Coff']/sums['aini']:.4f}%")
    return sums,t2,t3

def anchor(x):
    c,t2,t3=points(x,26); n=len(x['D']); size=n*80
    # Text and identical-group checks are mandatory in replay.py before REPLAY PASS.
    replay=Path('output.txt').read_text()
    gates=['corpus-intact.txt.gz 2000/2000' in replay,'corpus-census.txt.gz 2000/2000' in replay,'identical groups:' in replay,c['tie']==0,round(t2,2)==.67,round(t3,2)==.05,round(c['tilde_avg']/c['tilde'],3)==2.707]
    for k,target in zip(['D','C','S','none'],[48.5,34.2,15.5,1.9]): gates.append(round(100*c[k]/size,1)==target)
    for k,target in [('open',9187),('late',116388),('love',14705),('tilde',7269),('nl',3589)]: gates.append(c[k]==target)
    for k,target in [('tilde',89.3),('nl',81.5)]: gates.append(round(100*c[k+'_S']/c[k],1)==target)
    gates += [c['aini']/n==1.509,c['aini_Coff']/n==.003]
    ck(sum(gates)==len(gates)==20 and all(line(i).endswith('PASS') for i in range(51,71)),gates)
    checks={21:['3900001..3902000','160,000'],22:['dictionary 48.5%','census 34.2%','self 15.5%','nobody 1.9%'],23:['exact ties 0;'],29:['9,187','57.0%'],31:['116,388'],32:['0.67'],37:['14,705'],40:['7,269','89.3%'],41:['0.05'],82:['+1.037','+0.776','+0.519'],122:['3,589','81.5%'],172:['51.4%'],227:['1.509'],229:['0.003'],251:['65.6%'],256:['60.1%'],263:['~ 。 ⏎ ？ ！ / ， ␣ / 裏 裡'],272:['+2.707']}
    for j,words in checks.items(): ck(all(word in old[j-1] for word in words),'Opus output',j,words)
    say('original Opus D39 output rows verified',*checks)
    say('D39-repl ANCHOR independent check',f'{sum(gates)}/{len(gates)}')
    # Distinguish exact tie gate here from cut1's separate descriptive near-gap issue.
    h=torch.load(R/'anchor-steps.pt',map_location='cpu',weights_only=True)['hurt_DCS']
    a,b,_=h.sort(dim=2,descending=True).values.unbind(2)
    small=a-b<=.1; named=(a-b<.1)&(a>0)
    say('post hoc provenance only — all gaps <=0.1',int(small.sum()),'named gaps <0.1',int(named.sum()),'unassigned small gaps',int((small & (a<=0)).sum()),'exact gap 0.1',int((a-b==.1).sum()),'not an anchor criterion of this replication')

def quantile(x,p):
    y=x.sort().values; idx=p*(len(y)-1); k=int(idx); return float(y[k]+(y[k+1]-y[k])*(idx-k))

def power(x):
    g=torch.Generator().manual_seed(39177)
    per=x['D']*1.25
    def errors(n,g):
        # Re-index counts directly, without imposing token independence.
        chunks=[]
        for _ in range(40):
            ix=torch.randint(0,len(per),(250,n),generator=g)
            chunks.append(per.index_select(0,ix.flatten()).reshape(250,n).sum(1)/n)
        return torch.cat(chunks)-per.mean()
    for n,j in [(40,75),(4096,79)]:
        e=errors(n,g); lo=quantile(e,.025); hi=quantile(e,.975)
        study(j,f'n {n} error pp [{lo:+.5f}, {hi:+.5f}] SE {e.std():.5f}')
        rates=[]
        for i,center in enumerate([48.5,50.,51.5]):
            under=int(((e+center)<(50+lo)).sum())/len(e); over=int(((e+center)>(50+hi)).sum())/len(e)
            rates.append((under,over)); study(j+1+i,f'n {n} center {center:.1f}% classify below {under:.4f} above {over:.4f} undecided {1-under-over:.4f}')
    good=rates[0][0]>=.90 and rates[2][1]>=.90 and rates[1][0]<=.05
    say('registered power pass?',good,'same calibration errors by design; not validation of interval coverage')
    # Out-of-calibration simulation: fixed cutoffs from worker stream, independent RNG on anchor law.
    unseen=errors(n,torch.Generator().manual_seed(930325))
    say('verifier sensitivity only; seed 930325 new simulations',len(unseen),'at n',n,'unseen null below',f'{(unseen<lo).double().mean():.4f}','unseen 48.5 below',f'{(unseen-1.5<lo).double().mean():.4f}','unseen 51.5 above',f'{(unseen+1.5>hi).double().mean():.4f}')
    return good

def resample(x,g):
    # Sum indexed rows, rather than multiplying the study's bincount matrices.
    a=torch.stack(list(x.values()),dim=1); n=len(a)
    out=[a.sum(dim=0,keepdim=True)]
    for _ in range(160):
        ix=torch.randint(0,n,(25*n,),generator=g)
        out.append(a.index_select(0,ix).reshape(25,n,-1).sum(dim=1))
    return dict(zip(x.keys(),torch.cat(out).T))

def ci(j,v,d=4):
    actual=(float(v[0]),quantile(v[1:],.025),quantile(v[1:],.975)); a,b,c=actual
    study(j,f'{a:.{d}f} [{b:.{d}f}, {c:.{d}f}]')
    return actual

def fresh(z,cold,powered):
    c,t2,t3=points(z,96); points(cold,184)
    n=len(z['D']); size=n*80
    ck(torch.equal(z['seed'],cold['seed']) and n==4096,'paired')
    g=torch.Generator().manual_seed(39025)
    names='D C S none open open_S late late_S love love_S other other_S tilde tilde_S nl nl_S sign sign_S word word_D word_S tilde_avg aini aini_Coff argmaxD E85 E50'.split()
    a=resample({k:z[k] for k in names},g)
    say('independent bootstrap 4000 draws, 95% percentile; whole poem then rotation block then paired poem, same RNG seed 39025')
    scores=[ci(123+i,a[k]*100/size) for i,k in enumerate(['D','C','S','none'])]
    dc=ci(127,(a['D']-a['C'])*100/size); ds=ci(128,(a['D']-a['S'])*100/size)
    r2=ci(129,(a['open_S']*a['late'])/(a['late_S']*a['open']))
    r3=ci(130,(a['love_S']*a['other'])/(a['love']*a['other_S']))
    original=[scores[0][0]>=50,(t2>=1.5 and r2[1]>1),(t3>=1.5 and r3[1]>1)]
    study(131,' '.join(str(b) for b in original),f'passes {sum(original)}/3')
    for i,k in enumerate(['tilde','nl','sign','word']): ci(132+i,100*a[k+'_S']/a[k])
    ci(136,100*a['sign_S']/a['S']); ci(137,100*a['word_D']/a['word']); ci(138,a['tilde_avg']/a['tilde'])
    ci(139,a['aini']/n,6); ci(140,a['aini_Coff']/n,6); ci(141,100*(1-a['aini_Coff']/a['aini']))
    gates=[size/2>c['D']>c['C']>c['S'],scores[0][2]<50,dc[1]>0,ds[1]>0,r2[2]<1,r3[2]<1,abs(100*c['tilde_S']/c['tilde']-89.3)<=4,abs(100*c['nl_S']/c['nl']-81.5)<=4,c['tilde_avg']>2*c['tilde'],1-c['aini_Coff']/c['aini']>.95,powered]
    gates.extend(abs(v[0]-ctr)<=1 for v,ctr in zip(scores,[48.5,34.2,15.5]))
    ck(sum(gates)==len(gates)==14 and all(line(j).endswith('PASS') for j in range(142,156)),gates)
    say('fresh independent gates',f'{sum(gates)}/{len(gates)}','D39 original passes',f'{sum(original)}/3')
    study(160,' '.join(f"{100*c['shift'+k]/size:.4f}" for k in ['D','C','S','none','tie']))
    roll={k:z[k].unfold(0,64,64).sum(dim=1) for k in ['D','shiftD','hurt_D','shift_hurt']}
    b=resample(roll,g)
    drop=ci(162,(b['D']-b['shiftD'])*100/size); hurt=ci(163,(b['hurt_D']-b['shift_hurt'])/size)
    study(164,f"{c['shift_hurt']/size:+.5f}")
    ck(drop[0]>=5 and drop[1]>0 and hurt[0]>0 and c['shiftD']<c['shiftC'],'specificity')
    study(165,'PASS')
    greedy=ci(168,100*a['argmaxD']/size); expected=ci(169,100*a['E85']/size); cal=ci(170,(a['D']-a['E85'])*100/size)
    ci(171,(a['argmaxD']-a['E85'])*100/size); ci(172,100*a['E50']/size)
    ck(abs(cal[0])<=.5 and greedy[0]>50>expected[0],'sensitivity')
    p=resample(dict(hot=z['E85'],chill=z['E50'],cold=cold['E50'],real=cold['D'],warm=z['D']),g)
    for j,v in enumerate([p['chill']-p['hot'],p['cold']-p['chill'],p['cold']-p['hot'],p['cold'],p['real'],p['real']-p['warm']]): ci(207+j,100*v/size)
    say('descriptive order check; reverse path (not used for verdict): history first at 0.85 pp',f"{100*(cold['E85']-z['E85']).sum()/size:.4f}",'then reweighting on cold prefixes pp',f"{100*(cold['E50']-cold['E85']).sum()/size:.4f}")

def reader_roundoff():
    # Ancillary check of the reported maximum, retaining the study's specific
    # operation grouping (not a gate on other numerically equivalent groupings).
    import gzip
    sys.path.insert(0,str(Path.cwd().parents[1]/'tools'))
    from common import load, Daughter
    m=load(threads=1)
    corpus=gzip.decompress((R/'fresh-stock.txt.gz').read_bytes()).decode().splitlines()
    idx=torch.tensor([m.encode(t.replace('⏎','\n')[:-1]) for t in corpus[:3]])
    n=idx.size(1); side=m.c['width']; future=torch.arange(n)[None,:]>torch.arange(n)[:,None]
    def unit(z): return z/(z.square().sum(-1,keepdim=True)/side+1e-6).sqrt()
    results=[]
    for name in ('stock','D','C','S','avg'):
        weights={k:t.clone() for k,t in m.W.items()}
        for key in {'stock':[],'D':['descriptors'],'C':['bias'],'S':['input.word','output.word'],'avg':['input.word','output.word']}[name]:
            if name=='avg':
                for chars in ['~。\n？！','， ','裏裡']:
                    ids=m.encode(chars); weights[key][:,ids]=m.W[key][:,ids].mean(1,keepdim=True)
            else: weights[key].zero_()
        model=Daughter(weights,dict(config=m.c,vocab=m.vocab))
        def matmul(z,k): return z @ weights[k].t()
        def score(z,pfx,bias):
            q=matmul(z,pfx+'.q').chunk(2,dim=-1); k=matmul(z,pfx+'.k').chunk(2,dim=-1)
            delay=torch.zeros((len(idx),n,n),dtype=z.dtype)
            delay[:,:,1:]=torch.bmm(q[0],k[0][:,:-1].transpose(1,2))
            now=torch.bmm(q[1],k[1].transpose(1,2))
            return ((now+delay)*(side**-.5)+weights[f'position.{bias}'][:n,:n]).masked_fill(future,-torch.inf)
        x=model.embed[idx]
        for layer in range(m.c['layers']):
            z=unit(x); heads=[]; stem=f'layers.{layer}'
            for j in range(m.c['heads']):
                pfx=stem+f'.heads.{j}'
                context=torch.bmm(score(z,pfx,j).softmax(2),matmul(z,pfx+'.v'))
                heads.append(matmul(context,pfx+'.o'))
            x=x+(heads[0]+heads[1]); x=x+matmul(matmul(unit(x),stem+'.first').clamp_min(0),stem+'.second')
        final=unit(x); page=score(final,'pointer',m.c['heads'])
        lexical=final @ weights['output.word']; desc=final @ weights['output.meaning']
        logits=lexical+desc @ weights['descriptors']+weights['bias'][:n]
        g=(page.logsumexp(2,keepdim=True)-logits.logsumexp(2,keepdim=True)).sigmoid()
        weighted=(1-g)*logits.softmax(2)
        prob=weighted.scatter_add(2,idx.unsqueeze(1).expand_as(page),g*page.softmax(2))
        gap=(prob.log()-model.forward(idx)).abs().max().item(); results.append(gap)
        say('subset factorization vs stock, fresh',name,f'{gap:.4g}','reported',line(89+len(results)).split('|ΔlnP| ')[1].split()[0])
    say('subset factorization max |ΔlnP|',f'{max(results):.4g}','matches printed max',f'{max(results):.4g}'=='9.77e-15')
    ck(max(results)<1e-9,'split-key validation')

def main():
    say('\nIndependent statistical audit',datetime.now().astimezone().isoformat())
    reader_roundoff()
    numeric(); x=data('anchor'); anchor(x); good=power(x); fresh(data('fresh'),data('cold'),good)
    for p in [R/'PREREG.md',R/'analyze.py',Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')]:
        h=hashlib.sha256(p.read_bytes()).hexdigest(); ck(LOG.count(h)>=2,'integrity',p);say('closing sha256',p.name,h)
    say('AUDIT PASS: D39-repl REPLICATED')
try: main()
except Exception:
    traceback.print_exc(file=F); raise
