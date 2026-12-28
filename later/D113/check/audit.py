"""D113-v: audit stock replay, all study data products, registration and receipts.
Run with the campaign dpy after replay.py and gates.py. Outputs under cwd only.
"""
import sys
sys.dont_write_bytecode=True
import csv, gzip, contextlib, re, json, math, itertools, statistics
from pathlib import Path
from collections import defaultdict
import torch as t
from replay import sha,weights,wpin,load,base,release,cols,orig,WDIR
from match import tab,recover,reference,source

def metric(x):
    a,b=x.unbind(-1);return ((a*(1-b))/(b*(1-a))).log()
def state(g,threshold):
    ok=(g.abs().amin(-1)>1e-10)&(g.abs().amin(-1)>=threshold)
    return ok,ok&(g[...,0].sign()!=g[...,1].sign())

# Semantic map from every numbered line of the brief to relevant results in
# original output.txt. Check separately per paragraph so a token cannot be
# rescued by an unrelated row or by the matching index line.
mapbr={2:[1],4:[1],12:[6,8,20,27,30,233,237],14:[234,238],16:[232,233,234],17:[236,237,238],19:[31,238,242,246,260,261],21:[105,106],22:[264,265,266,271,272],23:[227,228,229],27:[11,14,15],31:[320],32:[342],34:[316,326,328,333,348,350,355],36:[21,22,28,362,363],40:[301],42:[345]}
mapix={1:[1,233,237,260,342,355,363]}
def receipts(raw):
    lines=raw.splitlines();rx=r'[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?:/\d+|%)?'
    a=0
    for fn,mapping in [('brief.md',mapbr),('index_line.txt',mapix),('followups.json',{4:[1]})]:
        body=(orig/fn).read_text();total=0
        for line,s in enumerate(body.splitlines(),1):
            found=re.findall(rx,s)
            if not found:continue
            pool='\n'.join(lines[q-1] for q in mapping[line]);missing=[x for x in found if x not in pool]
            assert not missing,(fn,line,missing)
            print(fn,'L'+str(line),'-> study output lines',','.join(map(str,mapping[line])),':',' '.join(found))
            total+=len(found)
        a+=total;print(fn,'numeric occurrences matched',f'{total}/{total}')
    print('All semantic receipt groups checked, including followup identifier',f'{a}/{a}')
    follow=json.loads((orig/'followups.json').read_text());assert len(follow)==1 and set(follow[0])=={'title','goal'}
    assert len((orig/'index_line.txt').read_text().splitlines())==1
    brief=(orig/'brief.md').read_text();assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D113')
    assert all('\n## '+q+'\n' in brief for q in ['Verified','What it means','Open questions'])

def registration(raw):
    tracked=[orig/k for k in ['PREREG.md','analyze.py','frozen.tsv','features.tsv','matches.tsv','trace.tsv','holdout.jsonl','poem.txt']]+[source,weights,Path(WDIR)/'config.json',Path(WDIR).parents[1]/'daughter.py']
    for p in tracked:
        h=sha(p);assert h in raw,p
        print('verified original receipt hash',p.name,h)
    for p in ('PREREG.md','weights'):
        s=sha(weights if p=='weights' else orig/p)
        for side in ('start','end'):assert f'{"PREREG" if p=="PREREG.md" else p} sha256 {side} {s}' in raw
    assert sha(weights)==wpin
    assert sha(source) in (orig/'PREREG.md').read_text()
    assert raw.endswith('GATES PASS. D113 done. Hashes unchanged.\n')
    meta=lambda name:(orig/name).stat()
    chain=['PREREG.md','DEVIATIONS.md','analyze.py','features.tsv','matches.tsv','frozen.tsv','holdout.jsonl','trace.tsv','reference.tsv','output.txt','brief.md']
    assert all(meta(a).st_mtime_ns<meta(b).st_mtime_ns for a,b in itertools.pairwise(chain))
    if hasattr(meta('holdout.jsonl'),'st_birthtime_ns'):assert meta('holdout.jsonl').st_birthtime_ns>meta('frozen.tsv').st_mtime_ns
    print('Mtime order consistent:',*chain,sep=' ')
    print('Study DEVIATIONS: optional NumPy import failed, switched to torch before scoring. No altered cutoffs, endpoints or sample detected.')
    print('Registration and script hashes checked; timestamps are consistency evidence, not independent time certification.')
    for p in ('output.txt','brief.md','index_line.txt','poem_sums.tsv.gz','reference.tsv','followups.json','DEVIATIONS.md'):print('study file',p,sha(orig/p))

def aggregate(d,names):
    # All per-poem summaries, including alternatives and zero/nonzero pattern.
    with gzip.open(orig/'poem_sums.tsv.gz','rt') as h:
        f=csv.reader(h,delimiter='\t');assert next(f)==['seed','row','n','H_P','H_L','N_P','N_L']
        stored=t.tensor([[float(q) for q in r] for r in f],dtype=t.float64)
    assert (stored[:,:3]==stored[:,:3].round()).all()
    assert t.equal(stored[:,:2].long()-t.tensor([base,0]),d['where']) and t.equal(stored[:,2].long(),d['visits'])
    err=(stored[:,3:]-d['sums'].flatten(1)).abs().max().item()
    print('poem_sums.tsv.gz all seed and row keys, visits, H/N x P/L totals',len(stored),'max sum error',f'{err:.4g}')
    assert err<1e-9
    # Bootstrap from the independent replay, including the extra anchor.
    ix=(d['where'][:,1]<49);r,j=d['where'][ix].T
    cube=t.zeros((2048,49,5));cube[r,j,0]=d['visits'][ix].double();cube[r,j,1:]=d['sums'][ix].flatten(1)
    rng=t.Generator().manual_seed(113113);ix=t.randint(2048,(2000,2048),generator=rng)
    mult=t.stack([t.bincount(x,minlength=2048) for x in ix]).double()
    sums=(mult@cube.flatten(1)).view(2000,49,5);assert (sums[:,:,0]>0).all()
    g=metric((sums[:,:,1:]/sums[:,:,:1]).reshape(2000,49,2,2))
    def quantile(x):
        x=x.sort(0).values
        def q(frac):
            k=frac*(len(x)-1);i=int(k);return x[i]+(x[i+1]-x[i])*(k-i)
        return q(.025),q(.975)
    lo,hi=quantile(g);conf=((hi[:,0]<0)&(lo[:,1]>0))|((lo[:,0]>0)&(hi[:,1]<0))
    print('Bootstrap 113113 paired 2000 whole-poem replicates, marginal percentile 95% intervals')
    bs={}
    for s in [0,.1,.25]:
        b=state(g,s)[1];bs[s]=b.double().mean(0);a,z=quantile(b[:,:48].sum(-1).double())
        print('Bootstrap full reversal count central 95%',f'margin={s:.2f}',f'[{a:.2f}, {z:.2f}]')
    return lo,hi,conf,bs

def check_trace(names,d,boot,raw):
    logs=raw.splitlines();tr=tab(orig/'trace.tsv');lo,hi,conf,bs=boot
    assert names==[r['pair'] for r in tr]==d['pairs'] and d['cols']==cols
    def at(key):return d['full'][:,cols.index(key)]
    gaps={k:metric(at(k)) for k in cols}
    groups={'bare':metric(d['bare']),'full':t.stack([gaps['H'],gaps['N']],1),'vocab_no_copy':t.stack([gaps['H_vocab'],gaps['N_vocab']],1),'mean_site_log_odds':d['site']}
    levels=[0.,.1,.25];states={};e={};sz=0
    for label,g in groups.items():
        for x in levels:
            ok,yes=state(g,x);states[label,x]=(ok.tolist(),yes.tolist())
            selected=[q for q,flag in zip(names[:48],yes[:48]) if flag];positive=int((yes[:48]&(g[:48,0]>0)).sum());hits=len(selected)
            note=f'FLIP {label} margin={x:.2f} {hits}/48 {hits/48:.2%} eligible {hits}/{int(ok[:48].sum())}'
            print(note,'P→L',positive,'L→P',hits-positive,*selected);assert note in raw
            line=next(k for k in logs if k.startswith(note));assert line.endswith(' '.join(selected))
            assert f'P to L {positive} L to P {hits-positive}' in line
    errors=defaultdict(float);values=0
    for i,(q,r) in enumerate(zip(names,tr)):
        # Rebuild every trace field independently, not merely logit consistency.
        got={'row':i,'sites':d['counts'][i],'poems':d['poems'][i],'bare_intact':d['bintact'][i],'full_intact':d['fintact'][i]}
        got.update(dict(zip(['rms_P','rms_L','rms_sum'],d['rms'][i])))
        got.update(dict(zip(['hold_'+u for u in 'IBCDF'],d['meanD'][i])))
        for key,vec in [('bareH',d['bare'][i,0]),('bareN',d['bare'][i,1])]+[(k,at(k)[i]) for k in cols]:
            got[key+'_P'],got[key+'_L']=vec;got[key+'_gap']=metric(vec)
        got['site_Hgap'],got['site_Ngap']=d['site'][i]
        for j,s in enumerate(levels):
            got['site_flip'+str(int(s*100))]=d['flips'][i,j]
            for k in ['bare','full']:
                for u,v in zip(['eligible','flip'],states[k,s]):got[f'{k}_{s:.2f}_{u}']=v[i]
        if i<49:
            for j,k in enumerate('HN'):got[k+'_lo'],got[k+'_hi']=lo[i,j],hi[i,j]
            # Check archival both_conf: certifies sign stability even on non-reversers.
            got['both_conf']=((lo[i]*hi[i]>0)&(groups['full'][i]*lo[i]>0)).all()
            for s in levels:got['resample_flip'+str(int(s*100))]=bs[s][i]
        assert {k for k,x in r.items() if x!=''}==set(got)|{'pair'}
        for k,val in got.items():
            values+=1;delta=abs(float(r[k])-float(val));assert delta<1.e-9,(q,k,r[k],float(val))
            errors[k]=max(errors[k],delta)
        if i<49:
            assert f'ROW {q} sites {int(got["sites"])} poems {int(got["poems"])}' in raw
            for k in ['bare','full']:
                line=next(x for x in logs if x.startswith(f'  {k} {q} '))
                for j,h in enumerate('HN'):
                    arm=h if k=='full' else k+h
                    desc=f'{h} P={got[arm+"_P"]:.3%} L={got[arm+"_L"]:.3%} gap={got[arm+"_gap"]:+.4f}'
                    if k=='full':desc+=f' [{lo[i,j]:+.4f}, {hi[i,j]:+.4f}]'
                    assert desc in line,(line,desc)
            line=next(x for x in logs if x.startswith('  trace '+q+' '))
            for k in cols:assert f'{k}={gaps[k][i]:+.4f}' in line
    print('trace.tsv all',len(tr),'rows',values,'numeric cells confirmed including CIs and site flips; max discrepancy',f'{max(errors.values()):.4g}')
    print('maximum error in mean probabilities',f'{max(x for k,x in errors.items() if k.endswith(("_P","_L","_intact")) and not k.startswith("rms")):.4g}')
    print('maximum error in gaps',f'{max(x for k,x in errors.items() if k.endswith("gap")):.4g}')
    old=t.tensor([float(v['bare']) for v in tab(source)])
    err=float((d['bintact'][:48]-old).abs().max());assert err<1.e-9
    print('D37-repl original intact bare column independently max difference',f'{err:.4g}')
    assert (d['rms'][:48,0]>d['rms'][:48,1]).all();print('P longer throughout original panel, strict')
    for q in ['聽見','歲月','長長']:
        j=names.index(q);l=d['rms'][j]
        print(q,'gain P L',f'{l[2]/l[0]:.4f}',f'{l[2]/l[1]:.4f}','full H,N intervals',*[f'[{x:+.4f}, {z:+.4f}]' for x,z in zip(lo[j],hi[j])]);print('Gap',q,*[f'{k}={val[j]:+.4f}' for k,val in gaps.items()])
    rb=state(groups['bare'][:48],.1)[1];rf=state(groups['full'][:48],.1)[1]
    def what(mask):return ' '.join(q for q,take in zip(names[:48],mask.tolist()) if take)
    shared=rb&rf&(groups['bare'][:48,0].sign()==groups['full'][:48,0].sign());good=rf&conf[:48]
    print('Clear same-direction overlap',f'{int(shared.sum())}/{int(rb.sum())}',what(shared),'; full only',what(rf&~rb))
    print('Clear full opposite sign intervals',f'{int(good.sum())}/{int(rf.sum())}',what(good),'uncertain',what(rf&~conf[:48]))
    print('Non-confirmatory scope: flips on the selected transitions; not a claim for every individual site or every alternative.')
    hits={}
    for name in ['I','F','IF','B','C','D','M','MI','MF']:
        z=gaps[name][:48];ng=rf&(z.sign()==groups['full'][:48,1].sign());hg=rf&(z.sign()==groups['full'][:48,0].sign())
        hits[name]=int(ng.sum());den=int(rf.sum())
        print(name,'recovers native',f'{hits[name]}/{den}','with margin',f'{int((ng&(z.abs()>=.1)).sum())}/{den}','restores held',f'{int(hg.sum())}/{den}',what(ng))
        line=next(s for s in logs if s.startswith(f'  {name} N sign {hits[name]}/{den} '))
        assert f'N sign with margin {int((ng&(z.abs()>=.1)).sum())}/{den}' in line and f'H sign {int(hg.sum())}/{den}' in line
    votes=(int(rb.sum())>=5,int(good.sum())>=3 and bool((shared&good).any()),hits['F']>hits['I'])
    print('Predictions A >=5, B >=3 with overlap, C by sign F>I:',votes,'votes',f'{sum(votes)}/3','SUPPORTED' if all(votes) else 'review')
    return states

@t.inference_mode()
def audit():
    print('D113-v, 2026-12-27: same-model fresh worker, no new inferential sample.')
    raw=(orig/'output.txt').read_text();registration(raw)
    for name in ('replay.log','gates.log'):print(Path(name).read_text(),end='')
    assert sha(Path('independent.pt')) in Path('replay.log').read_text()
    assert 'all saved texts reproduced' in Path('gates.log').read_text()
    t.set_default_dtype(t.float64);m=load(threads=1)
    d=t.load('independent.pt',map_location='cpu',weights_only=True)
    names,sets=recover(m);boot=aggregate(d,names);states=check_trace(names,d,boot,raw)
    reference(sets,d,states,raw);receipts(raw)
    for file in ['replay.py','gates.py','match.py','audit.py','PREREG.md']:
        print('Verifier file hash',file,sha(Path(file)))
    print('Last weights SHA256',sha(weights));assert sha(weights)==wpin
    print('D113-v numerical and artifact checks completed.')
if __name__=='__main__':
    with open('output.txt','w',buffering=1) as out,contextlib.redirect_stdout(out):audit()
