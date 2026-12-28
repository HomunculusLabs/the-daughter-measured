"""D171. Run via dpy receipts.py after analyze.py. No model import.
Append table-ready rounding, arithmetic checks and explicitly post hoc lead.
"""
from pathlib import Path
from collections import Counter, defaultdict
import gzip,csv,math,statistics,json,re,hashlib,sys
sys.dont_write_bytecode=True
from generate import gate,sha,S,N,C,CUES
path=Path('output.txt'); text=path.read_text(encoding='utf8')
assert 'D171 COMPLETE PASS' in text and 'BEGIN COMPACT' not in text
lines=text.splitlines(); receipts=[]
def log(*args):receipts.append(' '.join(map(str,args)))
def avg(rows,k):return statistics.fmean(float(r[k]) for r in rows)
def unique(key):
    x,=[l for l in lines if l.startswith(key+' ')]
    return x

def stats(line,col):
    g=re.search(r'(?:^| )'+re.escape(col)+r'=([+-]\d+\.\d+) \[([+-]\d+\.\d+), ([+-]\d+\.\d+)\]',line)
    assert g,(col,line)
    return list(map(float,g.groups()))

def formatted(line,cols,n):
    def fmt(col):
        m,l,h=stats(line,col)
        return f'{col}={m:+.{n}f} [{l:+.{n}f}, {h:+.{n}f}]'
    return ' '.join(map(fmt,cols))
log('\nBEGIN COMPACT D171 (see EXTENSIONS.md) prior output sha256',sha(path))
log('receipts.py sha256',sha(__file__),'EXTENSIONS.md sha256',sha('EXTENSIONS.md'))
gate('RECEIPTS_PRE',log)
for p in ['matches.tsv','effects.tsv.gz','eligibility.tsv.gz','poems.jsonl.gz']:
    assert sha(p) in text
prior=Path('../20261227-burn-D102/output.txt')
old,=[l for l in prior.read_text().splitlines() if l.startswith('natural 相 clip output top pp')]
log('D102 prior only, not pooled:',old)
rows=defaultdict(list); maxerr=0.; counts=Counter()
with gzip.open('effects.tsv.gz','rt',encoding='utf8') as f:
    for r in csv.DictReader(f,delimiter='\t'):
        counts[int(r['mode'])]+=1
        if r['mode']=='0' and r['origCue']==r['endCue']:
            rows[r['endCue']].append(r)
            for arm in ['V','M']:
                z,j,dz,dj,L,base,split=[float(r[arm+'_'+k]) for k in ['Z%','J%','dZ','dJ','L','baseZ','splitZ']]
                # Compute directly from percentage point losses and original probabilities.
                calc=math.log((z/(z-dz))/(j/(j-dj)))
                maxerr=max(maxerr,abs(L-calc),abs(base+split-dz),abs(base-z/(z+j)*(dz+dj)))
assert maxerr<1.e-10 and sum(counts.values())==int(re.search(r'ARCHIVE effects.tsv.gz sha256 \w+ rows (\d+)',text).group(1))
log('Natural event ledger arithmetic PASS maximum error',maxerr,'all jobs',dict(counts))
log('L nats. odds% = 100 expm1(mean L), geometric change. commonShareZ% = 100 mean(baseZ)/mean(dZ), not a fraction of events. Probability changes in pp; intervals rounded from output above.')
for arm in 'VM':
    s=unique('ALL 相 '+arm)
    log('ALL 相',arm,formatted(s,['dZ','dJ'],4),formatted(s,['L'],6))
for c in CUES:
    x=rows[c]; n=len(x); k=len(set(r['histSeed'] for r in x)); assert f'HIGH {c} n={n} poems={k} ' in text
    log(f'Natural {c}: {n} events in {k} poems; events/poems={n}/{k}; dose mean {avg(x,"d"):.5f}')
    for a in 'VM':
        s=unique('HIGH '+c+' '+a); dec=unique('DECOMP '+c+' '+a)
        for k in ['Z%','J%','dZ','dJ','L','baseZ','splitZ']:
            val=avg(x,a+'_'+k); target=stats(dec if k in ['baseZ','splitZ'] else s,k)[0]
            assert abs(val-target)<5.01e-8,(a,k,val,target)
        odds=100*math.expm1(avg(x,a+'_L')); share=100*avg(x,a+'_baseZ')/avg(x,a+'_dZ')
        log(f'TABLE {c} {a} stock % Z J {avg(x,a+"_Z%"):.2f} {avg(x,a+"_J%"):.2f}',formatted(s,['dZ','dJ'],4),formatted(s,['L'],6),f'odds%={odds:+.3f} commonShareZ%={share:.1f}')
        log('SPLIT',c,a,formatted(dec,['pair','baseZ','splitZ','diff','baseDiff','splitDiff'],5))
        log('VS5',c,a,formatted(unique(f'RIVALS {c} {a}'),['vs5Z','vs5J'],5))
        for kind in ['others','gap']:
            line=unique(f'DONOR {c} {a} {kind}')
            log('ACTIVE',c,a,kind,formatted(line,['dZ','dJ'],4),formatted(line,['L'],6))
        for comp in [c]+([c+'-相'] if c!='相' else []):
            line=unique(f'CROSSED {comp} {a}')
            log('PAIRED',comp,a,formatted(line,['dZ','dJ'],4),formatted(line,['L'],6))
        for mode in ['clamp','local']:
            line=unique(f'ODDS {c} {mode} {a} gap')
            log('MATCHED',c,mode,a,formatted(line,['L'],6))
    log('LOG TERMS',c,formatted(unique('MECHANISM '+c),['direct','scale','copy'],6))
log('EXPLORATORY preceding-character counts in the fixed matched pairs only; high modes listed as high vs corresponding lower counts.')
with gzip.open('poems.jsonl.gz','rt',encoding='utf8') as f:
    poems={q['seed']:q['text'] for q in map(json.loads,f)}
assert len(poems)==N
with open('matches.tsv',encoding='utf8') as f: pairs=list(csv.DictReader(f,delimiter='\t'))
for c in CUES:
    sub=[p for p in pairs if p['cue']==c]; lo=Counter(); hi=Counter()
    for p in sub:
        for prefix,ctr in [('hi',hi),('lo',lo)]:
            poem=poems[int(p[prefix+'Seed'])]; t=int(p[prefix+'Pos']); assert t>=1 and poem[t]==c
            ctr[poem[t-1]]+=1
    log(f'PREVIOUS {c} n={len(sub)}',', '.join(f'{ch!r}: {cnt}/{len(sub)} vs {lo[ch]}/{len(sub)}' for ch,cnt in hi.most_common(8)))
gate('RECEIPTS_POST',log)
log('END COMPACT PASS; preregistration and weight hashes unchanged. Registered verdict:',unique('D171 VERDICT'))
with path.open('a',encoding='utf8') as out: print(*receipts,sep='\n',file=out)
print('D171 compact receipt PASS',len(receipts),'entries',sha(path))
