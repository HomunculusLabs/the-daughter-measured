"""D122 optional diagnostics; dpy supplement.py after dpy analyze.py."""
import sys
sys.dont_write_bytecode=True
import csv, io, json, itertools, math
from pathlib import Path
import analyze as a
from analyze import t, line, test, estimate, cross, means


def synthetic(fr,table):
    # All ways to place exactly one N; every order, not just near ties.
    for k in (2,3,4):
        for o in a.orders(k):
            if o.count('N')!=1: continue
            texts=[a.page(f,o,0,0) for f in fr]
            pieces=[key_test(a.Trace(x,True),o) for x in a.encode(texts).split(64)]
            d={key:t.cat([piece[key] for piece in pieces]) for key in pieces[0]}
            for key in 'H P minusK minusQ gainK gainQ kNet'.split():
                assert abs(float(d[key].mean())-float(table[o][key])) < 1e-9
            line('LONE N',o,means(d,'H P minusK minusQ off gainK gainQ kNet qNet'),'P CI',estimate(d['P']),'minusK CI',estimate(d['minusK']))
            line('  restore K at Q+ ΔN',estimate(d['gainK']),cross(d['minusK'],d['P']),'net interval',estimate(d['kNet']))
            line('  restore Q at K+ ΔN',estimate(d['gainQ']),cross(d['minusQ'],d['P']))
            line('  +1 nat at N no-K',cross(d['minusK'],d['bK']),'no-Q',cross(d['minusQ'],d['bQ']))
            line('  K signed contributions to N share', ' '.join(key+' '+estimate(d[key]) for key in ('stopN','markN','stopT','markT')))
            if o=='NT':
                line('  individual NT candidate log-score changes when L1H1 is restored on K rows only: '+' '.join(key+' '+estimate(d[key]) for key in ('scoreStopN','scoreMarkN','scoreStopT','scoreMarkT','scoreN','scoreT','scoreGap')))
            if o in ('NT','TTNT'):
                x,y=d['minusK'],d['P']; ix=((x<.48)&(y>.52)).nonzero().flatten()
                if ix.numel():
                    i=int(ix[0]); line('  first strict K up',o,'frame',i,a.show(texts[i]),f'K−={float(x[i]):.5f} K+={float(y[i]):.5f}')


def key_test(tr,o):
    d=tr.measure(); slots=a.positions(len(o),0); idx=o.index('N')
    I=tr.I; target=I[:,slots]==a.N; assert (target.sum(1)==1).all()
    assert (target[:,idx]).all()
    def logit(q,k): return a.dot(q,k[:,slots])+tr.pp[slots]
    def prob(s): return s.softmax(1)[:,idx]
    base=logit(tr.Q,tr.K0); diff=tr.K[:,slots]-tr.K0[:,slots]
    sf=(tr.Q[:,None,:]*diff).reshape(len(I),len(slots),2,64).sum(-1)/a.SCALE
    components={}
    for bit,(kind,half) in enumerate([('N',0),('N',1),('T',0),('T',1)]):
        key=('stop' if half==0 else 'mark')+kind
        selector=target if kind=='N' else ~target
        components[key]=sf[:,:,half]*selector
        # Directly recompute the selected half-group's write intervention and shifted key projections.
        w=t.zeros_like(tr.write)
        rows=[s+half-1 for s,c in zip(slots,o) if c==kind]; w[:,rows]=tr.write[:,rows]
        scores=logit(tr.Q,a.keys(tr.base,w))
        test('group_write_patch',base+components[key],scores)
    V={}
    for mask in range(16):
        s=base.clone()
        for i,v in enumerate(components.values()):
            if mask & (1<<i): s+=v
        V[mask]=prob(s)
    test('K0',V[0],d['minusK']); test('K1',V[15],d['P'])
    for i,key in enumerate(components):
        d[key]=sum((V[j|(1<<i)]-V[j])/(4*math.comb(3,j.bit_count())) for j in range(16) if not (j>>i)&1)
    test('K_shap_sum',sum(d[key] for key in components),d['gainK'])
    d['bK']=prob(base+target.double()); d['bQ']=prob(logit(tr.Q0,tr.K)+target.double())
    if o=='NT':
        for key in components: d['score'+key[0].upper()+key[1:]]=components[key].sum(1)
        d['scoreN']=sf[:,0].sum(1); d['scoreT']=sf[:,1].sum(1); d['scoreGap']=d['scoreN']-d['scoreT']
        test('NT_gap',t.logit(d['P'])-t.logit(d['minusK']),d['scoreGap'])
    return d


def cross_check(fr):
    orig={}; reflected={}; novel={}
    for orientation in ('NT','TN'):
        cells={}
        for history in ('CD','DC'):
            for final in ('C','D','E'):
                texts=[]
                for f in fr:
                    s=a.page(f,orientation,1 if history=='DC' else 2,0)
                    text=s[:-6]+f[0]['ABCDE'.index(final)]+'。'
                    assert text.count(text[-6:-1])==(1 if final=='E' else 2)
                    texts.append(text)
                ds=[a.Trace(x,True).measure() for x in a.encode(texts).split(64)]
                cells[history,final]={key:a.towards(t.cat([v[key] for v in ds]),orientation[0]) for key in ['H','P','minusQ','minusK','off']}
        for key in cells['CD','D']:
            orig[orientation,key]=cells['DC','D'][key]-cells['CD','D'][key]
            reflected[orientation,key]=cells['CD','C'][key]-cells['DC','C'][key]
            novel[orientation,key]=cells['DC','E'][key]-cells['CD','E'][key]
    def pool(data,key): return (data['NT',key]+data['TN',key])/2
    for key in ['H','P','minusQ','minusK','off']:
        x,y,z=[pool(data,key) for data in [orig,reflected,novel]]
        line('Matched older share - matched latest,',key,'D',estimate(x),'C',estimate(y),'crossed',estimate((x+y)/2),'neither (DC-CD E)',estimate(z))
    assert f"{float(pool(orig,'P').mean()):.5f}"=='0.08962'
    assert f"{float(pool(orig,'H').mean()):.5f}"=='-0.00019'


def natural(pages):
    events={'firstMixedNT':[], 'oldMinorityN':[], 'oldMinorityT':[]}
    for i,s in enumerate(pages):
        seen=set(); seq=''; first=True
        for j,c in enumerate(s):
            if c!='。': continue
            if len(set(seq))==2:
                if first:
                    if seq=='NT': events['firstMixedNT'].append(s[:j+1])
                    first=False
                for z in ('N','T'):
                    if z!=seq[-1] and seq.count(z)*2<len(seq) and z not in seen:
                        events['oldMinority'+z].append(s[:j+1]); seen.add(z)
            if j+1<len(s) and s[j+1] in '\n~': seq+='N' if s[j+1]=='\n' else 'T'
    for name,prefixes in events.items():
        n=len(prefixes); line('Generated pages',name,'n',n,'of',len(pages))
        if not n: continue
        raw=[]
        for _,vals in itertools.groupby(sorted(prefixes,key=len),key=len):
            tr=a.Trace(a.encode(list(vals)),True)
            raw.append(tr.measure())
        col=lambda key:a.towards(t.cat([b[key] for b in raw]),name[-1] if name.startswith('old') else 'N')
        if name=='firstMixedNT': assert n==81 and f"{float(col('P').mean()):.5f}"=='0.50404'
        line('  older sign',f"H={float(col('H').mean()):.5f}",f"P={float(col('P').mean()):.5f}")
        for path in ['K','Q']:
            x,y=col('minus'+path),col('P')
            line('  restore',path,'older share',f'{float(x.mean()):.5f}', 'to',f'{float(y.mean()):.5f}', 'gain',estimate(y-x,a.boot(n)),cross(x,y))


def main():
    path=Path('output.txt'); before=path.read_bytes(); assert b'GATES PASS hashes unchanged' in before and b'DIAGNOSTICS' not in before
    a.output=io.StringIO(); line('\nD122 DIAGNOSTICS after primary results; exploratory, verdict unchanged.')
    line('primary output sha256',a.sha(path),'SUPPLEMENT.md',a.sha('SUPPLEMENT.md'),'supplement.py',a.sha('supplement.py'))
    f=a.identity('supp_start'); assert a.sha('analyze.py')=='287c82d59cd7283824f8b12585bc90ebe3dce83c00ea23180dfa09b86e0e593b'
    assert a.sha('lexicon.tsv')=='ca812bed74f03a36915636b733bc9c205f48732b386c9829697d707578ec7eb4'
    a.m=a.load(threads=1); a.zero=a.load(threads=1); a.zero.W[a.H+'.o'].zero_(); a.W=a.m.W
    assert a.m.embed.device.type=='cpu' and t.get_num_threads()==1
    a.N,a.T,a.DOT=a.m.encode('\n~。'); a.resample=a.boot(a.R)
    with open('lexicon.tsv') as src: fr=[(r[2:7],*r[7:]) for r in list(csv.reader(src,delimiter='\t'))[1:]]
    with open('cells.tsv') as src: table={r['order']:r for r in csv.DictReader(src,delimiter='\t') if r['gap']=='short' and r['repeat']=='0'}
    synthetic(fr,table); cross_check(fr); natural(json.loads(a.PAGES.read_text()))
    for key in ['group_write_patch','K0','K1','K_shap_sum','NT_gap']: line('CHECK',key,'PASS',f'{a.errors[key]:.3e}')
    line('supplement stock API and zero-O comparisons',a.checked['verified_pages'],'rows; worst check',f'{max(a.errors.values()):.3e}')
    assert a.identity('supp_end')==f and path.read_bytes()==before
    line('DIAGNOSTICS GATES PASS hashes unchanged. D122 PARTIALLY SUPPORTED 1/5; no new votes.')
    with path.open('a') as out: out.write(a.output.getvalue())
    print('Supplement complete, checks passed.',a.checked['verified_pages'],'rows.')

if __name__=='__main__': main()
