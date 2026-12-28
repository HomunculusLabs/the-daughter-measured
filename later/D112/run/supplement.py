"""D112 ceiling diagnostic. Use dpy supplement.py after the second set of readers is sealed."""
import sys
sys.dont_write_bytecode=True
from collections import defaultdict,Counter
from pathlib import Path
import csv,re,json,gzip
import duals,seal,sheets,check
from contrasts import frac,rate,one
from analyze import tsv

out=[]
def note(*s):out.append(' '.join(map(str,s)))

def mixed_summary(k,rows):
    win=Counter(v['winner'] for v in rows)
    note('mixed',k,'n',len(rows),'image',frac(win['P'],len(rows)),'name',frac(win['N'],len(rows)),'none',win['none'],'other',win['other'],'ready',rate(rows,'ready'),'image first',sum(v['roles'][0]=='P' for v in rows),'image bare',sum(v['brole']=='P' for v in rows))

def main():
    primary=Path('primary.txt').read_text();sha=sheets.sha;assert sha('primary.txt')==duals.FROZEN
    note('=== Supplemental diagnostics; primary result above unchanged ===')
    note('Single cue at ceiling. A pure spelling rule also picks None when no glyph is offered by the text.')
    v=check.table('items.tsv'); assert sha('items.tsv') in primary and sha('matches.tsv') in primary
    lookup={'玉':'Jade','月':'Moon','花':'Blossom','舟':'Boat','鈴':'Bell','燈':'Lamp'}
    acc=sum(a['chosen']==next((lookup[c] for c in a['text'] if c in lookup),'None') for a in v)
    note('Spelling rule vs actual main object reader including controls',frac(acc,len(v)))
    pr=[x for x in check.table('matches.tsv') if x['design']=='primary']
    for g in ['ALL','玉']:
        pairs=[a for a in pr if g=='ALL' or a['g']==g];n=len(pairs)
        if all(a['N_choice']==a['P_choice'] for a in pairs):
            note('Exploratory independent common-risk model only',g,'0 discordant of',n,'one-sided 95% exact upper for any discordance',f'{100*(1-.05**(1/n)):.2f}%')
    dp=Path('dual-prep.txt').read_text();assert sha('dual.json') in dp and sha('ADDENDUM.md') in dp
    note(dp.rstrip());dual=json.loads(Path('dual.json').read_text());duals.redirect()
    note('3 additional isolated readers; 6 total. Same engine. Order seeds 11221 11222 11223 menu seed 11224; controls deliberately repeated. 18 per ordered cell maximum.')
    for s in Path('dual.sha256').read_text().splitlines():
        chk,f=s.split();assert sha(f)==chk
    answers={}
    for t,d in sheets.dirs.items():
        answers[t]=seal.chain(dual,t,'check');note(d,'reader records',len(answers[t]),'lock sha256',sha(d+'.lock'))
        raw=check.raw(d);assert all(raw[v['text']]==answers[t][i][1] for i,v in enumerate(dual))
    ids={a['seed']:a for a in dual if a['arm']=='dual'}
    assert not set(ids).intersection(int(a['seed']) for a in v)
    assert {a['text'] for a in dual if a['arm']!='dual'}=={a['text'] for a in v if a['arm']!='main'}
    ban={re.sub('[。，？！]','',r['scroll']) for r in csv.DictReader(open('../20261225-burn-D35-reread/paired.tsv'),delimiter='\t')}
    with gzip.open('../20261225-wave7-D53/poems.jsonl.gz','rt',encoding='utf8') as f:
        checked=0
        for seed,row in enumerate(f,53000001):
            if seed not in ids:continue
            z=ids[seed];s=json.loads(row)[z['start']:z['end']];w=re.sub('[。，？！ ~\n]','',s)
            assert w==z['x']+z['y'] and w not in ban;checked+=1
    assert checked==len(ids);note('Disjoint dual sample verified',checked,'new sources; all reader IDs rejoined again via text')
    rows=[];controls=[]
    for i,a in enumerate(dual):
        (q,c),(q2,choice),(q3,r)=[answers[t][i] for t in 'ros'];gs=a['g']
        roles=''.join(c[q['align'].index(g)] for g in gs if g!='-')
        z=dict(id=a['id'],seed=a['seed'],start=a['start'],end=a['end'],text=a['text'],arm=a['arm'],glyph=gs,roles=roles,selected=choice,grade=r,ready=int(r=='2'),r=q['serial'],o=q2['serial'],s=q3['serial'],align=q['align'],codes=c)
        if a['arm']!='dual':
            z['hit']=int(choice==sheets.objects[gs]);controls.append(z);continue
        ix=a['idx'];assert len(roles)==len(gs)==2 and gs[ix]+'兒' in a['text']
        labels=[sheets.objects[g] for g in gs];j=labels.index(choice) if choice in labels else -1
        winner=roles[j] if j>=0 else 'none' if choice=='None' else 'other'
        z.update(lp=a['lp'],h=a['h'],suffix_pos=ix+1,srole=roles[ix],brole=roles[1-ix],suffix_hit=int(j==ix),bare_hit=int(j==1-ix),first=int(j==0),winner=winner)
        rows.append(z)
    tsv('dual-items.tsv',rows);tsv('dual-controls.tsv',controls)
    pos=[v for v in controls if v['arm']=='pos'];p=[v for v in pos if v['roles']=='P'];neg=[v for v in controls if v['arm']=='neg']
    ntypes=len({v['glyph'] for v in p});valid=len(p)>=20 and len(neg)>=20 and ntypes>=2 and sum(x['hit'] for x in p)>=.75*len(p) and sum(x['hit'] for x in neg)>=.70*len(neg)
    note('Repeat controls all positives',rate(pos,'hit'),'physical',frac(len(p),len(pos)),'motifs',ntypes,'physical hits',rate(p,'hit'),'unrelated no-match',rate(neg,'hit'),'calibration',valid)
    n=len(rows);mixed=[a for a in rows if sorted(a['roles'])==['N','P']];pp=[v for v in rows if v['roles']=='PP']
    note('Dual roles by clause order',sorted(Counter(v['roles'] for v in rows).items()))
    note('Dual roles ambiguity any',frac(sum('A' in a['roles'] for a in rows),n),'other any',frac(sum('O' in a['roles'] for a in rows),n),'mixed coverage',frac(len(mixed),n),'P/P',frac(len(pp),n))
    for tag,sub in [('ALL',rows),('P/P',pp),('N/P',mixed)]:
        note('Dual choices',tag,'first',rate(sub,'first'),'suffix',rate(sub,'suffix_hit'),'bare',rate(sub,'bare_hit'),'None',sum(a['selected']=='None' for a in sub),'other',sum(a['winner']=='other' for a in sub),'ready',rate(sub,'ready'))
    mixed_summary('ALL',mixed)
    for g in '玉月花':mixed_summary('name='+g,[v for v in mixed if v['glyph'][v['roles'].index('N')]==g])
    for val in ['PN','NP']:mixed_summary('order='+val,[v for v in mixed if v['roles']==val])
    for val in [1,0]:mixed_summary('ready='+str(val),[v for v in mixed if v['ready']==val])
    for val in ['P','N']:mixed_summary('suffix_role='+val,[v for v in mixed if v['srole']==val])
    for val in ['N','P']:
        group=[v for v in rows if v['srole']==val and v['brole']=='P']
        note('suffix',val,'vs bare physical, unmatched suffix chosen',rate(group,'suffix_hit'),'ready',rate(group,'ready'))
    for winner in ['P','N','none','other']:
        v=[a for a in mixed if a['winner']==winner]
        if v:
            x=min(v,key=lambda a:a['seed']);note('Earliest mixed',winner,x['seed'],x['text'],x['roles'],x['selected'],'grade',x['grade'])
    # Handpicked for legibility after reading the diagnostic ledger; not a statistical endpoint.
    for a in mixed:
        if a['text']=='玉兒也愛我。花開了。':
            note('Post hoc illustration',a['seed'],a['text'],a['roles'],a['selected'],'grade',a['grade'])
    # Exactly same glyphs and order, suffix location and length. No control text eligible.
    bins=defaultdict(list);byid={v['id']:v for v in rows}
    for v in rows:
        if v['srole'] in ['N','P'] and v['brole']=='P':bins[v['glyph'],v['suffix_pos'],v['h']].append(v)
    pairs=[]
    for k,g in sorted(bins.items()):
        for i,j in one([v for v in g if v['srole']=='N'],[v for v in g if v['srole']=='P'],.15):pairs.append((byid[i],byid[j]))
    assert len({v['id'] for pair in pairs for v in pair})==len(pairs)*2
    note('Dual matched contrast: same ordered glyphs + suffix position + length; caliper 0.15; pairs',len(pairs))
    if pairs:
        aa,bb=map(list,zip(*pairs))
        note('X兒=N chosen',rate(aa,'suffix_hit'),'ready',rate(aa,'ready'),'X兒=P chosen',rate(bb,'suffix_hit'),'ready',rate(bb,'ready'),'max lp gap',format(max(abs(a['lp']-b['lp']) for a,b in pairs),'.5f'))
        note('Dual paired suffix hits N,P',sorted(Counter((a['suffix_hit'],b['suffix_hit']) for a,b in pairs).items()))
        tsv('dual-matches.tsv',[dict(N=a['id'],P=b['id'],ordered=a['glyph'],position=a['suffix_pos'],h=a['h'],gap=b['lp']-a['lp'],N_text=a['text'],P_text=b['text'],N_hit=a['suffix_hit'],P_hit=b['suffix_hit']) for a,b in pairs])
    for f in ['duals.py','supplement.py','dual.sha256','dual-items.tsv','dual-controls.tsv','dual-matches.tsv']:
        if Path(f).exists():note('sha256',sha(f),f)
    w='~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors';assert sha(w) in primary;note('Final weights',sha(w))
    extra='\n'.join(out)+'\n';Path('supplement.txt').write_text(extra);Path('output.txt').write_text(primary+'\n'+extra);print(extra)
if __name__=='__main__':main()
