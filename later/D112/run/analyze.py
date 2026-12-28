"""D112. Run dpy analyze.py in this folder after sealing three isolated reader tasks.
Reproduce inputs using dpy prep.py (existing files are compared), sheets re-rendered
in memory via seal. No reader calls in this code. No package dependencies.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json,csv,gzip,re,hashlib
from collections import Counter,defaultdict
from statistics import mean
from sheets import dirs,objects,sha,lex,sheets
from seal import chain
from contrasts import match,report,power,rate,frac

out=[]
def note(*ss):
    out.append(' '.join(map(str,ss)))

def tsv(name,vs):
    with open(name,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=vs[0].keys(),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(vs)

def audit_inputs(panel):
    pre=Path('prep.txt').read_text()
    note(pre.rstrip());assert sha('panel.json') in pre and sha('PREREG.md') in pre and sha('poem.txt') in pre
    assert sha('sheets.sha256')=='71f762e61a68d3617aeb94b460fb5d349e090e208c6e12c1303c8b6d627c6f92'
    for s in Path('sheets.sha256').read_text().splitlines():
        chk,f=s.split();assert sha(f)==chk
    note('Source validation (all drawn excerpts)')
    src=Path('../20261225-wave7-D53/poems.jsonl.gz');prev=Path('../20261225-burn-D35-reread/paired.tsv');assert sha(src) in pre and sha(prev) in pre
    old={re.sub('[。，？！]','',r['scroll']) for r in csv.DictReader(prev.open(),delimiter='\t')}
    selected={a['seed']:a for a in panel};assert len(selected)==len(panel)==len({v['x']+v['y'] for v in panel})
    arr=Counter();seen=set();changed=0
    with gzip.open(src,'rt',encoding='utf8') as f:
        for seed,line in enumerate(f,53000001):
            if seed not in selected: continue
            s=json.loads(line);v=selected[seed];a,b=v['start'],v['end'];excerpt=s[a:b]
            assert s[a-1] in '。，？！\n ~'
            spans=re.fullmatch(r'([\u3400-\u9fff]{3,7})([。，？！\n ])(?:[。，？！\n ]*)([\u3400-\u9fff]{3,7})([~。，？！\n ])',excerpt)
            assert spans,(seed,excerpt)
            x,m,y,r=spans.groups();t=x+(m if m in '？！。,'+'，' else '。')+y+(r if r in '？！' else '。')
            assert v['text']==t and x==v['x'] and y==v['y'] and len(x+y)==v['h'] and 8<=v['h']<=12 and x+y not in old
            assert ''.join(z for z in t if z in '玉月花舟鈴燈')==v['g'].strip('-')
            assert v['strict']==int(len(x)==len(y) and 4<=len(x)<=7 and len(set(x+y))==len(x+y))
            arr.update([x,y]);seen.add(seed);changed+=int(excerpt!=t)
    assert seen==set(selected) and max(arr.values())<=3
    note('verified offsets, unchanged Chinese, disjoint from prior scrolls',f'{len(seen)}/{len(panel)}','rendered boundaries changed vs raw incl extra spaces/stanza signs',changed)
    note('Eligible: adjacent 3–7 Han per clause; 8–12 total. Strict D35-like subset equal 4–7, no repeat; not targeting original recipe prevalence.')
    note('Sampling blocks 20 desired suffix vs suffix then 36 vs bare per glyph, 56 total, maximum per-clause reuse 3. Main 0.15 nat/character; tighter 0.075.')
    for name in ('PREREG.md','prep.py','sheets.py','sheets.sha256','seal.py','contrasts.py','analyze.py'):note('sha256',sha(name),name)
    note('Readers: 3 fresh Astra gpt-6.3-astra sessions, one task each; 2 simultaneous maximum. 6 scroll motifs + no match; 7 options reshuffled on every row. Seeds 11211 11212 11213, menus 11214.')
    ans={}
    for t,d in dirs.items():
        ans[t]=chain(panel,t,'check');note(d,'rows',len(ans[t]),'lock sha256',sha(d+'.lock'))
    orders=[]
    for i,v in enumerate(panel):
        assert i+1==v['id']
        (q,s),(q2,k),(q3,r)=[ans[j][i] for j in 'ros'];orders.append(tuple(q2['menu']))
        v.update(role_serial=q['serial'],obj_serial=q2['serial'],read_serial=q3['serial'],role_string=q['align'],codes=s)
        v['role']=s[q['align'].index(v['g'])] if v['arm']!='neg' else '-'
        v['suffix']=int(v['g']+'兒' in v['text']);v['chosen']=k;v['target']=objects[v['g']]
        v['position']=q2['menu'].index(v['target'])+1
        v['hit']=int(k==v['target']);v['none']=int(k=='None');v['other']=int(k!='None' and k!=v['target'])
        v.update(grade=int(r),ready=int(r=='2'),sense=int(r!='0'))
    note('unique menu orders',len(set(orders)),'positions of selector incl negative None',sorted(Counter(v['position'] for v in panel).items()))
    note('Each page validated serial, echoed aligner, code vocabulary and row count. Grades 2 ready; 1 almost; 0 broken.')

def control(panel):
    pos=[v for v in panel if v['arm']=='pos'];physical=[v for v in pos if v['role']=='P'];neg=[v for v in panel if v['arm']=='neg']
    note('\nControls | lexical candidates, never paired')
    for g in '玉月花舟鈴燈':
        v=[a for a in pos if a['g']==g];p=[a for a in v if a['role']=='P']
        note(g,'positive assigned',rate(v,'hit'),'P-confirmed',frac(len(p),len(v)),'P-confirmed hits',rate(p,'hit'))
    note('All positive hits',rate(pos,'hit'),'P-confirmed',frac(len(physical),len(pos)),'P-confirmed hits',rate(physical,'hit'),'motifs',len({v['g'] for v in physical}))
    note('Unrelated no-match',rate(neg,'none'),'false assignment',rate(neg,'other'))
    good=len(physical)>=20 and len(neg)>=20 and len({v['g'] for v in physical})>=2 and sum(v['hit'] for v in physical)>=.75*len(physical) and sum(v['none'] for v in neg)>=.70*len(neg)
    note('minimum 20 each, 2 motifs, thresholds 75% and 70%:',good)
    return good

def coverage(main,pairs):
    note('\nCoverage: N name, P physical, A ambiguous, O other. Only N/P participate. Rates conditional on enrichment.')
    used={a['id'] for p in pairs for a in p}
    for key in ['ALL','玉','月','花']:
        items=[a for a in main if key=='ALL' or a['g']==key];rows=[v for v in items if v['role'] in ('N','P')]
        got=[a for a in items if a['id'] in used];cnt=Counter(v['role'] for v in items)
        note('coverage',key,'n',len(items),'N P A O',*(cnt[k] for k in 'NPAO'),'ambiguous',frac(cnt['A'],len(items)),'held out',frac(cnt['A']+cnt['O'],len(items)),'N or P',frac(len(rows),len(items)),'matched of N/P',frac(len(got),len(rows)),'matched overall',frac(len(got),len(items)),'unmatched N/P',len(rows)-len(got),'strict',rate(items,'strict'))
        for label,c in [('X兒',1),('bare',0)]:
            sub=[v for v in items if v['suffix']==c];co=Counter(v['role'] for v in sub)
            note(key,label,'n',len(sub),'N P A O',*(co[k] for k in 'NPAO'),'N',frac(co['N'],len(sub)),'P',frac(co['P'],len(sub)),'hits',rate(sub,'hit'))
        for k in 'NPAO':
            sub=[v for v in items if v['role']==k];note(key,k,'hit',rate(sub,'hit'),'none',rate(sub,'none'),'other',rate(sub,'other'),'ready',rate(sub,'ready'),'matched',frac(sum(v['id'] in used for v in sub),len(sub)))
        note(key,'all glyphs hit',rate(items,'hit'),'grade counts 0 1 2',*(sum(a['grade']==i for a in items) for i in range(3)))
    note('Glyph-only recovery picking corresponding label for every main item',frac(len(main),len(main)),'both roles trivially 100%, P-N +0.0 pp; not blinded accuracy.')

def examples(main,pairs):
    def cite(tag,v):note(tag,v['g'],v['role'],'seed',v['seed'],'id',v['id'],v['text'],'grade',v['grade'],'choice',v['chosen'])
    for k in 'NPAO':
        rows=[v for v in main if v['g']=='玉' and v['role']==k]
        if rows: cite('earliest jade',min(rows,key=lambda v:v['seed']))
    for g in '玉月花':
        for side in (1,-1):
            q=[(a,b) for a,b in pairs if a['g']==g and a['ready'] and b['ready'] and (b['hit']-a['hit'])==side]
            if not q:note(g,'no both-ready discordances in direction',side);continue
            for v in min(q,key=lambda ab:min(a['seed'] for a in ab)):cite('both-ready earliest discordance',v)

def main():
    panel=json.loads(Path('panel.json').read_text());audit_inputs(panel)
    m=[v for v in panel if v['arm']=='main'];ctrl=control(panel)
    pairs=match(m);coverage(m,pairs)
    note('\nMatched design | 95% item sensitivity intervals, 20000 draws within glyph, seed 11227. Exact two-sided sign on discordant pairs.')
    note('Required loss >=20 pp, p<0.05, >=30 pairs pooled or >=15 jade; retention >=50% ready N and ready N-P lower >-15 pp.')
    for n in [30,60]:note('power at',n,'P-only .50 N-only .10',f'{power(n,.5,.1):.5f}','false positive .30/.30',f'{power(n,.3,.3):.5f}')
    verdict=report('POOLED',pairs,note,ctrl,30)
    for g in '玉月花':
        local=report(g,[p for p in pairs if p[0]['g']==g],note,ctrl,15 if g=='玉' else None)
        if g=='玉':jade=local
    alts={'primary':pairs,'tight':match(m,.075),'suffix-fixed':match(m,plus=('suffix',)),'shape-fixed':match(m,plus=('l','r'))}
    ledger=[]
    for tag,ps in alts.items():
        if tag!='primary':report(tag,ps,note,ctrl,None)
        for i,(a,b) in enumerate(ps,1):
            ledger.append(dict(design=tag,pair=i,g=a['g'],h=a['h'],gap=b['lp']-a['lp'],N=a['id'],P=b['id'],N_seed=a['seed'],P_seed=b['seed'],N_text=a['text'],P_text=b['text'],N_choice=a['chosen'],P_choice=b['chosen'],N_ready=a['ready'],P_ready=b['ready'],N_er=a['suffix'],P_er=b['suffix']))
        if tag=='suffix-fixed':
            for s in [1,0]:report('same X兒' if s else 'same bare',[p for p in ps if p[0]['suffix']==s],note,ctrl,None,False)
    note('\nExamples (rendered with D35 boundary conventions):');examples(m,pairs)
    tsv('items.tsv',panel)
    if ledger:tsv('matches.tsv',ledger)
    for f in ['items.tsv','matches.tsv']:
        if Path(f).exists():note('sha256',sha(f),f)
    w=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors');assert sha(w) in Path('prep.txt').read_text()
    note('Weights at analysis end',sha(w));note('D112 conclusion',verdict,'; jade',jade)
    s='\n'.join(out)+'\n';Path('output.txt').write_text(s);print(s,end='')
if __name__=='__main__':main()
