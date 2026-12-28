"""Artifact consistency tests (not an independent review). Run via dpy verify.py."""
from pathlib import Path
import csv,gzip,hashlib,math,re,statistics
from contextlib import redirect_stdout
from collections import Counter


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def table(path):
    with open(path,encoding='utf8',newline='') as f:return list(csv.DictReader(f,delimiter='\t'))

def txt(path):return Path(path).read_text(encoding='utf8')

def chk(x,why):
    if not x:raise AssertionError(why)

def get(lines,start):
    xs=[s for s in lines if s.startswith(start)]
    chk(len(xs)==1,(start,len(xs)))
    return xs[0]

def match(hay,needle):chk(needle in hay,needle)

def check_phase(key,offset,message):
    base=key=='anchor'
    arms=['intact','table','m0','m1','ptr']
    cues=['歲','夜','年','我是']
    rows=table(key+'-poems.tsv')
    chk(len(rows)==4000,'length')
    dct={int(row['seed']):row for row in rows}
    chk(list(dct)==list(range(offset,offset+4000)),key+' seed order')
    actual={}
    total=Counter()
    for arm in arms:
        file=Path('../20261224-wave4-D37/corpus-'+arm+'.txt.gz') if base else Path('fresh-'+arm+'.txt.gz')
        match(full,digest(file))
        with gzip.open(file,'rt',encoding='utf8') as f:pages=[x.rstrip('\n').replace('⏎','\n') for x in f]
        chk(len(pages)==4000,key+' page count')
        if arm=='intact':actual=dict(zip(dct,pages))
        for row,line in zip(rows,pages):
            chk(len(line)==81 and line[0]=='~' and '＊' not in line,'poem format')
            for cue in cues:
                n=line[:-1].count(cue)
                hits=line.count(cue+'月')
                chk(n==float(row['free_'+arm+'_'+cue+'_n']),'cue denominator')
                chk(hits==float(row['free_'+arm+'_'+cue+'_月']),'successor')
                total[arm,cue,'n']+=n
                total[arm,cue,'月']+=hits
    def den(a,c):return total[a,c,'n']
    n=sum(den('intact',c) for c in cues)
    on=get(message,'pool n=')
    match(on,'pool n='+str(n)+' ')
    fixed={};free={}
    for arm in arms:
        direct=0.
        for row in rows:
            bycue=sum(float(row['sum_'+c+'_'+arm]) for c in cues)
            chk(abs(bycue-float(row['sum_pool_'+arm]))<1e-11,'per-cue sum')
            direct+=bycue
        fixed[arm]=100*direct/n
        free[arm]=100*sum(den('intact',c)*total[arm,c,'月']/den(arm,c) for c in cues)/n
        match(on,f'{arm} {fixed[arm]:.2f}%')
        if arm!='intact':match(on,f'{arm} {fixed[arm]:.2f}% loss {100*(1-fixed[arm]/fixed["intact"]):.1f}%')
        desc=get(message,arm+' 歲 ')
        for c in cues:match(desc,f'{c} {total[arm,c,"月"]}/{den(arm,c)}')
        match(desc,f'weighted {free[arm]:.2f}%')
        match(desc,f'loss {100*(1-free[arm]/free["intact"]):.1f}%')
    print(key,'all written counts from decoded poems, all pooled means, losses, weighted rates PASS')
    for c in ['歲','年']:
        swap=table(key+'-swap-'+c+'.tsv')
        keys={(int(t['seed']),int(t['position'])) for t in swap}
        chk(len(keys)==len(swap)==(2000 if base else den('intact',c)),c+' site count')
        chk(all(actual[k][i]==c for k,i in keys),c+' site mapping')
        p={j:statistics.fmean(float(r[j]) for r in swap) for j in ['SS','SY','YS','YY','cut_current']}
        d={j:math.log(p[j]/(1-p[j])) for j in p}
        f=50*((d['SS']-d['SY'])+(d['YS']-d['YY']))/(d['SS']-d['YY'])
        a=p['SS'] if c=='歲' else p['YY']
        after=get(message,'After '+c+' ')
        match(after,f'learned share {f:.1f}%')
        match(after,f'current-only loss {100*(1-p["cut_current"]/a):.1f}%')
        if not base:
            fullp=math.fsum(float(r['sum_'+c+'_intact']) for r in rows)/den('intact',c)
            chk(abs(a-fullp)<1e-12,'hybrid identity vs whole site average')
    pairs=table(key+'-pairs.tsv')
    chk(all(int(r['reads'])>=200 and float(r['full'])>=.1 for r in pairs),'pair rule')
    median=statistics.median(float(r['loss_table']) for r in pairs)
    match(get(message,'S7 qualifying'),f'targets {len(pairs)} median loss {median:.1f}%')
    print(key,'S7 pair threshold + median, swap contexts, hybrid effects, learned logit shares PASS')
    return actual


def check_panel(actual):
    donors=table('donors.tsv'); keys=table('donor-sites.tsv')
    chk(len(keys)==256,'donor sites')
    chk(all(actual[int(r['seed'])][int(r['position'])]=='歲' for r in keys),'donor targets')
    chk(len(set(r['donor'] for r in donors))==len(donors),'duplicate donor')
    chk(donors[0]['donor']=='歲' and donors[1]['donor']=='noProjection','panel order')
    cfg=Path('~/Projects/daughter-eim1/weights/daughter-eim1/config.json')
    import json
    chars={c for c in json.loads(txt(cfg))['vocab'] if '\u4e00'<=c<='\u9fff'}
    chk(set(r['donor'] for r in donors)==chars|{'noProjection'},'donor completeness')
    for row in donors:
        x=statistics.fmean(float(r[row['donor']]) for r in keys)
        chk(abs(x-float(row['full']))<1e-12,'donor mean')
        if row['donor']!='noProjection':chk(abs(float(row['projected_norm'])-float(donors[0]['projected_norm']))<1e-12,'length')
    for arm in ['bare','full']:
        x,y,*d=[100*float(r[arm]) for r in donors]
        beaten=sum(z<x for z in d)
        med=statistics.median(d)
        match(full,f'{arm} identity {x:.3f}% deleted {y:.3f}% median donor {med:.3f}% advantage {x-med:+.3f} pp beats {beaten}/{len(d)}')
    print('All donor identities, norms, site correspondences, full means, both ranks PASS')


def check_doc():
    note=txt('brief.md');line=txt('index_line.txt')
    chk(note.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# '),'frontmatter/title')
    for name in ['Verified','What it means','Open questions']:match(note,'\n## '+name+'\n')
    chk(len(line.splitlines())==1,'index line')
    verdict=get(full.splitlines(),'D37-repl VERDICT ').split()[-1]
    for name,doc in [('brief',note),('index',line)]:
        match(doc,verdict)
        tokens=re.findall(r'[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?',doc)
        for t in tokens:match(full,t)
        print(name,'numeric tokens',len(tokens),'all present in output.txt; verdict',verdict)
    print('All machine checks passed. Independent review not performed here.')

full=txt('output.txt')
with open('verify.txt','w',encoding='utf8') as f, redirect_stdout(f):
    for p in ['PREREG.md','~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors']:
        h=digest(p)
        for k in ('ANCHOR START','RUN END'):
            chk(any(z.startswith(k) and h in z for z in full.splitlines()),p+' hash')
        print(p,h,'PASS')
    for p in ['analyze.py','anchor_raw.py','engine.py','setup_d37.py','measures.py','contrasts.py','anchor-stats.pt','fresh-stats.pt']:match(full,digest(p))
    for p in ('anchor.log','fresh.log','poem.txt'):match(full,txt(p))
    print('Code, statistics, transcripts and ritual text match output PASS')
    a,t=full.split('\nFRESH on ',maxsplit=1)
    check_phase('anchor',3700001,a.splitlines())
    pages=check_phase('fresh',174392001,t.splitlines())
    check_panel(pages)
    check_doc()
print(txt('verify.txt'))
