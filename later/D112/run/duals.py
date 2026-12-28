"""Second, masked reading: D112 diagnostic after main. Use the same prompt rendering code."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from collections import defaultdict,Counter
import csv,gzip,json,re
import sheets as sh
import seal as sl

FROZEN='3e440eabc4fde85c58361028bd2034dda76dbfc115dc9c3716b3ab3fe4ef13cc'
def redirect():
    sh.dirs.update(r='ash',o='larch',s='willow');sh.seeds.update(r=11221,o=11222,s=11223)
    # same page renderer and orders, with fresh menu RNG only for this diagnostic
    sh.plan=sl.plan=second_plan

base_plan=sh.plan
def second_plan(panel,t):
    import random
    rnd=random.Random(11224)
    for q in base_plan(panel,t):
        menu=list(sh.objects.values());rnd.shuffle(menu);q['menu']=menu
        if t=='o':q['line']=q['line'].rsplit('\t',1)[0]+'\t'+' / '.join(menu)
        yield q

def prepare():
    import prep as p
    assert sh.sha('primary.txt')==FROZEN and sh.sha(p.W)==p.expected
    p.note('D112 supplementary diagnostic | 2026-12-27 after main, not a second vote. Primary SHA256',FROZEN)
    p.note('ADDENDUM.md SHA256',sh.sha('ADDENDUM.md'));p.note('weights before',p.sha(p.W))
    primary=json.loads(Path('panel.json').read_text());used={a['seed'] for a in primary};controls=[a for a in primary if a['arm']!='main']
    ban={re.sub('[。，？！]','',r['scroll']) for r in csv.DictReader(p.prev.open(),delimiter='\t')}
    seen=set();pool=[]
    with gzip.open(p.D,'rt',encoding='utf8') as f:
        for seed,line in enumerate(f,p.START):
            if seed in used:continue
            s=json.loads(line)
            if '兒' not in s or sum(c in s for c in p.focal)<2:continue
            sp=list(p.closed.finditer(s))
            for a,b in zip(sp,sp[1:]):
                if '~' in s[a.end(1):b.start()]:continue
                x,y=a[1],b[1];full=x+y;ns=len(full)
                if not (3<=len(x)<=7 and 3<=len(y)<=7 and 8<=ns<=12) or full.count('兒')!=1:continue
                if full in ban or full in seen:continue
                if not re.fullmatch('[\u3400-\u9fff]+',full) or re.search(r'(.)\1',x) or re.search(r'(.)\1',y):continue
                if len({z[j:j+2] for z in (x,y) for j in range(len(z)-1)})!=ns-2:continue
                t=x+(a[2] if a[2] in '，。？！' else '。')+y+(b[2] if b[2] in '。？！' else '。')
                if '歲月' in t or '年月' in t:continue
                gs=[''.join(z for z in part if z in p.motifs) for part in (x,y)]
                if not all(len(g)==1 and g in p.focal for g in gs) or gs[0]==gs[1]:continue
                idx=0 if gs[0]+'兒' in x else 1 if gs[1]+'兒' in y else -1
                if idx<0:continue
                seen.add(full)
                pool.append(dict(seed=seed,start=a.start(),end=b.end(),x=x,y=y,h=ns,text=t,g=''.join(gs),idx=idx,cue=int(bool(set((x,y)[idx])&p.address)),arm='dual'))
    with p.torch.inference_mode():
        m=p.load(threads=1);assert p.torch.get_num_threads()==1;p.score(m,pool)
    groups=defaultdict(list);lc=Counter(z for a in controls for z in [a['x'],a['y']])
    for a in pool:groups[a['g'],a['idx']].append(a)
    panel=[]
    for g in sorted(i+j for i in p.focal for j in p.focal if i!=j):
        for idx in (0,1):
            eligible=groups[g,idx];n=0
            for v in sorted(eligible,key=lambda a:(-a['cue'],-a['lp'],a['seed'])):
                if n>=18:break
                if v['seed'] in used or max(lc[v['x']],lc[v['y']])>=3:continue
                n+=1;used.add(v['seed']);panel.append(v);lc.update([v['x'],v['y']])
            p.note('Dual glyphs',g,'suffix in clause',idx+1,'eligible',len(eligible),'selected',n)
    p.note('Dual distinct seeds (zero primary or D35 scroll overlap)',len(panel),'repeated anchors',len(controls),'max clause use',max(lc.values()))
    panel.extend(controls)
    for i,v in enumerate(panel,1):v['id']=i
    p.frozen('dual.json',json.dumps(panel,ensure_ascii=False,indent=1)+'\n');p.note('dual.json sha256',sh.sha('dual.json'))
    p.note('weights after',sh.sha(p.W));assert sh.sha(p.W)==p.expected
    p.frozen('dual-prep.txt','\n'.join(p.log)+'\n');return panel

def make(panel):
    redirect();lines=[]
    for t,name in sh.dirs.items():
        d=Path(name);d.mkdir(exist_ok=False)
        for f,s in sh.sheets(panel,t):
            path=d/f;path.write_text(s);lines.append(f'{sh.sha(path)}  {path}')
    Path('dual.sha256').write_text('\n'.join(lines)+'\n');print('Frozen files',len(lines),'manifest SHA256',sh.sha('dual.sha256'))

if __name__=='__main__':
    if sys.argv[1:2]==['seal']:
        redirect();v=json.loads(Path('dual.json').read_text())
        for t in sys.argv[2:] or 'ros':
            a=sl.chain(v,t,'lock'); print(sh.dirs[t],len(a),'rows sealed SHA256',sh.sha(sh.dirs[t]+'.lock'))
    else:
        v=prepare()
        if 'prepare-only' not in sys.argv:make(v)
