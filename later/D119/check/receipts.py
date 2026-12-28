"""Local evidence audit. Run under dpy after replay.py. Does not import sibling code."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json, re, hashlib, ast, itertools, math, collections
from contextlib import redirect_stdout
here=Path.cwd()
assert here.name=='20261227-burn-D119-v'
orig=here.parent/'20261227-burn-D119'
file=lambda n:(orig/n).read_text(encoding='utf-8')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
text=file('output.txt'); lines=['']+text.splitlines()
rep=json.loads(Path('replay.json').read_text())
replay=Path('output.txt').read_text().partition('=== RECEIPT AUDIT ===')[0]
assert 'REPLAY COMPLETE' in replay and 'D119 PARTIALLY SUPPORTED 2/4' in replay
counter=collections.Counter(); issues=[]; seen=set();total=0

def check(num,tag,pred,got):
    global total
    counter[tag]+=1;total+=len(pred);seen.add(num)
    if list(pred)!=list(got):issues.append((num,tag,pred,got))

def digest_check():
    wd=Path('~/Projects/daughter-eim1/weights/daughter-eim1')
    print('Source hashes and registration order')
    for p in sorted(orig.iterdir()):print(p.name,sha(p),'mtime_ns',p.stat().st_mtime_ns)
    assert (orig/'PREREG.md').stat().st_mtime < (orig/'analyze.py').stat().st_mtime < (orig/'poem.txt').stat().st_mtime < (orig/'SUPPLEMENT.md').stat().st_mtime < (orig/'relay.py').stat().st_mtime < (orig/'output.txt').stat().st_mtime < (orig/'brief.md').stat().st_mtime
    assert len(lines)==1208
    base={p.name:sha(p) for p in [wd/'model.safetensors',wd/'config.json',orig/'PREREG.md',orig/'analyze.py']}
    assert base['model.safetensors'] in replay and base['PREREG.md']=='a67a8e17cd415961978daebecef571690c934506c179a889442040426e3098a7'
    for n in (1,1060,1064,1206):
        digests=ast.literal_eval(lines[n][lines[n].index('{'):]); expected=dict(base)
        if n>1060: expected.update({s:sha(orig/s) for s in ('SUPPLEMENT.md','relay.py')})
        assert digests==expected
    main=text.split('\nmain-only log sha256 ')[0]; mhash=hashlib.sha256(main.encode()).hexdigest()
    assert mhash in file('SUPPLEMENT.md') and lines[1063].endswith(mhash)
    print('D119 main-only digest verified',mhash,'pre/post code, model, config, PREREG, supplement hashes agree:',base)
    print('verifier sha256 prereg',sha(here/'PREREG.md'),'replay',sha(here/'replay.py'),'receipts',sha(here/'receipts.py'))
    assert sha(here/'PREREG.md') in replay and sha(here/'replay.py') in replay
    assert 'EXPLORATORY PASS gates, hashes unchanged; DONE' in lines[1207] and 'PASS gates, weights and preregistration unchanged; DONE' in lines[1061]
    cumulative=[float(x.split()[-1]) for x in lines if x.startswith('gate cumulative')]
    assert max(cumulative)==float(lines[1051].split()[-2])==8.881784e-16
    assert lines[1201].startswith('gate whole effect vs V0-only W patch ') and float(lines[1201].split()[-1])==1.165734e-15
    print('Original main maximum',max(cumulative),'original relay comparison',lines[1201])
    for n in (4,5,1066,1131):
        assert 'sha256=' in lines[n]
        assert lines[n].split('sha256=')[1].split()[0] in replay
    assert 'common full pages 0' in replay
    ritual=repr(file('poem.txt')[:-1]);assert ritual in lines[1059] and ritual in replay and file('poem.txt').endswith('\n')
    p72=(here.parent/'20261225-burn-D72/output.txt').read_text().splitlines()
    assert 'all n=28580' in p72[163] and p72[168].split()[-2:]==['+4.946','+0.361'] and p72[169].split()[-2:]==['+8.259','+2.451']
    assert 'D72 local/global anchor +0.361 +2.451 +4.946 +8.259' in replay
    assert 'D72 set A replay n=28580' in lines[16] and '+0.361 +2.451 +4.946 +8.259' in lines[16]
    assert [s.split()[-1] for s in lines[1054:1058]]==['PASS','PASS','MISS','MISS'] and 'D119 PARTIALLY SUPPORTED 2/4'==lines[1058]
    print('D72:164,169-170 anchors and full D119 ritual stock sample check OK. Verdict H1/H2 PASS H3/H4 MISS.')


def numeric():
    # Compare every emitted metric and interval to the independent grid; each check preserves
    # bank, stratum, condition, column order and (for paired limits) difference-before-quantile.
    def signed(seq):return ['%+.4f'%x for x in seq]
    def emitted(s):return re.findall(r'[+-]\d+\.\d{4}',s)
    def fl(arr):return list(itertools.chain.from_iterable(arr))
    for num,s in enumerate(lines):
        if not s: continue
        m=re.match(r'([AB])/(\w+) sites=',s)
        if m:
            bank,group=m.groups(); d=rep[bank][group]
            expected=['%d'%d['sites'],'%d'%d['poems'],'%.6f'%d['weight']]+signed(d['contrib'])
            check(num,'group',expected,re.findall(r'(?:sites|poems|weight)=(\d+(?:\.\d+)?)',s)+emitted(s));continue
        m=re.match(r'([AB])/(\w+) (\w+)\s+[+-]\d',s)
        if m:
            bank,group,metric=m.groups(); check(num,'cells',signed(fl(rep[bank][group][metric])),emitted(s));continue
        m=re.match(r'([AB])/(\w+) D([01]) source\+route',s)
        if m:
            bank,group,q=m.groups();d=rep[bank][group];pre='q'+q+'.'
            def points(labels):return signed([d[k][a][0] for k in labels for a in (0,1)])
            def pts(keys):return points([pre+k for k in keys])
            check(num+1,'site',pts(['S','W','SxW','Scredit','Wcredit']),emitted(lines[num+1]))
            check(num+2,'direct',pts(['iso.'+k for k in ('K','V','P','KV','KP','VP','KVP')]),emitted(lines[num+2]))
            for delta in range(4,11):
                u=lines[num+delta];route=u.split()[0];check(num+delta,'paths',pts([k+'.'+route for k in ('SW','Scredit','Wcredit','S','W')]),emitted(u))
            check(num+11,'mixture',pts(['floor','budget','condCopy','vMass','cMass','viaFloor','viaAim','viaBudget']),emitted(lines[num+11]))
            if q=='1':check(num+12,'interaction',points(['I.'+k for k in ['K','V','P','K0','K1','V0','V1']]),emitted(lines[num+12]))
            continue
        if 'paired route CIs' in s:
            bank,group=s.split()[0].split('/');d=rep[bank][group]
            ix=num+1
            while lines[ix].startswith('   '):
                rest=lines[ix].strip(); name=rest[:rest.index('  ')].strip()
                if name.startswith('('):
                    a,*b=ast.literal_eval(name);name='.'.join([('q'+str(a)) if isinstance(a,int) else a]+[k for k in b if k])
                check(ix,'route CI',signed(fl(d[name])),emitted(rest));ix+=1
            continue
        if re.match(r'[AB] D1 has',s):
            key='H2' if 'hasLF ' in s else 'dotDiff';check(num,'contrast',signed(fl(rep[s[0]]['all'][key])),emitted(s));continue
        if 'LF D1 group split;' in s:
            for delta in range(1,7):
                k,v=lines[num+delta].split();check(num+delta,'share',['%+.3f%%'%rep[s[0]][k]['share'][0]],[v])
            continue
        m=re.match(r'([AB]) H(\d) ',s)
        if m:
            bank,j=m.groups();k='past' if j=='1' else 'H'+j; ar=rep[bank]['all'][k][0]
            check(num,'score',signed(ar)+['%.4f'%((ar[2]-ar[1])/2)],emitted(s)+[s.split('=')[-1]]);continue
        m=re.match(r'([AB])/(\w+) q=(\d) (\w+)',s)
        if m:
            bank,g,q,k=m.groups();check(num,'exploratory',signed(fl(rep[bank][g]['q'+q+'.relay.'+k][:2])),emitted(s));continue
        if 'local check LF, ~' in s:
            check(num,'local check',signed([v[0] for v in rep[s[0]]['all']['query'][:2]]),emitted(s))
    missing=[(j,s) for j,s in enumerate(lines) if emitted(s) and j not in seen]
    print('Coverage of independently compared D119 result rows',dict(counter),'total rows',len(seen),'numeric fields',total)
    print('Unmapped signed metric rows',len(missing),missing[:4]);print('Mismatches at source precision',len(issues),issues[:4]);assert not issues and not missing


def claims():
    # Receipt map in D119 line numbers. In particular no matching an LF number to the ~ column,
    # a past-only result to the extra or a path credit to a single-route contrast.
    literal=re.compile(r'D\d+|L\d+H\d+|[+-]?\d+(?:\.\d+)?(?:e-?\d+)?')
    maps={'brief.md':{
        2:[2],4:[1],12:[1058],16:[2],18:[35,538,16,4,5],20:[2],22:[39],23:[40],24:[41],25:[42],
        29:[43],30:[44],31:[45],32:[46],33:[47],35:[16,546,549,550],
        43:[121,126,127,129,130],44:[204,209,210,212,213],45:[435,440,441,443,444],
        47:[633,716,329,332,520],49:[517,1020,1053],53:[62,529,1032],
        59:[53,65,148,231],60:[56,68,151,234],61:[59,71,154,237],
        63:[2,69,70,103,572,574,530,1033],65:[229,212,72],69:[2],
        73:[1087],74:[1088],75:[1089],76:[1092],77:[1094],79:[1157,1073,1115],81:[1051,1201],85:[2]},
        'index_line.txt':{1:[1058,2,43,130,213,46,68,65,71]},
        'followups.json':{4:[1,2,1092],8:[1,130,213]}}
    assert file('brief.md').startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D119')
    assert re.findall('^## (.*)$',file('brief.md'),re.M)==['Verified','What it means','Open questions']
    assert len(file('index_line.txt').splitlines())==1
    extra=json.loads(file('followups.json'));assert 0<len(extra)<=2 and all(set(e)=={'title','goal'} and all(e.values()) for e in extra)
    print('followups.json valid, entries',len(extra))
    for name,lookup in maps.items():
        count=0
        for j,s in enumerate(file(name).splitlines(),1):
            tokens=literal.findall(s)
            if not tokens: continue
            assert j in lookup,(name,j,tokens)
            match=[]
            for tok in tokens:
                loc=[r for r in lookup[j] if re.search(r'(?<![0-9])'+re.escape(tok)+r'(?![0-9])',lines[r])]
                if name=='brief.md' and j==18 and tok in {'0','79'}:
                    assert 'query t=0..79' in lines[4]; loc=[4]
                assert loc,(name,j,tok);match.append(tok+'@'+str(loc[0]))
                if re.match(r'[+-]?\d+\.\d{4}$',tok):assert any(v in seen for v in loc)
            count+=len(match);print(name,j,' '.join(match))
        print(name,'mapped numeric/ID occurrences',count,'unmatched 0')
    print('D119 and D119-v weights still',sha(Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')))
    print('RECEIPT AUDIT COMPLETE')

if __name__=='__main__':
    from io import StringIO
    f=StringIO()
    try:
        with redirect_stdout(f):
            print('=== RECEIPT AUDIT ===');digest_check();numeric();claims()
    except Exception:
        print(f.getvalue()[-1600:]);raise
    Path('output.txt').write_text(replay+f.getvalue(),encoding='utf-8')
    print('\n'.join(x for x in f.getvalue().splitlines() if 'total rows' in x or 'Mismatches' in x or 'Unmapped' in x or 'unmatched' in x or 'COMPLETE' in x))
