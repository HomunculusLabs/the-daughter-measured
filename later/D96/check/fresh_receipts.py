"""Read-only text and provenance checks. Run with dpy after computational checks."""
import sys
sys.dont_write_bytecode=True
import csv, hashlib, json, re, statistics, math, xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter
root=Path.cwd(); assert root==Path(__file__).resolve().parent and root.name=='20261225-burn-D96-v'
source=root.parent/'20261225-burn-D96'; log=(source/'output.txt').read_text(); lines=['']+log.splitlines()
model=Path('~/Projects/daughter-eim1'); weights=model/'weights/daughter-eim1'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
pattern=r'\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?'
def tsv(label):
    with (source/(label+'.tsv')).open() as f:return list(csv.DictReader(f,delimiter='\t'))

def check_text():
    # Explicit evidence windows by original brief line: check against scoped text, not arbitrary digits elsewhere.
    proofs={
       2:[1],4:[1],
       8:[364,448,498],
       10:[1,6,45,70,480,481],
       12:[55,264,276,448,449,450,457],
       14:[43,50,52,54,311,312,321,477,478,479],
       16:[36,37,38,73,78,80,448,451,482],
       18:[11,359,453],
       20:[359,364,367,448,454,483,487,488],
       21:[359,367,388,389,470,490,493],
       22:[359,363,364,365],
       24:[19,25,30,32,33,448,455],
       26:[14,17],
       28:[15,16],
       36:[1,7,506,507]}
    text=(source/'brief.md').read_text(); index=(source/'index_line.txt').read_text()
    assert len(index.splitlines())==1 and all(heading in text for heading in ['tags: [daughter-eim1, brief, runner-astra]','## Verified','## Open questions','## What it means'])
    assert len(json.loads((source/'followups.json').read_text()))<=2
    for title,doc in [('brief',text),('index',index)]:
        seen=[]
        for no,s in enumerate(doc.splitlines(),1):
            tokens=re.findall(pattern,s)
            if not tokens:continue
            window=proofs[no] if title=='brief' else [1,6,17,364,455,498]
            supported='\n'.join(lines[l] for l in window)
            missing=[tok for tok in tokens if tok not in supported]
            print(f'{title} L{no} -> D96 output lines',','.join(map(str,window)),':', ' '.join(tokens),'unmatched',missing)
            assert not missing, (no,missing)
            seen.extend(tokens)
        assert all(v in log for v in seen)
        print(title,'numeric literal occurrences',len(seen),'unique',len(set(seen)),'all present')
    # Nontrivial interpretations, including comparisons not explicit in the literal checks.
    assert 'GATES ALL PASS' in lines[507] and 'Traceback' not in log
    assert 'p floor=0.000500' in lines[448]
    assert log.count('pHigh=0.000500')==26*3
    assert len(re.findall(r'^  REG .* pS=0\.000500 .* pP=0\.000500 ',log,re.M))==26
    paths=re.findall(r'^PATH (\S+) F2=([.\d]+) .+ gain=([.\d]+) p=0.000500 .+ H4=1$',log,re.M)
    assert len(paths)==14 and min(paths,key=lambda z:float(z[2]))[0]=='layers.1.heads.1.now' and max(paths,key=lambda z:float(z[2]))[0]=='layers.0.heads.1.OV'
    print('All 78 spectral upper tails, 52 primary matrix tails and 14 bridge tails at the logged MC floor. Both product extrema identified.')
    atlas={r['matrix']:r for r in tsv('atlas')}; cuts={(r['matrix'],r['cut']):r for r in tsv('cuts')}; chart=ET.parse(source/'atlas.svg')
    names={a.text for a in chart.iter() if a.tag.endswith('text')}; costs={a.text for a in chart.iter() if a.tag.endswith('title')}
    assert set(atlas)<=names
    assert len(atlas)==26
    for label,extreme,key in [('tail',max,'input.word'),('r2',max,'output.word'),('pr',min,'layers.1.heads.1.o')]:assert extreme(atlas,key=lambda k:float(atlas[k][label]))==key
    score=[0,0,0,len(paths)]; h12=0; h3_conservative=0; nband=0; ncells=0;h3_weak=[];jack=[]
    def close(a,b):assert math.isclose(float(a),float(b),rel_tol=1.e-11,abs_tol=1.e-14),(a,b)
    for k,row in atlas.items():
        value=lambda label:float(cuts[k,label]['mean'])
        bands=[]
        for rank in range(1,129,16):
            label=f'{rank}:{rank+15}'; bands.append(value(label))
            assert f'{k} ranks {label}   KL = {value(label):.9f} nats/step' in costs;ncells+=1
        assert bands[-1]<min(bands[:-1]);nband+=1
        r=[value('random'+str(j)) for j in range(8)];e=[value('equal_spectrum'+str(j)) for j in range(8)]
        tail=value('last32'); mr=statistics.median(r); me=statistics.median(e)
        for a,b in [(tail,'tail'),(mr,'rand'),(me,'eq'),(tail/mr,'ratio'),(tail/me,'eqratio'),(value('first32'),'head')]:close(a,row[b])
        assert me>tail and tail<=.001 and mr>=4*tail and value('first32')>.001
        if mr<=.001:h3_weak.append(k)
        if min(r)>.001 and min(r)>=4*tail:h3_conservative+=1
        jack.append([statistics.median(r[:i]+r[i+1:])>.001 and statistics.median(r[:i]+r[i+1:])>=4*tail for i in range(len(r))])
        tests=[float(row['r1'])<=.80 and .0005<=.05/26,float(row['r2'])>=1.3 and .0005<=.05/26,tail<=.001 and mr>.001 and tail<=mr/4]
        for j,hit in enumerate(tests):
            assert str(hit)==row['h'+str(j+1)];score[j]+=int(hit)
        h12+=int(all(tests[:2]))
        for col,key in [('lo','lo95'),('hi','hi95'),('worst','max'),('p99','p99'),('first','first'),('last','last'),('stress','stress')]:close(row[col],cuts[k,'last32'][key])
    assert h12==19
    assert h3_weak==['layers.0.heads.1.q','layers.1.heads.0.q','layers.1.heads.1.k']
    bars=[13,13,13,7];n=sum(q>=b for q,b in zip(score,bars));assert n==4 and f'VERDICT SUPPORTED {n}/4 counts={score} bars={bars}' in log
    print('Atlas SVG/TSV band costs matched',ncells,'last band cheapest',nband,'both H1+H2',h12)
    print('H3 control sensitivity: even replacing each of the 8-draw medians by its observed minimum, number passing',h3_conservative,'(diagnostic, not a new criterion)')
    print('H3 leave one draw out independently for each matrix: pass range',sum(all(v) for v in jack),'to',sum(any(v) for v in jack))
    print('VERDICT SUPPORTED',str(n)+'/4','counts='+str(score),'bars='+str(bars))
    print('H1 22/26; H2 22/26; H3 23/26; H4 14/14. Joint cuts descriptive, shuffled stress one random permutation in 3 windows of 128.')

def run():
    print('Fresh D96-v | 2026-12-25 | 20261225-burn-D96-v')
    print('Source run 20261225-burn-D96')
    assert sha(source/'output.txt')=='df4dba003fb111c8e41b0b5b7c14e4b1500473e87bcbc08b9ca83a424648574b'
    assert sha(source/'brief.md')=='bd5b437632349de0eb66bb295dc966b994c91e18da13ea346c40a069497b5748'
    assert sha(source/'index_line.txt')=='76a7dadd408d5fac2550bf87d29b200ab6244e4cf70dc5ed1132aa51ad8ea328'
    for p in sorted(source.iterdir()):
        print(p.name,sha(p));
        if p.suffix=='.tsv' or p.name in ['analyze.py','poem.txt','PREREG.md']:assert sha(p) in log
    for name,digest in {'atlas.svg':'76770ce3f78c85a67793764b391c05daf78928841c011ebd9d59e518d9b6d9d1','followups.json':'3ed20fbf5b418b3347343b19af349ea359bfad74adcb3e69eec2f1f41d6866c4','receipt.py':'8becf794639cc7ca9298bc93431f20dbda546cb9f773f3283b25cda941ac6847'}.items():assert sha(source/name)==digest
    for run,no,anchor in [('20261224-wave1-D07',18,'PR 42.3'),('20261224-wave2-D15',236,'491,520'),('20261224-wave2-D15',270,'bias, descriptors, position.0, position.1, position.2'),('20261225-xmas-D60',191,'Step&nbsp;400')]:
        s=(source.parent/run/'output.txt').read_text().splitlines()[no-1]
        assert anchor in s;print(run,'output.txt',no,s)
    for p in [weights/'model.safetensors',weights/'config.json',model/'daughter.py']:
        assert sha(p) in log;print(p.name,sha(p))
    assert log.count(sha(weights/'model.safetensors'))==2 and log.count(sha(source/'PREREG.md'))==2
    names=['PREREG.md','analyze.py','poem.txt','output.txt','brief.md','index_line.txt']; mtimes=[(source/n).stat().st_mtime_ns for n in names]
    assert sorted(mtimes)==mtimes
    print('Source timestamp order matches registration before code, poem and final results:',*names)
    print('Hash consistency is not external timestamp attestation.')
    check_text()
    print('Fresh receipt checks PASS')

if __name__=='__main__':
    with open('fresh_receipts.log','w',buffering=1) as sys.stdout:run()
