"""Editorial audit of the proposed D64 note, only reads archive files."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import ast, re, hashlib, runpy
from fractions import Fraction as Q
base=Path(__file__).resolve().parent
writer=base.parent/'20261225-burn-D64-brief'
source=base.parent/'20261225-xmas-D64'
prior=base.parent/'20261225-neon1-D48'
brief=(writer/'brief.md').read_text(); index=(writer/'index_line.txt').read_text()
archive=(source/'output.txt').read_text(); orig=(prior/'output.txt').read_text()
s=['']+archive.splitlines(); old=['']+orig.splitlines(); b=['']+brief.splitlines()

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def fetch_array(folder,key):
    tree=ast.parse((folder/'analyze.py').read_text())
    return next(ast.literal_eval(row.value) for row in tree.body if isinstance(row,ast.Assign) and getattr(row.targets[0],'id',None)==key)

def match(a,text):
    return re.search(r'(?<![\d.+-])'+re.escape(a)+r'(?![\d%]|\.\d)',text) is not None

def run():
    print('D64-brief-v | literal, contextual and provenance checks')
    for parent,files in [(base,('PREREG.md',)),(writer,('PREREG.md','brief.md','index_line.txt','check_receipts.py')),(source,('PREREG.md','analyze.py','output.txt','verify.txt')),(prior,('PREREG.md','analyze.py','output.txt'))]:
        for name in files:
            p=parent/name
            print(parent.name,name,'sha256',sha(p),'mtime_ns',p.stat().st_mtime_ns)
    assert sha(writer/'brief.md')=='99a09d541e5866880db00557cca012c92a792c8872e66d9a1d7ca807f4464b21'
    assert sha(writer/'index_line.txt')=='cf9089060e627ff90c06486a0dcdc1714faf176eab7e7b8fa9b644dc2031e47b'
    assert sha(source/'output.txt')=='62dbdacc5c15aace9653f38fdbe5e920f81961cea47c0ba829f6c954613e77a3'
    assert sha(prior/'output.txt')=='b40ddcfa4a82b446c446d458c661b8992ef96dafe33f5632fb99e5c9f2957548'
    print('Writer output.txt exists:',(writer/'output.txt').exists(),'| Writer task line 22 and frontmatter reference the existing archive',source/'output.txt')
    if (writer/'output.txt').exists(): print('Writer copy matches archive:', (writer/'output.txt').read_text()==archive)
    assert (source/'PREREG.md').stat().st_mtime_ns < (source/'analyze.py').stat().st_mtime_ns < (source/'output.txt').stat().st_mtime_ns
    assert (writer/'PREREG.md').stat().st_mtime_ns < min((writer/n).stat().st_mtime_ns for n in ('brief.md','index_line.txt'))
    assert sha(source/'PREREG.md') in s[8] and sha(source/'PREREG.md') in s[183]
    assert 'deviations: None' in s[184] and '## Deviations\n- None.' in (source/'PREREG.md').read_text()
    assert 'exploratory' in (prior/'PREREG.md').read_text().split('## Deviations')[1] and 'EXPLORATORY' in old[254]
    assert 'NO STRUCTURE' in old[190] and 'REPLICATED' in s[133]
    assert 'REPLICATED' in (source/'index_line.txt').read_text()
    print('Chronology consistent; D48 includes dated exploratory amendment, not externally frozen; D64 prereg digest matches both gates and predates analysis/output. Same runner as D48, not a second engine.')
    ver=(source/'verify.txt').read_text().splitlines()
    assert ver[-1]=='ALL PASS' and not any('FAIL' in x for x in ver)
    print('verify.txt:',ver[-1],'; PASS-labelled lines',sum(line.startswith('PASS') for line in ver),'; lines before ALL PASS',len(ver)-1,'(includes a token-count summary, not another PASS). No check total claimed in draft.')
    assert all(v in brief for v in ['runner-astra','runner-agy-neon','2026-12-25',str(source),prior.name,'D48 - rhyme by echo','D64','T1','T2','E1','agy gemini-4-neon'])
    assert all(v in index for v in ['2026-12-25',source.name,'D64 - the echo null replicated','D48','Astra','agy gemini-4-neon']) and len(index.splitlines())==1
    assert fetch_array(source,'PRIME_PAIRS')==fetch_array(prior,'PRIMES')
    # Scope numbers in each prose line to their semantic source rather than any log line.
    cited={13:[35,36,37,82,83,84],17:[7,17,18,31],19:[37],21:[37],23:[27,35,36,37],24:[82,83,84],25:[140,141,142],26:[163,164,165],28:[30,37,123],29:[73,74,75,78,112,113,114,115,127,129],30:[138,140,141,160],31:[95,96,107,108,109],33:[19,24],35:[6],39:[35,36,82,83],41:[127],45:[88,146]}
    tokens=r'(?<![\w.])[-+]?\d+(?:(?:\.\.|/|\.)\d+)?%?'
    for filename,copy in [('brief.md',b),('index_line.txt',['',index.strip()])]:
        total=0
        for ln,line in enumerate(copy):
            if filename=='brief.md' and ln<9: continue
            for metadata in ['2026-12-25','Briefs/',prior.name,source.name,'gemini-4-neon']:
                line=line.replace(metadata,'')
            figs=re.findall(tokens,line)
            if not figs: continue
            lines=cited[ln] if filename=='brief.md' else [35,36,37,82,83,84,142,165]
            # Allow sign-less 1.00 only for sheet values. Percentile CI 95% versus arm labels.
            for t in figs:
                assert any(match(t,s[k]) for k in lines),(filename,ln,t,lines)
            total+=len(figs)
            print(f'{filename}:{ln} | D64 output lines {lines} |',*figs)
        print(filename,'context-matched numeric occurrences:',total)
    print('Protocol labels/metadata not counted as measurements: D64, D48, T1, T2, E1, 2026-12-25, project path Briefs/, gemini-4-neon.')
    print('Gate records:',s[14],s[15],s[16],s[17],s[18],s[19],s[24],s[182],s[183],s[184],sep='\n')
    # Directional check for the tables including a possible row swap.
    prior_row={23:(55,56,57),24:(257,),26:(270,)}
    for ln in (23,24,25,26):
        fields=[x.strip() for x in b[ln].strip('|').split('|')]
        refs=cited[ln][-3:]; fr=[]
        for field,n in zip(fields[1:3],refs[:2],strict=True):
            frac=field.split()[0]; rate=Q(frac)*100; fr.append(rate)
            assert field==frac+f' = {float(rate):.2f}%' and field in s[n]
        d=fr[0]-fr[1]; assert fields[3].split()[0]==f'{float(d):+.2f}'
        assert f'p={fields[4]})' in s[refs[0]]
        ci=[x+' pp' for x in re.findall('[+-]\\d+\\.\\d+',fields[3])]
        assert 'R - C' in s[refs[-1]] and f'{ci[0]} [95% {ci[1]}, {ci[2]}]' in s[refs[-1]]
        if ln in prior_row:
            original=' '.join(old[n] for n in prior_row[ln]); assert all(t in original for t in [fields[1].split()[0],fields[2].split()[0],fields[4],*ci])
        print('Directional table check',ln,'R - C exact pp',d,'printed',fields[3],'R p',fields[4])
    print('D48 gate and verdict context:',old[182],old[183],old[186],old[187],old[190],old[257],old[258],old[259],old[262],old[270],sep='\n')
    print('Additional only: re-execute archival writer checks, read-only')
    runpy.run_path(str(writer/'check_receipts.py'))
    print('PASS editorial checks')

if __name__=='__main__':run()
