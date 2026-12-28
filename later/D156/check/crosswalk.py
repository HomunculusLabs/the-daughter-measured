"""Contextual number receipts: manually assigned D156 output lines and source(s) by claim.
Check signed values, ratios, thresholds, percentages, IDs and bin boundaries.
"""
import sys
sys.dont_write_bytecode=True
from common_v import *

def crosswalk():
    out=(A/'output.txt').read_text();o=out.splitlines()
    # Values may have a leading sign in output even where the report gives direction verbally.
    regex=r'(?<!\d)(?:[+-]?\d+(?:,\d{3})*(?:\.\d+)?%?)(?:/\d+)?'
    # ids/tags are cross references, not measurements; ensure they too are greppable.
    info={
        2:([3,4],'model id'),4:([1],'assignment'),
        10:([13,79],'bias count+one; fixed denominator not realized T; replay/inference'),
        12:([1,5,8,18,19,26,27],'D36 R3 vs cut1 planted; replay/refit and D36-repl-v brief'),
        14:([13,15,16],'ordered mixture and trimmed tail; refit/replay'),
        17:([24,25],'D36 displacement vs cut1 fixtures; replay'),
        19:([85],'G domain and nearest counts; inference'),
        23:([86,87,88],'D matched medians V Q J'),24:([89,90,91],'P matched medians V Q J'),
        26:(list(range(92,103)),'point estimates from full precision. P-D at Q negative; bootstrap finite calibration only'),
        28:([85,108,110],'central quantiles and denominator per test family'),
        32:([110,111,112],'D -> D'),33:([131,132,133],'P -> P'),34:([128,129,130],'D -> P'),35:([113,114,115],'P -> D'),36:([146,147,148],'D -> U'),37:([149,150,151],'P -> U'),
        39:([108,152],'point gates on inverse only, joint passes; no shared region'),
        41:([154,157,164,165,183,185,186,187,188,190,191,217,218],'per-bin forward compatibility; far negatives'),
        43:([162,171,173,177,179,181,199,200,207,295,296,298,300,306],'D borderline; D/P intersections by r and sparse cell; fixed-cloud split and conditional diagnostic'),
        45:([221,253],'paired contrasts and cap optimum; replay'),
        49:([118,124,222,223,224],'D medians and paired falls; D->D joint stressed'),50:([139,145,254,255,256],'P medians and paired falls; P->P joint stressed'),
        54:([29,60,61],'native and D36 nonfinite; retries, initial successful prefix and log domain'),
        60:([30,31],'same T, S and affected set, not same gross multiset; witness row identities')}
    total=0
    for file,maplines,digest in [('brief.md',info,'49a3d559fdfc54b9904711dc537e7e07fdffc4f2cde2c318071a1e32bc84839a'),('index_line.txt',{1:([1,30,31,100,101,115,130,218,290],'headline, no history claim')},'46368d622a62a509a31f4f66a8300effaa80a1505029502971f83e66cbb420db')]:
        assert sha(A/file)==digest;print(file,digest)
        text=(A/file).read_text();numbers=set();n=0
        if file.endswith('.md'):
            assert text.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D156')
            assert re.findall('^## (.+)$',text,re.M)==['Verified','What it means','Open questions']
        else:assert len(text.splitlines())==1
        for i,line in enumerate(text.splitlines(),1):
            tokens=re.findall(regex,line)
            if not tokens:continue
            links,why=maplines[i];ref=' '.join(o[j-1] for j in links)
            missing=[s for s in tokens if s not in ref]
            assert not missing,(file,i,line,missing,ref)
            print(f'{file}:{i} -> output.txt:{",".join(map(str,links))} |',*tokens,'|',why)
            n+=len(tokens);numbers.update(tokens)
        print(file,'number occurrences (fractions together)',n,'unique',len(numbers),'missing 0');total+=n
    f=A/'followups.json';assert sha(f)=='e7ed1c9a4634faaabbcf9f844500182ecbbfa99bf053d54ab21abad25850e10a'
    follow=json.loads(f.read_text());assert 0<len(follow)<=2 and all(set(q)=={'title','goal'} and all(isinstance(v,str) and v.strip() for v in q.values()) for q in follow)
    for q in follow:
        vals=re.findall(regex,' '.join(q.values()));assert all(s in o[0] for s in vals);print('followups.json',sha(f),q['title'],'IDs on output line 1',vals)
    print('Crosswalk complete:',total,'in brief plus index, no missing tokens.')
if __name__=='__main__':save('crosswalk.txt',crosswalk)
