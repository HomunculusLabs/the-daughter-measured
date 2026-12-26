"""Build the audit record from the two clean-room computations and the named receipts."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import re,hashlib,datetime,math
if '--assemble' in sys.argv:sys.stdout=Path('output.txt').open('w',buffering=1)
R=Path('../20261225-burn-D52-repl'); O=Path('../20261225-wave7-D52'); C=Path('../20261225-burn-D52-repl.cut1')
wt=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
v=(R/'verify.txt').read_text();out=(R/'output.txt').read_text();pr=(R/'PREREG.md').read_text();original=(O/'output.txt').read_text().splitlines();raw=out.splitlines()
assert sha(R/'output.txt')=='30ce05298a9cd22219a4bc032b591b27cef6c6b879bfe12cfe4c78563678dad7'
assert (R/'anchor_build.log').read_text().strip() in out
assert (R/'PREREG.md').stat().st_mtime < (R/'machine.py').stat().st_mtime < (R/'anchor.txt.gz').stat().st_mtime < (R/'fresh.txt.gz').stat().st_mtime < (R/'brief.md').stat().st_mtime
for f in (R/'PREREG.md',wt):
    assert all(f'{s} {f.name} sha256 {sha(f)}' in out for s in ['PRE','INTERPHASE','POST'])
for name in ('machine.py','analyze.py','measure.py'):assert f'code {name} {sha(R/name)}' in out
assert sha(O/'output.txt') in out
assert out.index('anchor exact scalar checks 29/29')<out.index('GATE ANCHOR PASS')<out.index('fresh 12,000')<out.index('VERDICT REPLICATED')<out.index('POST-VERDICT CROSS-CHECK')
assert 'VERDICT REPLICATED fresh 5/5 A=True, B=True, C=True, D=True, E=True' in out
assert 'Deviations: none to the registration' in (R/'RUN.md').read_text()
print('D52-repl-v | Record integrity and procedure')
for f in (R/'PREREG.md',R/'machine.py',R/'measure.py',R/'analyze.py',R/'anchor.txt.gz',R/'fresh.txt.gz',R/'output.txt',R/'brief.md',R/'index_line.txt',R/'verify.txt',O/'output.txt',wt):
    print(f,datetime.datetime.fromtimestamp(f.stat().st_mtime).astimezone().isoformat(),sha(f))
print('Hash gates, staged log, registration -> anchor -> fresh -> appendices: consistent. Timestamps and receipts are not proof of private reading order.')
# Each cited passage gets its own evidence range. Require a direct literal match even for the date, tag and project identifiers.
lookup={2:[3],4:[3],8:[110,139,142,145,236,255,258],10:[3,13,20,35,54,55,66,71,105],12:[110,128],14:[110,139,140,142,144,145,154,155,156,158,242,243],15:[140,194,195,196],16:[198,200,201],17:[205,206,207,208,209],18:[149,159,160,191,192,193],20:[211,212],22:[225,230],24:[252,255,258],30:[142,242,243,258]}
pattern=r'\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?'
for name in ('brief.md','index_line.txt'):
    f=R/name;body=f.read_text();assert sha(f) in v
    if name=='brief.md':assert body.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ') and all('## '+s+'\n' in body for s in ['Verified','What it means','Open questions'])
    else:assert len(body.splitlines())==1
    allnums=[]
    for i,line in enumerate(body.splitlines(),1):
        ns=re.findall(pattern,line)
        if not ns:continue
        evidence=lookup[i] if name=='brief.md' else [3,105,139,142,194,195,206,236,255,258]
        selected='\n'.join(raw[j-1] for j in evidence)
        assert all(x in out for x in ns)
        assert all(x in selected for x in ns),(name,i,[(x,x in selected) for x in ns])
        if i==17:
            assert 'AUC ≥0.70' in pr
            print('0.70 is the point-estimate threshold (PREREG.md:27), not a new estimate or a CI threshold. Lower CI bar 0.50.')
        print(f'{name}:{i} <- output:{evidence}',*ns);allnums+=ns
    print(name,len(allnums),'numeric occurrences, all greppable and mapped')
# Numeric references to historical sample by endpoint (not a global grep).
line_map=dict(best=40,mean_rank=40,q_hits=190,k_hits=170,pre=40,post=40,draw=40,share=55,one_in=49,luck_best=41,unknown=183,de=95,de0=95,lift88=64,lift89=66,rare88=64,rare89=66,lost89=79,beats89=81,neutral=281,noown=278,auc_both=226,auc_living=231,auc_house=232,gain=247,rare_gain=247,before=250,prompt=255,prompt_rank=255)
items=re.findall(r'^match (\S+) (\S+) (\S+)$',out,re.M);assert {x for x,*_ in items}==set(line_map) and len(items)==len(line_map)==29
for key,got,want in items:
    assert got==want and want in original[line_map[key]-1]
    print('anchor',key,got,'D52 output line',line_map[key])
assert 'k 200: 0.0000' in original[169] and '207' in original[39]
print('29/29 historical targets mapped. The rounded k=200 zero also follows exactly from raw minimum 207: masking removes at most one higher word.')
leads=re.findall(r'^stock seed (\d+) draw (\d+) prefix (\S+) proposed 貓 raw (\d+)/384 allowed (\d+)/383 q \S+ wrote (\S);',out,re.M)
assert len(leads)==5
for s,d,p,r,a,y in leads:
    assert f"seed {s} draw {d} prefix '{p}' raw {r} allowed {a} " in (C/'output.txt').read_text()
print('Lead provenance:',len(leads),'selected exceptions in .cut1, not data for the registered panel. That draft reports',next(x for x in (C/'output.txt').read_text().splitlines() if 'FRESH GATES' in x))
print('No denominator or population conclusion borrowed from that draft.')
if '--assemble' not in sys.argv:sys.exit(0)
main=Path('scores.log').read_text();insert=Path('insert.log').read_text()
assert 'CORE COMPLETE' in main and 'INSERTIONS AND SEARCH COMPLETE' in insert
print('\nINDEPENDENT NUMERICAL REPLAY\n'+main+'\n'+insert)
coreA,coreF=main.split('fresh 12000 poems decoded');insA,insF=insert.split('fresh 12000 poems decoded')
for section,checks in [(coreA,['~我的貓。我的 mixed 0.125 rank 2','207/384 allowed 206/383 mean rank 376.9','1.104e-05 8.338e-06 2.247e-06','unknown mixed mean 0.0234','116/384','0.138024 q sum 0.7191520 one in 5,562','<=200 0 <=40 0 q>=0.001 0','362.68× 1.30×','B 的 貓 6.23','B 的 貓-zero 1.18','lift 2.19 vs 1.26','lift 3.77 vs 1.72','lost 0.735 own beats 197/200 (0.985)','ranks [183, 17, 47, 1, 200] min k 200 joint k=200 2.533952151e-13','852527980 draw 9 ~一年。我衣上住的 raw 192/384 allowed 191/383','min k 191','wrote 心','5/5 qualify; no actual cat']),
(coreF,['12,000 poems 957252001..957264000 80 draws ~ T=0.85 960,000 steps','seeded stock draws validated 960,000','貓 draws 2 opportunities 959,929 excluded 71 raw 205/384 allowed 204/383','max q 0.000164513732 ~衣上我穿上的','raw minima per block [207, 205, 205]','A union 0/12,000 one-sided 95% upper 0.000249613','<=200 0 <=40 0 q>=0.001 0','raw 381 allowed 380','raw 289 allowed 288','0.138179 q sum 2.1535099','B 的 貓 6.27 95% [6.22, 6.31]','B 的 貓-zero 1.18 95% [1.17, 1.18]','B 的 幸 0.53','lift 2.13 vs 1.25','lift 3.76 vs 1.71 ratio 2.201 97.5% [2.166, 2.240]','lost 0.735 own beats 197/200','362.68× 1.30×','25/29 4/29 7/29','allowed <=200 344']),
(insA,['AUC 0.704','AUC 0.522','AUC 0.926','200 repeated cues before 5.41e-06 gain 0.0380 rare median 0.0406']),
(insF,['D 1,200 slots','combined 23 AUC 0.703 95% [0.699, 0.705]','living 13 AUC 0.520','house 10 AUC 0.925','drop input 23 AUC 0.471','600 repeated cues','gain 0.0427 rare median 0.0470 clears absolute 0.05 False','bounded k=40 search no witness','width 64 depth 8','best 200 ~穿著過的'])]:
    missing=[q for q in checks if q not in section];assert not missing,missing
print('CHECKS PASSED | 29/29 anchor; REPLICATED 5/5 fresh; echo fails its separate absolute gate; both searches and all selected stock transitions reproduced.')
total=sum(int(x.replace(',','')) for x in re.findall('seeded stock draws validated ([0-9,]+)',main))
print('Stock draws checked across both panels',f'{total:,}',total);assert total==1280000
print('Sensitivity only (not a new test): independent poems, reject the zero-event sample condition on the first eligible breach.')
for risk in (1e-5,1e-4,-math.expm1(math.log(.05)/12000)):
    print(f'Per-poem assumed rate {risk:.9f}, P(detect at least one in 12,000) {-math.expm1(12000*math.log1p(-risk)):.6f}')
print('Final weight digest',sha(wt));assert sha(wt) in out
