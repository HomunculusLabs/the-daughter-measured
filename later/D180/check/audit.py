"""Audit all printed D180 statistics from independently recomputed seed rows.
Run with dpy audit.py after dpy verify.py. The target script is never imported.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json,re,hashlib,math,torch,os
from collections import Counter
from functools import lru_cache

torch.set_num_threads(1)
assert os.nice(0)>=15 and Path.cwd().name=='20261227-burn-D180-v'
src=Path('../20261227-burn-D180')
log=Path('output.txt'); start=log.read_text().split('\nD180-v REPORT AUDIT')[0]
assert start.rstrip().endswith('D180-v MODEL REPLAY PASS')
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
for f in src.iterdir():assert sha(f) in start
assert sha('recomputed.pt') in start
lines=['D180-v REPORT AUDIT', 'audit.py sha256 '+sha(__file__)]
def say(*args):
    s=' '.join(map(str,args));print(s);lines.append(s)
out=(src/'output.txt').read_text(); orig=['']+out.splitlines()
N=800;R=4000; gen=torch.Generator().manual_seed(18027115)
inds=torch.randint(0,N,(R,N),generator=gen)
wt=torch.stack([torch.bincount(row,minlength=N) for row in inds]).double()/N
assert (wt.sum(dim=1)-1).abs().max()<1e-14
rows=torch.load('recomputed.pt',weights_only=True,map_location='cpu')
raw=torch.stack(list(rows.values()),1); assert raw.size(0)==N
# Place individual paired observations first, followed by the measurements,
# followed by all bootstrap means. Build once for ALL cells and contrasts.
joined=torch.cat([raw,raw.mean(dim=0,keepdim=True),wt @ raw],dim=0)
assert (raw[inds[:4]].mean(1)-joined[N+1:N+5]).abs().max()<1e-12
bank=dict(zip(rows,joined.T))
@lru_cache(None)
def val(w,h,t,q,k):
    def v(name):return val(w,h,t,q,name)
    if k=='net':return v('CD')-v('DC')
    if k=='other':return v('scD')-v('net')
    if k=='scGap':return v('gap1')-v('gap0')
    if k.startswith('gap'):return v('D'+k[-1])-v('C'+k[-1])
    if k.startswith('sc') and '.' not in k:return v(k[2:]+'1')-v(k[2:]+'0')
    return bank[f'{w}:{h}:{t}:{q}:{k}']*(1 if k.startswith('h') else 100)
def H(w,t,q,k):return val(w,1,t,q,k)-val(w,0,t,q,k)
def A(w,t,k):return H(w,t,1,k)-H(w,t,0,k)
def est(x):return float(x[N])
def ci(x):
    # Sorted order-stat interpolation instead of torch.quantile.
    s=x[N+1:].sort().values
    def percentile(p):
        v=p*(R-1);i=int(v);f=v-i
        return float(s[i]*(1-f)+s[i+1]*f)
    return [est(x),percentile(.025),percentile(.975)]
def fmt(x):return '%+.4f [%+.4f, %+.4f]'%tuple(ci(x))
def lower(x):return ci(x)[1]
def flat(items):return [item for group in items for item in group]
def cis(*args):return flat(ci(x) for x in args)
def pair(x,y,withdiff=True):return [est(x),est(y)]+(ci(y-x) if withdiff else [])
def leads(v):return [v('C0')-v('D0'),v('C0')-v('S0'),v('D1')-v('C1'),v('D1')-v('S1')]
def which(s):return int(s[-1])
def temp(s):return {'t=0.85':0,'t=0.50':1}[s]
def stats(line):
    tok=line.split();op=tok[0]
    if op=='diagonal':
        w=which(tok[1]);k=tok[2]
        a,b=[val(w,h,'emit','-',k) for h in (0,1)];c,d=[val(w,h,h,w,k) for h in (0,1)]
        return pair(a,b)+pair(c,d)+ci((b-d)-(a-c))
    if op=='realized':
        w=which(tok[2]);h=which(tok[3]);v=lambda k:val(w,h,'emit','-',k)
        return cis(*leads(v),v('scD'),v('net'))
    if op in ('W1-W0','tCold-tWarm'):
        k=tok[3]
        if op=='W1-W0':t=temp(tok[4]);d=lambda q:H(1,t,q,k)-H(0,t,q,k)
        else:w=which(tok[4]);d=lambda q:H(w,1,q,k)-H(w,0,q,k)
        return cis(d(1),d(0),d(1)-d(0))
    w=which(tok[1]);t=temp(tok[2]);k=tok[3]
    if op in ('cell','contrast','levels','status'):
        q=which(tok[3]);k=tok[4];c=lambda name:H(w,t,q,name)
        def P(name,diff=True):return pair(*[val(w,h,t,q,name) for h in (0,1)],withdiff=diff)
        if op=='cell':return P(k)
        if op=='contrast':return cis(c('scD'),c('net'),c('net')-c('scD')/2,c('CD'),c('DC'))
        if op=='status':return flat(P(k+'.'+s,s in ('rep','new')) for s in ('rep','new','a','b'))
        h=which(k);v=lambda name:val(w,h,t,q,name)
        return cis(*leads(v),v('scD'),v('CD'),v('DC'),v('net'))
    if op=='precision':
        x=A(w,t,tok[4]) if k=='Q1-Q0' else H(w,t,which(k),tok[4]);sd=math.sqrt(float(((x[:N]-x[N])**2).sum())/(N-1))
        return [sd,sd/math.sqrt(N)]
    if op=='amplify':return ci(A(w,t,k))
    z=lambda part:H(w,t,'split',k+'.'+part)
    if op=='prefix-split':
        h=which(tok[4]);d=val(w,h,t,1,k)-val(w,h,t,0,k)
        return cis(d,*[val(w,h,t,'split',k+'.'+s) for s in ('mass','within','first')])
    if op=='history-split':return cis(A(w,t,k),z('mass'),z('within'),z('first'),z('within')-z('mass'))
    if op=='order-check':return cis(*[z(s) for s in ('massAt0','withinAt1','firstAt1','massAt1','withinAt0','firstAt0')])
    raise ValueError(line)

checked={};miss=[];counts=Counter();nd=0;worst=0
# For all statistical table entries, not just headline numbers, check values
# in the actual order of their labelled row. Keep a line-number concordance.
for n,line in enumerate(orig):
    if not 20<=n<=691:continue
    got=re.findall(r'[+-]?\d+\.\d{4}(?!\d)',line)
    if not got:continue
    answer=stats(line); assert len(answer)==len(got),(n,line,len(answer),len(got))
    for index,(z,y) in enumerate(zip(got,answer)):
        delta=abs(float(z)-y);worst=max(worst,delta)
        if delta>.00005000001:miss.append((n,index,z,y))
    checked[n]=line;counts[line.split()[0]]+=1;nd+=len(got)
assert not miss,miss[:10]
say('Rebuilt all detailed output tables:',len(checked),'statistic lines;',nd,'printed four-decimal values; out of rounding tolerance',len(miss),'max distance from print',worst)
say('Record coverage by label',dict(counts))
mde=(1.96+.84)*20/math.sqrt(N)
assert f'{mde:.4f}' in orig[19]
say(f'Planning MDE {mde:.4f} pp vs zero with paired SD 20, 80% power, two-sided 5%; materiality bar +3 is separate, not a power guarantee for every conjunction.')
say('Bootstrap: paired whole seeds',N,'resamples',R,'seed 18027115, marginal 95% percentile intervals')
votes=[];controls=[]
for w in [0,1]:
    b=H(w,1,0,'scD');ref=H(w,1,1,'scD');a=ref-b
    cold=lambda name:val(w,1,1,0,name);lead=leads(cold)
    f=H(w,1,0,'CD')-H(w,1,0,'DC')
    s=lambda part:H(w,1,'split','scD.'+part)
    m=s('mass');i=s('within')
    p1=lower(b)>3;p2=min(map(lower,lead+[f,f-b/2]))>0;p3=lower(a)>3;p4=min(map(lower,[i,i-m,a]))>0
    votes.append([p1,p2,p3,p4]);controls.append(lower(ref)>3)
    say('W'+str(w),'Q1 positive control',fmt(ref),'Q0 scorer effect B',fmt(b),'net F',fmt(f),'F−B/2',fmt(f-b/2))
    say('W'+str(w),'Q0 cold C0-D0, C0-S0, D1-C1, D1-S1:',*[fmt(z) for z in lead])
    say('W'+str(w),'A',fmt(a),'mass',fmt(m),'within',fmt(i),'within−mass',fmt(i-m),'P1..P4',votes[-1])
    for j,k in [(0,1),(1,0)]:
        cmp=s('massAt'+str(j))-s('withinAt'+str(k));assert lower(cmp)>0
        say('Order sensitivity W'+str(w),'massAt'+str(j)+' − withinAt'+str(k),fmt(cmp))
    for idx,vals in [(696-2*w,[ref,b,f,f-b/2]),(697-2*w,[a,m,i,i-m])]:
        assert all(fmt(z) in orig[idx] for z in vals)
    assert str(votes[-1]) in orig[697-2*w]
    # Confirm residual change is other transitions, and no hidden tie mass.
    for t in [0,1]:
        for q in [0,1]:
            for h in [0,1]:
                v=lambda k:val(w,h,t,q,k)
                assert (v('scD')-v('other')-v('net')).abs().max()<1e-9
                for r in '01':
                    assert (sum(v(k+r) for k in ['D','C','S','tie','none'])-100).abs().max()<1e-9
                    assert (v('tie'+r)==0).all()
        for k in ('CD','DC','net','scD','D0','D1','scGap'):
            assert (A(w,t,k)-sum(H(w,t,'split',k+'.'+p) for p in ('mass','within','first'))).abs().max()<1e-9
    say('Diagonal W'+str(w),'emitted D0 change',fmt(val(w,1,'emit','-','D0')-val(w,0,'emit','-','D0')),'expected',fmt(val(w,1,1,w,'D0')-val(w,0,0,w,'D0')))
combined=[all(x) for x in zip(*votes)];passed=sum(combined)
verdict=['REFUTED','PARTIALLY SUPPORTED','PARTIALLY SUPPORTED','PARTIALLY SUPPORTED','SUPPORTED'][passed]+f' {passed}/4'
assert all(controls) and str(combined) in orig[698] and verdict in orig[728]
say('registered controls',controls,'conjunctive votes',combined,'D180',verdict)

# Line-specific receipt map, manually assigned from the meaning of each claim.
# One output line per numeric mention, preserving repeats and the original order.
def repeat(x,n):return [x]*n
M={2:[],4:[16],8:[355,354,362,363],10:[728],16:[2],18:[4,4,4,4],24:[4,18,18],
   28:[354,354,362,362]+repeat(384,3),29:[312,312,320,320]+repeat(342,3),
   30:[64,64,72,72]+repeat(94,3),31:[22,22,30,30]+repeat(52,3),
   33:[693,386,96,386,96],35:[370,370,371,371]+repeat(384,3)+[373]+repeat(94,3)+[83],
   43:repeat(414,9),44:repeat(124,9),46:[693,610,610,610,412,413],
   48:[4,529,487,239,197,559,559,269,269],
   52:[633,633,632,632,632,632,632,632,640,640,640,640,640,640],54:repeat(724,4),
   58:[374,360,368,359,367],64:[84,374,42,332]}
I={1:[16,728,384,94,124,124,124]};F={4:[16,84,374,42,332]}
brief=(src/'brief.md').read_text();index=(src/'index_line.txt').read_text();follow=(src/'followups.json').read_text()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D180')
assert re.findall('^## .+$',brief,re.M)==['## Verified','## What it means','## Open questions']
assert len(index.splitlines())==1 and verdict in index and verdict in brief.replace(',','')
fu=json.loads(follow); assert 0<len(fu)<=2 and all(set(a)=={'title','goal'} and all(isinstance(b,str) and b for b in a.values()) for a in fu)
ledger=['file\tline\tnumeric_mention\ttarget_output_line\tverified_receipt'];used=set()
for name,txt,mapping in [('brief.md',brief,M),('index_line.txt',index,I),('followups.json',follow,F)]:
    n=0
    for ln,text in enumerate(txt.splitlines(),1):
        nums=re.findall(r'D\d+|(?<![a-zA-Z])[+-]?\d+(?:\.\d+)?(?:/\d+)?',text)
        if not nums:continue
        refs=mapping[ln];assert len(nums)==len(refs),(name,ln,nums,refs)
        for token,ref in zip(nums,refs):
            assert token in orig[ref],(name,ln,token,orig[ref])
            if re.fullmatch(r'[+-]?\d+\.\d{4}',token):assert ref in checked
            ledger.append(f'{name}\t{ln}\t{token}\t{ref}\t{orig[ref]}');used.add(ref);n+=1
    say(name,'numeric mentions excluding metadata tag',n,'mapped to labelled target output rows; missing 0')
assert 'identicalPrompt 0' in out and 'stock tensor equality PASS' in out
old=(Path('../20261227-burn-D115')/'output.txt').read_text().splitlines()
assert 'q always intact copy-on' in old[0] and '+16.2849' in old[186] and '+13.0562' in old[186] and '17.4648' in old[222]
say('D115 comparator:',old[0],old[186],old[222])
Path('numeric_map.tsv').write_text('\n'.join(ledger)+'\n');say('numeric_map.tsv total',len(ledger)-1,'sha256',sha('numeric_map.tsv'))
say('Disambiguation check: W0 Q0 warm history CD with cold draw',f"{est(val(0,0,1,0,'CD')):.4f}",'versus warm draw',f"{est(val(0,0,0,0,'CD')):.4f}",'(both in %, unchanged history).')
say('Original artifact hashes unchanged; all output tables, materiality gates and mapped numbers verified.')
lines.append('D180 original output lines for receipt lookup (all numeric table rows below independently checked):')
for n in sorted(used|{19,698,708,709,714,724,726,727}|set(checked)):lines.append(f'L{n}: {orig[n]}')
lines.append('D180-v NUMERICAL AUDIT PASS')
log.write_text(start+'\n'+'\n'.join(lines)+'\n')
