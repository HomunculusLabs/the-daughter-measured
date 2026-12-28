"""Run via dpy after sensitivity.py. Arithmetic/table checks and rounded display only.
The additional, observed-count-weighted descriptive line has no verdict weight.
"""
import math,csv,hashlib,statistics,re
from pathlib import Path
from collections import defaultdict,Counter
from contextlib import redirect_stdout

def sha(name):return hashlib.sha256(Path(name).read_bytes()).hexdigest()
def read(name):
    with open(name) as f:return list(csv.DictReader(f,delimiter='\t'))

def recompute():
    old=Path('output.txt').read_text()
    assert 'END supplementary sensitivity' in old and 'ROUNDED DISPLAY' not in old
    for path in ['analyze.py','PREREG.md','fresh.txt','selection.tsv','blocks.tsv','edges.tsv','sensitivity.py','SENSITIVITY.md']:
        assert sha(path) in old,path
    assert not re.search('^GATE .+ FAIL',old,re.M)
    rows=read('edges.tsv'); groups=defaultdict(list);raw=read('blocks.tsv');n=len(rows)
    assert len(raw)==96*n
    fresh=Path('fresh.txt').read_text().splitlines();assert len(fresh)==12288 and all(len(s)==81 for s in fresh)
    counts=Counter(p[i:i+2] for p in fresh for i in range(80))
    values=[];maxerr=0.
    for j,r in enumerate(rows):
        bs=raw[j::n];assert all(b['edge']==r['edge'] and int(b['block'])==i for i,b in enumerate(bs))
        s={k:math.fsum(float(b[k]) for b in bs) for k in bs[0] if k not in ('block','edge')}
        assert s['observed']==int(r['observed'])==counts[r['edge']]
        q={k:s[k] for k in 'rn wn fn an observed'.split()}
        for k in 'rk re rp rq'.split():q[k]=s[k]/s['rn']
        q['wk']=s['wd']/s['wp']+math.log(s['wq']/s['wp']);p=q['wap']=s['ap']/s['wp'];z=q['waq']=s['aq']/s['wq']
        q['we']=p*math.log(p/z)+(1-p)*math.log((1-p)/(1-z));q['rs']=q['re']/q['rk'];q['ws']=q['we']/q['wk']
        q['J']=min(q['rs'],q['ws']) if p>z and q['rp']>q['rq'] else 0.
        for k in 'p00 p10 p01 p11 l00 l10 l01 l11 zero'.split():q[k]=s[k]/s['fn']
        for prefix in ('l','p'):
            base,left,right,both=[q[prefix+i] for i in ('00','10','01','11')]
            q[prefix+'I']=(both-right)-(left-base)
            if prefix=='l':q.update(lBoth=both-base,lIn=left-base,lOut=right-base,lOutLast=both-left,lInLast=both-right)
        maxerr=max(maxerr,max(abs(q[k]-float(r[k])) for k in q));q.update(edge=r['edge']);values.append(q);groups[r['kind']].append(q)
    assert maxerr<5.01e-8
    print('ROUNDED DISPLAY | presentation.py sha256',sha(__file__))
    print('GATE block reaggregation & actual counts PASS edges=%d blocks=%d max table rounding error=%.4g'%(n,len(raw)//n,maxerr))
    print('Fresh sample: {:,} poems; {:,} reading trials and {:,} writing places before exclusions; 95% percentile, 2,000 block resamples.'.format(len(fresh),len(fresh)*24//128,len(fresh)*80))
    def show(what,record):
        print(what,'R KL edge %.4f of %.4f nats, share %.2f%%; W KL edge %.4f of %.4f nats, share %.2f%%; J %.2f%%'%(record['re'],record['rk'],100*record['rs'],record['we'],record['wk'],100*record['ws'],100*record['J']))
        print(what,'R %.2f%% vs %.2f%%; W %.2f%% vs %.2f%%; p00 %.4f%% p10 %.4f%% p01 %.4f%% p11 %.4f%%'%(tuple(100*record[k] for k in ['rp','rq','wap','waq','p00','p10','p01','p11'])))
        print(what,'log odds: in %+.4f out %+.4f both %+.4f interaction %+.4f zero %+.4f; probability interaction %+.2f pp'%(record['lIn'],record['lOut'],record['lBoth'],record['lI'],record['zero'],100*record['pI']))
    for v in values:
        if v['edge'] in ('告訴','名字','女兒','聽見','記得','我們','回來','只要','喜歡'):show(v['edge'],v)
    case=values[0];print('case {:,} R; {:,} W, {:,} end in 告; {:,} factorial'.format(*(int(case[k]) for k in ('rn','wn','an','fn'))))
    for name in ['word','syntax','cross']:
        vs=groups[name];show(name+' mean',{k:statistics.mean(r[k] for r in vs) for k in case if k!='edge'})
        print(name,'directional majority %d/%d vs preregistered word minimum %d'%(sum(r['J']>.50 for r in vs),len(vs),math.ceil(len(vs)/3)))
    pat=r'^(.+?) +([-\d.]+) \[([-\d.]+), ([-\d.]+)\] width='
    for label,x,lo,hi in re.findall(pat,old,re.M):
        ns=tuple(float(r) for r in (x,lo,hi))
        if label in ('告訴 rs','告訴 ws','告訴 J','words J','syntax J','words - syntax J','words - crossed J','tight difference J'):
            print(label,'percent %.2f [%.2f, %.2f]'%tuple(num*100 for num in ns))
        elif label in ('告訴 lI','words lI','syntax lI','crossed lI','words - syntax lI','words - syntax zero','tight difference lI'):
            print(label,'nats %.4f [%.4f, %.4f]'%ns)
    for phrase in ['strict syntax','content sensitivity']:
        pair=re.search('^'+phrase+r' J word ([\d.]+) vs syntax ([\d.]+)',old,re.M).groups();print(phrase,'J %.2f%% vs %.2f%%'%tuple(100*float(v) for v in pair))
    j=float(re.search(r'^念君 dense .* J=([\d.]+)',old,re.M)[1]);print('念君 J %.2f%%'%(100*j))
    # Count of all overlapping occurrences, NOT conditioned on first use or any scores of those particular occurrences.
    ws=groups['word'];hits=sum(r['observed'] for r in ws if r['J']>.50);allhits=sum(r['observed'] for r in ws)
    print('POST HOC descriptive only: unrestricted observed occurrences belonging to majority types %.0f/%.0f = %.2f%% (%s/%s); not occurrence-specific estimates.'%(hits,allhits,hits/allhits*100,format(int(hits),','),format(int(allhits),',')))
    print('No change to registered decisions. All rounded values refer to unrounded means or output.txt intervals. End of D148.')

with open('output.txt','a') as fp,redirect_stdout(fp):recompute()
