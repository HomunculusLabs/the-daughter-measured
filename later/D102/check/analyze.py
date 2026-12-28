"""Run dpy replay.py, THEN dpy analyze.py in the verifier's run directory.
Stats from independently verified event-level data. Resample full poem IDs
with replacement, sharing indices across conditions, including zero counts.
Recreate quantiles by indexed linear interpolation, not torch.quantile.
"""
import sys
sys.dont_write_bytecode=True
import csv, gzip, json, math, re, traceback, os
from datetime import datetime
from pathlib import Path
from collections import Counter
from replay import HERE,ORIG,OLD,BASE,WD,TOOL,S,N,T,H,cut,report,sha
import torch as t
assert __debug__ and HERE==Path.cwd()
t.set_num_threads(1)
assert t.get_num_threads()==1 and os.nice(0)>=15
B=5000
cues='相聽夢暖青願字月名得說歌'
receipt=(HERE/'replay.txt').read_text()
checked=Counter()

def log(*a):print(*a,file=f,flush=True)
def one(prefix):
    r,=[(i,l) for i,l in enumerate(report.splitlines(),1) if l.startswith(prefix)]
    return r

def ci(z,level=95):
    ordered=z[1:][z[1:].isfinite()].sort().values
    def percentile(q):
        pos=(len(ordered)-1)*q
        lo,hi=math.floor(pos),math.ceil(pos)
        return float(ordered[lo]+(pos-lo)*(ordered[hi]-ordered[lo]))
    a=(100-level)/200
    return float(z[0]),percentile(a),percentile(1-a)

def interval_strings(z,d=3,level=95):return [f'{x:.{d}f}' for x in ci(z,level)]
def fmt(z,d=6,level=95):
    a,b,c=interval_strings(z,d,level)
    return f'{a} [{b}, {c}]'

def validate(prefix,*zs,level=95):
    i,line=one(prefix)
    fields=re.findall(r'([-+.\d]+) \[([-+.\d]+), ([-+.\d]+)\](?: undefined=(\d+))?',line)
    assert len(fields)==len(zs),(line,len(fields),len(zs))
    for (a,b,c,undef),z in zip(fields,zs):
        original=tuple(map(float,(a,b,c)));own=ci(z,level)
        assert max(abs(x-y) for x,y in zip(original,own))<=5.0001e-7,(i,original,own)
        assert int(undef or 0)==int((~z[1:].isfinite()).sum()),(i,undef)
        checked['intervals']+=1
    checked['summary lines']+=1

def resample(by_poem,seed):
    n=by_poem.shape[0];src=by_poem.reshape(n,-1)
    out=t.empty(B+1,src.shape[1],dtype=t.double);out[0]=src.sum(dim=0)
    g=t.Generator().manual_seed(seed)
    # A flat bincount tagged by replicate produces the occupancy of each
    # poem per replicate. Keep rows with no cue; never resample cue events.
    for start in range(0,B,50):
        draw=t.randint(n,(50,n),generator=g)
        counts=t.bincount((draw+t.arange(50)[:,None]*n).reshape(-1),minlength=n*50).view(50,n)
        out[1+start:1+start+50]=counts.double().mm(src)
    return out.view(B+1,*by_poem.shape[1:])

def read_test():
    raw=t.tensor([list(map(int,v[1:])) for v in list(csv.reader((ORIG/'read.tsv').open(),delimiter='\t'))[1:]],dtype=t.double)
    assert len(raw)==N
    h,n,y,bad,miss,sh=resample(raw,10227).T
    precision=h/n;recall=h/y;prev=y/(T*N)
    validate('precision ',precision,recall,prev,bad/(T*N-y))
    validate('percent precision ',precision*100,recall*100,precision/prev)
    alarms=Counter()
    for rec in csv.DictReader((ORIG/'calls-or-targets.tsv').open(),delimiter='\t'):
        if rec['target']=='0': alarms[rec['char'][1:-1]]+=1
    assert sum(alarms.values())==bad[0]
    for ch,num in alarms.items():assert f"'{ch}':{num}" in one('false calls ')[1]
    log('READ 90% bars n97 cutoff',cut,'prevalence %.3f%%'%(100*prev[0]),'shift',int(sh[0]))
    log('Precision %d/%d'%(h[0],n[0]),fmt(precision*100,2),'Recall %d/%d'%(h[0],y[0]),fmt(recall*100,2),'false alarms',int(bad[0]),dict(alarms))
    assert ci(precision)[2]<.90 and ci(recall)[2]<.90
    log('Point transfer NO, 95% upper bounds each below 90%: REFUTED; fresh support across',int((raw[:,2]>0).sum()),'poems')
    return [str(int(h[0])),str(int(n[0])),*interval_strings(100*precision,2),str(int(bad[0])),str(alarms['不']),str(alarms['我'])], [str(int(h[0])),str(int(y[0])),*interval_strings(100*recall,2),f'{prev[0]*100:.3f}',str(int(sh[0]))]

def estimates(mode):
    paired=mode=='grid';size=H if paired else N
    with gzip.open(ORIG/f'{mode}-events.tsv.gz','rt') as src:
        reader=csv.reader(src,delimiter='\t'); keys=next(reader); data=list(reader)
    # Reorder events into poem/cue sufficient contributions using the actual
    # seed and character, not the file's index columns.
    idx=t.tensor([(int(r[0])-S)*len(cues)+cues.index(r[1]) for r in data])
    values=t.tensor([[float(v) if v!='NA' else 0 for v in r[2:]] for r in data],dtype=t.double)
    data=dict(zip(keys[2:],values.T));data['n']=t.ones_like(data['high'])
    for lab in ('clip','mute'):
        eligible=(data[lab+'_n']>0).double()
        dose=data['act'] if lab=='mute' else data['excess']
        data[lab+'_on']=(dose>0).double()
        data[lab+'_ok']=eligible
        data[lab+'_subset']=data[lab+'_pp']*eligible
        data[lab+'_hi']=data[lab+'_pp']*data['high']
    per=t.stack([t.bincount(idx,weights=z,minlength=size*len(cues)).view(size,len(cues)) for z in data.values()],dim=2)
    sums=resample(per,10228 if paired else 10227)
    out={}
    for j,c in enumerate(cues):
        v=dict(zip(data,sums[:,j].T));n=v['n']; hi=v['high']
        z={key:col/n for key,col in v.items()}
        z['nc']=n;z['nh']=hi;z['np']=(per[:,j,list(data).index('n')]>0).sum().item()
        if paired:assert (n==H).all()
        pref=mode+' '+c+' '
        validate(pref+'n=',z['high'])
        assert f'n={int(n[0])} poems={z["np"]} high={int(hi[0])} ' in one(pref+'n=')[1]
        validate(pref+'P stock',z['stock'],z['clip'],z['mute'])
        validate(pref+'loss_pp',z['clip_pp'],z['mute_pp'],z['n64_pp'])
        validate(pref+'Δ log odds',z['clip_logodds'],z['mute_logodds'])
        validate(pref+'raw P',z['raw'],z['clip_raw_pp'],z['mute_raw_pp'])
        if z['mute_pp'][0]>0:
            z['ratio']=100*v['clip_pp']/v['mute_pp'];validate(pref+'clip/full %',z['ratio'])
        if hi[0]>0:validate(pref+'high only',v['clip_hi']/hi,v['mute_hi']/hi)
        if paired:validate(pref+'equal forced',z['equal_pp'],z['equal_logodds'])
        log(pref+'high=%d/%d'%(hi[0],n[0]),'poems',z['np'],'P(見)%',' '.join('%.3f'%(100*z[k][0]) for k in ('stock','clip','mute')),'loss pp clip',fmt(z['clip_pp'],3),'mute',fmt(z['mute_pp'],3))
        for lab in ('clip','mute'):
            ok=v[lab+'_ok'];doses=v[lab+'_on'];z[lab+'_ok_n']=int(ok[0]);z[lab+'_on_n']=int(doses[0])
            if not ok[0]:
                assert '0/%d positive doses'%doses[0] in one(pref+lab+' no matches')[1]
                continue
            target=v[lab+'_subset']/ok;other=v[lab+'_donor_pp']/ok;gap=target-other;wins=v[lab+'_beat']/ok
            validate(pref+lab+' matched=',target,other,gap,wins)
            assert f'matched={int(ok[0])}/{int(doses[0])} coverage={ok[0]/doses[0]:.6f} mean_donors={v[lab+"_n"][0]/ok[0]:.4f}' in one(pref+lab+' matched=')[1]
            z[lab+'_own']=target;z[lab+'_other']=other;z[lab+'_gap']=gap
            if c=='相':
                log('  '+lab,'matched %d/%d'%(ok[0],doses[0]),'self',fmt(target,3),'other',fmt(other,3),'gap',fmt(gap,3),'win',fmt(wins))
        if c=='相': log(pref+'clip/full %',fmt(z['ratio'],2),'nats clip',fmt(z['clip_logodds']),'mute',fmt(z['mute_logodds']))
        if paired and j<3:log(pref+'equal-dose 0.10 pp',fmt(z['equal_pp'],3),'Δlog odds',fmt(z['equal_logodds']))
        out[c]=z
    return out

def rule(n,g):
    groups={};dif=[]; ctrl_fields=[]
    for start,c in zip([3,6,9],cues[:3]):
        names=cues[start:start+3]
        avg={k:sum(g[x][k] for x in names)/3 for k in ['stock','mute_pp','clip_pp','clip_logodds','mute_logodds','equal_pp','equal_logodds']}
        groups[c]=avg
        validate('GRID control mean for '+c+' '+names+' P ',avg['stock'],avg['clip_pp'],avg['mute_pp'])
        log('controls',c,names,'clip',fmt(avg['clip_pp']),'mute',fmt(avg['mute_pp']))
        ctrl_fields.extend('0' if avg[k][0]==0 else f'{avg[k][0]:.6f}' for k in ['clip_pp','mute_pp'])
        for name in [names]+(['聽','夢'] if c=='相' else []):
            ref=avg if len(name)>1 else g[name]
            for lab in ['clip_pp','mute_pp','clip_logodds','mute_logodds','equal_pp','equal_logodds']:
                delta=g[c][lab]-ref[lab];validate('PAIRED '+c+' minus '+name+' '+lab+' ',delta)
                if c=='相' and lab=='clip_pp':
                    dif.append(delta);log('paired clip loss difference 相 minus',name,fmt(delta))
    ctrl_fields.append(f'{g["得"]["mute_pp"][0]:.3f}')
    validate('natural 聽 n64 cue-only mute',n['聽']['n64_pp'])
    assert ci(n['聽']['n64_pp'])[1]>1
    log('positive control natural 聽 L1 n64 mute',fmt(n['聽']['n64_pp']),'pp > 1')
    full=[a['相']['mute_pp'] for a in [n,g]];tail=[a['相']['clip_pp'] for a in [n,g]]
    matched=g['相']['clip_ok_n'];dosed=g['相']['clip_on_n']
    gap=g['相']['clip_gap']; assert matched>=100 and matched>=.90*dosed and len(dif)==3
    validate('grid clip donor difference',gap)
    assert all(ci(e)[1]>0 for e in full+tail+dif+[gap])
    assert all(ci(e)[2]<.1 for e in tail)
    assert ci(g['相']['mute_gap'])[1]<0<ci(g['相']['mute_gap'])[2]
    log('Positive vote SUPPORTED; preferential tail vote SUPPORTED; material >0.10 pp REFUTED. Matched clip coverage',matched,'of',dosed,'passes 90% and 100. Full-mute donor difference unresolved.')
    for lab in ('clip','mute'):
        for c in '聽夢':
            a,b=[z[c][lab+'_pp'] for z in (n,g)]
            validate('SHARED 97.5% intervals natural/grid '+lab+' '+c,a,b,level=97.5)
            positive=all(ci(x,97.5)[1]>0 for x in (a,b))
            log('97.5%',lab,c,'natural',fmt(a,6,97.5),'grid',fmt(b,6,97.5),'shared positive',positive)
            assert positive==(lab=='mute')
    log('All registered claims rederived; no equivalence inference from zero-dose cells.')
    return ctrl_fields

def map_claims(n,g,prec,rec,ctrl):
    # Numeric ledger by line, with every entry tied to the estimate tested on
    # that line, including repeated numbers in other contexts and fixed design values.
    ccut,=[r for r in csv.DictReader((OLD/'cuts-C.tsv').open(),delimiter='\t') if (r['layer'],r['neuron'])==('1','97')]
    unit=ccut['neuron'];layer=ccut['layer']
    def value(row,key,times=1):
        v=times*row[key][0]
        return f'{v:.3f}' if v!=0 else '0'
    def probabilities(z):return [value(z,k,100) for k in ('stock','clip','mute')]
    def both_count(z):return [str(int(z[k][0])) for k in ['nh','nc']]
    def row(z):
        return both_count(z)+[value(z,'stock',100)]+sum([interval_strings(z[k]) if z[k][0]!=0 else ['0'] for k in ['clip_pp','mute_pp']],[])
    ri=n['相'];gi=g['相']
    def top(mode):
        line,=[line for line in receipt.splitlines() if line.startswith(mode+' 相 clip top loss 知 ')]
        return re.findall(r'\d+\.\d+',line)
    b={2:['1'],4:['102'],8:[layer,unit],10:['90','02',unit,ccut['threshold_ge'],ccut['hits'],ccut['fires'],ccut['support']],
       12:prec,13:rec,15:['0.10',unit],17:probabilities(ri)+interval_strings(ri['clip_pp'])+interval_strings(ri['mute_pp'])+interval_strings(ri['ratio'],2),
       19:[str(H)],23:row(gi),24:row(g['聽']),25:row(g['夢']),27:ctrl,
       29:[str(gi['clip_ok_n']),layer,unit,value(gi,'clip_own'),value(gi,'clip_other'),*interval_strings(gi['clip_gap']),str(gi['mute_ok_n']),str(gi['mute_on_n']),*interval_strings(gi['mute_gap'])],
       31:[str(N),'0.85',str(T),'95',str(B)],35:[*both_count(n['聽']),*both_count(n['夢']),value(n['聽'],'mute_pp'),value(n['夢'],'mute_pp'),'97.5'],
       37:['0.10',*[value(g[c],'equal_pp') for c in '相聽夢']],39:top('natural'),43:[unit]}
    index={1:['102',str(N),prec[2],rec[2],str(H),layer,unit,value(gi,'clip_pp'),value(g['聽'],'clip_pp'),*[value(g[c],'mute_pp') for c in '相聽夢']]}
    follow={1:[unit,'102',layer,unit,*top('natural'),str(cut)]}
    raw=(ORIG/'brief.md').read_text();assert raw.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D102')
    assert all(x in raw for x in ['## Verified','## What it means','## Open questions'])
    assert len((ORIG/'index_line.txt').read_text().splitlines())==1
    extra=json.loads((ORIG/'followups.json').read_text());assert len(extra)<=2 and all(set(x)=={'title','goal'} and all(isinstance(u,str) and u for u in x.values()) for x in extra)
    for fn,ledger in [('brief.md',b),('index_line.txt',index),('followups.json',follow)]:
        total=0
        for i,line in enumerate((ORIG/fn).read_text().splitlines(),1):
            nums=re.findall(r'[-+]?\d+(?:\.\d+)?',line)
            assert nums==ledger.get(i,[]),(fn,i,nums,ledger.get(i))
            assert all(x in report for x in nums)
            if nums:log(fn+':'+str(i),' '.join(nums))
            total+=len(nums)
        assert total==sum(map(len,ledger.values()))
        log(fn,'tokens present and supported by source and replay %d/%d'%(total,total))
    log('Format and artifact checks PASS. Precision/recall and writing statements supported at printed precision.')

def main():
    assert receipt.endswith('D102-v COMPLETE replay PASS, D102 files and weights unchanged\n')
    assert 'PRE replay.py sha256 '+sha(HERE/'replay.py') in receipt
    log(receipt.rstrip());log('D102-v analysis',datetime.now().astimezone().isoformat(),'sha256',sha(HERE/'analyze.py'))
    for p in ORIG.iterdir():
        if p.is_file():assert 'D102 source '+p.name+' '+sha(p) in receipt
    log('2026-12-27 verifier bookkeeping: initial token ledger omitted the 1 in frontmatter daughter-eim1 and asserted at brief line 2. Added that identifier to the expected tokens, no estimate or rule changed.')
    log('Bootstrap',B,'whole-poem replicates, 95% unless noted, seeds 10227 natural and 10228 grid.')
    p,r=read_test();n=estimates('natural');g=estimates('grid');ctrl=rule(n,g)
    log('D102 output checks (including secondary intervals)',dict(checked))
    map_claims(n,g,p,r,ctrl)
    for filepath in [HERE/'PREREG.md',WD/'model.safetensors']:
        assert 'POST '+filepath.name+' sha256 '+sha(filepath) in receipt
        log('FINAL',filepath.name,'sha256',sha(filepath))
    log('D102-v calculation and numerical trace PASS')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8') as f:
        try:main()
        except Exception:
            log(traceback.format_exc());raise
    print('Completed numerical audit. See output.txt.',dict(checked))
