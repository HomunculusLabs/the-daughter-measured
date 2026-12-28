"""D136. Run from this directory: dispatcher/dpy analyze.py | tee output.txt"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import csv,json,os,time,math,hashlib,resource
from unittest.mock import patch
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
HERE=Path.cwd()
assert Path(__file__).resolve().parent==HERE
D87=HERE.parent/'20261225-burn-D87'
TOOLS=HERE.parent.parent/'tools'
ROOT=Path('~/Projects/daughter-eim1')
WD=ROOT/'weights/daughter-eim1'
WF=WD/'model.safetensors'
WANT='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
for x in (D87,TOOLS):sys.path.insert(0,str(x))
from np_env import np
from numpy_port import NumpyDaughter
from common import load
import torch
import archived as ar
from archived import TEMPS,EDGES,U

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def pin_files():
    paths={'weights':WF,'config':WD/'config.json','daughter.py':ROOT/'daughter.py','common.py':TOOLS/'common.py',
           'archived_page':ar.PAGE,'D13_page':ar.D13,'D87-v_brief':D87.parent/'20261225-burn-D87-v/brief.md',
           'Chromium':'/usr/lib/chromium/chromium'}
    for n in ['anchors.json','np_env.py','numpy_port.py','tables.py']:paths['D87/'+n]=D87/n
    for n in ['PREREG.md','analyze.py','archived.py','isolate.py','browser.sh','controller.js','access.js']:paths[n]=HERE/n
    hashes={k:sha(p) for k,p in paths.items()}
    for k,h in hashes.items():print('sha256 START',k,h)
    assert hashes['weights']==WANT and hashes['archived_page']==hashes['D13_page']==ar.PIN
    for n,p in [('np_env',D87),('numpy_port',D87),('tables',D87),('common',TOOLS),('daughter',ROOT),('archived',HERE),('isolate',HERE)]:
        assert Path(sys.modules[n].__file__).resolve()==(p/(n+'.py')).resolve()
    return paths,hashes

def enc(m,text):
    ids=m.encode(text); assert m.decode(ids)==text;return ids

def make_cases(m,fixtures):
    cases={f'anchor{i}':d['input_ids'] for i,d in enumerate(fixtures,1)}
    assert len(cases)==6 and all(len(ids)<=128 for ids in cases.values())
    cyc=lambda s,n=194:enc(m,(s*n)[:n])
    cases['constant']=cyc('幸')
    cases['duplicate']=cyc('貓貓的幸＊幸幸的貓。')
    cases['unknown']=cyc('＊'*30+'我')
    bias=m.W['bias'][0].numpy()
    rare=sorted(range(384),key=lambda i:(bias[i],i))[:16]
    cases['rare']=np.random.default_rng(136).choice(rare,size=194,replace=True).tolist()
    print('16 lowest bias (ties by id)',rare,repr(m.decode(rare)),'distinct drawn',len(set(cases['rare'])))
    print('stress ids',[(x,m.id[x]) for x in '貓幸＊'])
    for word in '我你':cases['twin'+word]=cyc(word,64)+cyc('貓我愛你。幸你愛我。~我的名字',130)
    for seed in (136001,136002):
        cases[f'poem{seed}']=enc(m,m.generate('~',n=193,temperature=0.85,seed=seed))
    assert all(len(ids)==194 for name,ids in cases.items() if not name.startswith('anchor'))
    assert len({tuple(v) for v in cases.values()})==len(cases)
    Path('inputs.json').write_text(json.dumps(cases,ensure_ascii=False,indent=None)+'\n')
    print('inputs.json sha256',sha('inputs.json'),'anchors',len(fixtures),'novel streams',len(cases)-len(fixtures),'total sequences',len(cases))
    return cases

def references(m,ports,cases,fixtures):
    # Evaluate each maximal causal page once. Ignore replay rows when stitching;
    # separately check the endpoint rows seen in the actual generate loop below.
    ref={k:{} for k in ['stock','np64','np32','copy']}
    checks=[]
    for name,ids in cases.items():
        gr={k:[] for k in ref}; start=skip=0
        while True:
            seg=ids[start:start+128]; cache={}
            y=m.forward(torch.tensor([seg]),cache)[0].numpy()
            gr['stock'].append(y[skip:]); gr['copy'].append(cache['copy'][0].sum(-1).numpy()[skip:])
            for k,port in ports.items():gr[k].append(port.forward(seg)[skip:])
            if start+128>=len(ids):break
            start+=64;skip=64
        for k in gr:
            ref[k][name]=np.concatenate(gr[k]);assert len(ref[k][name])==len(ids)
    for i,d in enumerate(fixtures,1):
        name=f'anchor{i}'; where=d['check_ids']
        dx=np.abs(np.exp(ref['stock'][name][-1,where])-np.exp(d['stock_logp'])).max()
        dc=abs(ref['copy'][name][-1]-d['copy_mass'])
        checks.append(max(dx,dc)<=1e-12)
        print(f'D87 fixture {name} length={len(cases[name])} checked={len(where)} endpointPerr={dx:.9g} copyErr={dc:.9g} copy={d["copy_mass"]:.12g}')
    print('D87 fixture endpoints',sum(checks),'of',len(checks),'checked entries',sum(len(d['check_ids']) for d in fixtures),'tol=1e-12')
    assert all(checks)
    return ref

def tv(a,b):return np.abs(a-b).sum(axis=-1)*.5

def exp64(x):return np.exp(np.asarray(x,dtype=np.float64))

def both_metrics(a,b,labels,tag,*,mass_limit=1e-5,verbose=True):
    # All calls are ordered test, reference. The probability error includes any
    # mass drift; do NOT renormalize raw outputs, including after exponentiation.
    a=np.asarray(a,dtype=np.float64); b=np.asarray(b,dtype=np.float64)
    assert a.shape==b.shape==(len(labels),384) and len(labels)>0
    bad=sum(int((~np.isfinite(x)|(x<0)).sum()) for x in (a,b))
    mass=max(float(np.max(np.abs(x.sum(1)-1))) for x in (a,b))
    vals=tv(a,b); it=int(vals.argmax()); vmax=vals[it];err=np.abs(a-b);peak=err.max()
    pi,pj=np.unravel_index(err.argmax(),err.shape)
    flips=np.flatnonzero(a.argmax(1)!=b.argmax(1));clear=0
    for i in flips:
        top=np.sort(b[i])[-2:]; margin=top[1]-top[0]
        clear+=int(margin>2e-5)
        if verbose:print(f'FLIP {tag} {labels[i]} {b[i].argmax()}->{a[i].argmax()} gap={margin:.12g}')
    ok=bool(bad==0 and mass<=mass_limit and vmax<=2e-5 and peak<=1e-5 and not clear)
    if verbose:
        print(f'{tag} {"PASS" if ok else "FAIL"} rows={len(a)} entries={a.size} meanTV={vals.mean():.9g} maxTV={vmax:.9g} worst={labels[it]} maxPerr={peak:.9g} at={labels[pi]}/id{pj} maxMassErr={mass:.9g} bad={bad} topChanges={len(flips)} clear={clear}')
    return ok,float(vmax)

def raw(cases,ref,run):
    def stack(d):return np.concatenate([d[k] for k in cases])
    def browser(mode,k):return stack({key:d[k] for key,d in run[mode].items()})
    def mask_names(names):return np.array([key in names for key,t in coords])
    coords=[(key,t) for key,ids in cases.items() for t in range(1,len(ids)+1)]
    labels=np.array([f'{key}@{t}' for key,t in coords]);stream=mask_names(run['stale'])
    blocks={'anchors':~stream,'streams':stream,'repeated_or_rare':mask_names(('constant','duplicate','unknown','rare'))}
    for n in EDGES:blocks[f't{n}']=np.array([t==n for key,t in coords])&stream
    logs={k:stack(ref[k]) for k in ['stock','np64','np32']}
    logs['public']=browser('public','pub'); logs['inner']=browser('tap','internal');logs['reverse']=browser('reverse','internal')
    logs['stockCast']=logs['stock'].astype('<f4')
    public=logs['public']; inner=logs['inner']
    assert public.dtype==np.float32 and inner.dtype==np.float64
    assert all(z.shape==(len(coords),384) for z in logs.values())
    trace_equal=np.array_equal(public,browser('tap','pub'))
    assert trace_equal,'the taps changed output'
    print('\nRAW first prefix=1. exp(double(log)), no mask, no temperature, no renormalization. TV=half L1.')
    print('bars mass=1e-5 maxPerr=1e-5 maxTV=2e-5 top margin=2e-5; finite nonnegative; test/reference')
    print('rows',len(coords),'entries',public.size,'prefix observations (includes shared prefixes), distinct input ids',len({k for ids in cases.values() for k in ids}))
    print('public f32 logs sha256',ar.sha(public.tobytes()),'tap and public identical',trace_equal)
    print('internal f64 logs sha256',ar.sha(inner.tobytes()),'stock f64 logs sha256',ar.sha(logs['stock'].tobytes()))
    print('public vs rounded inner unequal logs',np.count_nonzero(public!=inner.astype('<f4')),'public vs rounded stock unequal logs',np.count_nonzero(public!=logs['stockCast']))
    cmass=browser('tap','copy'); copyerr=np.max(abs(cmass-stack(ref['copy'])))
    print(f'JS pre-scatter copy mass vs stock maxAbs={copyerr:.9g}')
    probs={k:exp64(z) for k,z in logs.items()}
    for k in logs:
        if k=='stock':continue
        print('logs',k,'vs stock unequal',np.count_nonzero(logs[k]!=logs['stock']),f'maxLogErr={np.abs(logs[k]-logs["stock"]).max():.9g}')
    gates=[]
    for k,l in [('public','stock'),('np32','stock'),('np64','stock'),('public','np32'),('public','np64')]:
        ok,_=both_metrics(probs[k],probs[l],labels,f'RAW {k}/{l}');gates.append(ok)
    for k,mask in blocks.items():
        both_metrics(probs['public'][mask],probs['stock'][mask],labels[mask],f'RAW[{k}] public/stock')
    print('unknown id=1 unmasked after ~ public=',format(probs['public'][0,1],'.12g'),'stock=',format(probs['stock'][0,1],'.12g'),'raw public winners id1=',int((public.argmax(1)==1).sum()))
    for key in cases:
        idx=mask_names([key]);pt=probs['public'][idx];st=probs['stock'][idx];np64=probs['np64'][idx];np32=probs['np32'][idx]
        print(f'case {key} n={len(pt)} public maxTV vs stock={tv(pt,st).max():.9g} np64={tv(pt,np64).max():.9g} np32={tv(pt,np32).max():.9g} endpointTV={tv(pt[-1],st[-1]):.9g} endpointCopyError={abs(cmass[idx][-1]-ref["copy"][key][-1]):.9g}')
    print('\nPRECISION')
    prec_ok,v=both_metrics(probs['inner'],probs['stock'],labels,'inner/stock')
    prec_ok=prec_ok and v<=1e-11 and np.any(inner!=logs['stock']) and np.array_equal(inner.astype('<f4'),public)
    for k,l in [('public','inner'),('public','stockCast'),('reverse','inner'),('np32','np64')]:
        both_metrics(probs[k],probs[l],labels,k+'/'+l)
    print('reverse/inner unequal logs',np.count_nonzero(logs['reverse']!=inner),'unequal f32 logs',np.count_nonzero(logs['reverse'].astype('<f4')!=public))
    wrong=exp64(browser('lastOnly','pub')); loss=tv(wrong,probs['public'])
    print(f'control: last copy only vs public maxTV={loss.max():.9g} at={labels[loss.argmax()]} rows_over_1e-3={sum(loss>1e-3)} maxMassErr={np.max(np.abs(wrong.sum(1)-1)):.9g}')
    # Also normalize this intentionally broken result to test more than lost mass.
    norm=wrong/wrong.sum(1,keepdims=True); other=probs['public']/probs['public'].sum(1,keepdims=True)
    print(f'control: last copy only renormalized both maxTV={tv(norm,other).max():.9g}')
    return all(gates),bool(prec_ok),bool(loss.max()>1e-3)

def sampling_path(m,ids,temp,override=None):
    """Run generate itself. Read probabilities from the multinomial argument, force
    the next *input* id rather than letting a random decision change the history.
    Optional override only replaces forward log rows for the same-log control.
    """
    original=m.forward; windows={}; recorded={}; logrows={};t=128
    def observe(x):
        if t in EDGES:windows[t]=x[0].tolist()
        if override is not None:
            z=override.get(t)
            if z is None:return torch.zeros((1,1,384),dtype=torch.float64)
            return torch.tensor(z,dtype=torch.float64)[None,None,:]
        y=original(x)
        if t in EDGES:logrows[t]=y[0,-1].clone().numpy()
        return y
    def force(p,n,generator=None):
        nonlocal t
        assert n==1 and tuple(p.shape)==(384,)
        if t in EDGES:recorded[t]=p.clone().numpy()
        chosen=ids[t];t+=1
        return torch.tensor([chosen])
    with patch.object(m,'forward',observe),patch.object(torch,'multinomial',force):
        text=m.generate(m.decode(ids[:128]),len(ids)-128,temperature=temp,seed=136)
    assert m.encode(text)==ids and t==len(ids)
    return recorded,windows,logrows

def transform(z,temp,masked=True):
    x=np.array(z,dtype=np.float64,copy=True)
    if masked:x[1]=-np.inf
    p=np.exp((x-x.max())/temp); return p/p.sum()

def boundaries(m,cases,ref,run):
    stream=run['stale']; truth=run['public']; tap=run['tap']
    state_ok=True;sample_ok=True
    counts={k:0 for k in ('k','next','v')}; differences=counts.copy()
    slide_tv=[]; allstates=0; logdiff=innerdiff=zero=0; nids=0; raw_err=[]
    names=[];draws=[];u_fail=0;tap_fail=0;alt_fail=0;max_jump=[]
    rows={k:[] for k in ('JS','stock','np64','np32','stockOnJS','noMask','noTemp')}
    table=[]
    for name in stream:
        ids=cases[name]; pub=truth[name]['pub'];ed=truth[name]['edges']
        assert set(ed)==set(EDGES)==set(tap[name]['edges'])
        common={t:pub[t-1] for t in EDGES}
        # Unmodified production generate on forced inputs and a paired control
        # feeding it actual JS logits, never letting output feedback choose ids.
        real=[sampling_path(m,ids,temp) for temp in TEMPS]
        equal=[sampling_path(m,ids,temp,common) for temp in TEMPS]
        assert np.array_equal(stream[name]['pub'][:128],pub[:128])
        for t in EDGES:
            cap=tap[name]['edges'][t];state=cap['state'];window=state['ids']
            expected=ids[t-(128 if t in (128,192) else 65):t]
            allstates+=1
            nids+=int(window==expected and all(w[t]==expected for p,w,y in real+equal))
            for k in counts:
                counts[k]+=state['cells'][k];differences[k]+=state['diff'][k]
            logdiff+=state['logDiff'];innerdiff+=state['innerDiff'];zero+=state['zeroErrors']
            x=exp64(pub[t-1]);y=exp64(ref['stock'][name][t-1]);raw=tv(x,y)
            stale=tv(x,exp64(stream[name]['pub'][t-1]))
            if t in (129,193):slide_tv.append((stale,name,t))
            for j,temp in enumerate(TEMPS):
                names.append(f'{name}@{t}/T{temp}');s=cap['samples'][j]; drawn=ed[t]['samples'][j]['draws']
                js=np.array(s['p'],dtype=np.float64); py,_,lp=real[j];py=py[t]
                raw_err.append(tv(exp64(lp[t]),y))
                paired=equal[j][0][t];np64=transform(ref['np64'][name][t-1],temp);np32=transform(ref['np32'][name][t-1],temp)
                unmasked=transform(pub[t-1],temp,False);unheated=transform(pub[t-1],1)
                for k,z in [('JS',js),('stock',py),('np64',np64),('np32',np32),('stockOnJS',paired),('noMask',unmasked),('noTemp',unheated)]:rows[k].append(z)
                expected_draws=np.searchsorted(js.cumsum(),U,side='right')
                stockdraws=np.searchsorted(py.cumsum(),U,side='right')
                assert len(drawn)==len(U)
                u_fail+=int(np.count_nonzero(expected_draws!=drawn));tap_fail+=int(np.count_nonzero(np.array(s['draws'])!=drawn))
                alt_fail+=int(np.count_nonzero(stockdraws!=drawn));draws.extend(drawn)
                if temp==0.85:max_jump.append((tv(js,x),name,t,x[1],js[1]))
                table.append([name,t,len(window),temp,raw,stale,x[1],js[1],tv(js,py),max(abs(js-py)),tv(js,np64),tv(js,np32),tv(js,paired),tv(js,unmasked),tv(js,unheated),np.argmax(js),np.argmax(py)])
    print('\nSLIDE active memory lengths total:visible 128:128 129:65 192:128 193:65')
    print('matching visible id lists (browser and stock generate and expected)',nids,'of',allstates)
    print('live/fresh active slots: cells',counts,'unequal',differences,'first delayed half nonzero',zero,'public log differences',logdiff,'internal log differences',innerdiff)
    print('stock generate endpoint vs stitched stock maxTV',f'{max(raw_err):.9g}')
    state_ok=bool(nids==allstates and not any(differences.values()) and not (logdiff or innerdiff or zero) and max(raw_err)<=1e-11)
    for t in EDGES:
        a,b=(truth['twin'+c]['pub'][t-1] for c in '我你')
        if t>=129:state_ok=state_ok and np.array_equal(a,b)
        print(f'twins differing only in discarded prefix t={t} public TV={tv(exp64(a),exp64(b)):.9g} unequalLogs={np.count_nonzero(a!=b)}')
    for t in [129,193]:
        v=[x for x in slide_tv if x[2]==t];print('STALE control t',t,' '.join(f'{name}={dv:.9g}' for dv,name,_ in v))
    maxst=max(slide_tv)
    print(f'STALE restoring retained .k after each replay: maxTV={maxst[0]:.9g} at={maxst[1]}@{maxst[2]} above_bar={sum(v>1e-3 for v,_,_ in slide_tv)}/{len(slide_tv)} (second slide cumulative)')
    print('\nSAMPLING distributions before draws: sample() weights/sum vs stock generate() multinomial argument; D87 rows transformed in double. Mask id 1; T',TEMPS)
    print('bars mass=1e-12, mask=0, other bars as RAW; same-log TV=1e-11')
    rows={k:np.stack(v) for k,v in rows.items()};names=np.array(names);js=rows['JS']
    for k in ['stock','np64','np32','stockOnJS']:
        ok,v=both_metrics(js,rows[k],names,'DRAW JS/'+k,mass_limit=1e-12)
        sample_ok=sample_ok and ok and (k!='stockOnJS' or v<=1e-11)
    for k,i in [('before',np.array([r[1] in (128,192) for r in table])),('after',np.array([r[1] in (129,193) for r in table]))]+[(f't{t}',np.array([r[1]==t for r in table])) for t in EDGES]+[(f'T{temp}',np.array([r[3]==temp for r in table])) for temp in TEMPS]:
        both_metrics(js[i],rows['stock'][i],names[i],'DRAW['+k+'] JS/stock',mass_limit=1e-12)
    maskerr=max(abs(rows[k][:,1]).max() for k in ('JS','stock','np64','np32','stockOnJS'))
    print('id 1 max sampled probability (all tested masked laws)',maskerr,'unknown selected',draws.count(1))
    print('JS probe fractions',U,'choices',len(draws),'JS/CDF mismatches',u_fail,'public/tap mismatches',tap_fail,'JS/stock common-CDF mismatches',alt_fail)
    sample_ok=bool(sample_ok and not(u_fail or tap_fail or maskerr or draws.count(1)))
    controls=[];default=np.array([r[3]==0.85 for r in table])
    for k in ('noMask','noTemp'):
        v=tv(js[default],rows[k][default]);controls.append(v.max()>1e-3)
        print(f'control {k} T0.85 maxTV={v.max():.9g} at={names[default][v.argmax()]} over_1e-3={sum(v>1e-3)}/{len(v)}')
    d,key,t,p1,q1=max(max_jump);print(f'largest raw->draw shift at default T0.85 TV={d:.9g} case={key}@{t} raw_unknown={p1:.9g} sampled_unknown={q1:.9g}')
    with open('boundary.tsv','w',encoding='utf8',newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow('case prefix visible T rawTV_vs_stock staleTV rawP1 drawP1 drawTV_vs_stock drawMaxAbs_vs_stock drawTV_vs_np64 drawTV_vs_np32 drawTV_sameLog drawTV_noMask drawTV_noTemp drawTopJS drawTopStock'.split())
        w.writerows(table)
    print('boundary.tsv rows',len(table),'sha256',sha('boundary.tsv'),'JS draw rows f64 sha256',ar.sha(js.tobytes()))
    return bool(state_ok),sample_ok,bool(maxst[0]>1e-3),all(controls)

def illustration(m,cases,run):
    print('\nSAMPLER PATH sanity checks (illustrative, not gates)')
    expected='。~荷雨。 歲月。 愛我嗎？我也愛你。千年昨？~你的名字。早相候。聞月影。~你的'
    print('Sources Index seed=7 default 0.85 length=40 match',run['example']==expected,'expected',repr(expected),'observed',repr(run['example']))
    prompt=m.decode(cases['poem136001'][:128]); seed=136
    pairs=run['public']['poem136001']['edges'][128]['replay'];assert len(pairs)==8
    assert m.decode([k for u,k in pairs])==run['slide']
    native=m.generate(prompt,8,temperature=.85,seed=seed)[len(prompt):]
    fractions=iter(pairs)
    def cdf(p,n,generator=None):
        u,_=next(fractions)
        return torch.tensor([int(np.searchsorted(p.numpy().cumsum(),u,side='right'))])
    with patch.object(torch,'multinomial',cdf):replay=m.generate(prompt,8,temperature=.85,seed=seed)[len(prompt):]
    print('browser seed=136 on poem136001[:128] random fractions and chosen ids',pairs)
    print('8 draws at T=0.85, same numerical seed=136 browser',repr(run['slide']),'stock',repr(native),'stock with browser fractions and inverse CDF',repr(replay))
    print('common-random replay matches',int(sum(x==y for x,y in zip(replay,run['slide']))),'of',len(replay),'native text equal',native==run['slide'])

def main():
    start=time.monotonic(); print('D136 20261227 | D87-v corrected brief; preregistered archived worker vs Python')
    paths,pins=pin_files();m=load(threads=1)
    print('Python',sys.version.split()[0],'torch',torch.__version__,'NumPy',np.__version__,'stock',m.embed.dtype,m.embed.device,'threads',torch.get_num_threads(),'nice',os.nice(0))
    assert m.embed.dtype==torch.float64 and m.embed.device.type=='cpu' and torch.get_num_threads()==1
    ports={k:NumpyDaughter.load(dtype=d) for k,d in [('np64',np.float64),('np32',np.float32)]}
    source=ar.extract(m,ports['np32'])
    doc=json.loads((D87/'anchors.json').read_text()); assert doc['sha256']==WANT
    fixtures=doc['cases'];cases=make_cases(m,fixtures)
    ref=references(m,ports,cases,fixtures)
    run=ar.execute(source,cases,m)
    raw_ok,precision,dup=raw(cases,ref,run)
    slide,sample,stale,draw=boundaries(m,cases,ref,run)
    illustration(m,cases,run)
    Path('poem.txt').write_text(m.generate('~',n=80,temperature=.85,seed=20261227),encoding='utf-8')
    print('poem.txt stock seed=20261227 n=80 T=0.85 sha256',sha('poem.txt'))
    post={k:sha(p) for k,p in paths.items()}
    print('sha256 END weights',post['weights'],'page',post['archived_page'],'PREREG.md',post['PREREG.md'])
    print('all hashed sources unchanged',post==pins,'count',len(pins));assert post==pins
    scores=dict(RAW=raw_ok,PRECISION=precision,SLIDE=slide,SAMPLING=sample)
    controls=dict(duplicate=dup,stale=stale,mask_and_temperature=draw)
    print('GATES',scores,'passed',sum(scores.values()),'of',len(scores),'power',controls)
    verdict='SUPPORTED' if all(scores.values()) else ('REFUTED' if not raw_ok and not sample else 'PARTIALLY')
    print('D136 VERDICT',verdict,'controls',('PASS' if all(controls.values()) else 'QUALIFY'),'elapsed_sec',round(time.monotonic()-start,3))

if __name__=='__main__':
    with torch.no_grad():main()
