"""D136-v. From this directory use: dispatcher/dpy verify.py
Only D136 code reused: reviewed isolate.Browser for transport and namespace; not their extraction, probe or metrics.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import base64, csv, hashlib, json, os, re, resource
from datetime import datetime
from unittest.mock import patch
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
HERE=Path.cwd()
assert Path(__file__).resolve().parent==HERE
orig=HERE.parent/'20261227-burn-D136'
anchor=HERE.parent/'20261225-burn-D87'
tools=HERE.parents[1]/'tools'
proj=Path('~/Projects/daughter-eim1')
wd=proj/'weights/daughter-eim1'
source_dir=Path('Sources')
page=source_dir/'sampler/sampler-page.html'
source_index=source_dir/'Sources Index.md'
weight=wd/'model.safetensors'
stock_pin='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
receipt=(orig/'output.txt').read_text()
sha=lambda data: hashlib.sha256(data).hexdigest()
def filehash(f):
    with f.open('rb') as src: return hashlib.file_digest(src,'sha256').hexdigest()
def line(key):
    hits=[s for s in receipt.splitlines() if s.startswith(key)]
    assert len(hits)==1, (key,len(hits))
    return hits[0]
def confirm(key,*fragments):
    text=line(key)
    assert all(str(x) in text for x in fragments), (text,fragments)

def sources():
    print('D136-v fresh worker, same model | 20261227 | reviewed sibling isolate.Browser transport only')
    paths={'weights':weight,'config':wd/'config.json','common.py':tools/'common.py','daughter.py':proj/'daughter.py',
           'archived_page':page,'D13_page':HERE.parent/'20261224-wave2-D13/raw/sampler-page.html',
           'D87-v_brief':HERE.parent/'20261225-burn-D87-v/brief.md','Chromium':Path('/usr/lib/chromium/chromium')}
    for item in ['anchors.json','np_env.py','tables.py','numpy_port.py']: paths['D87/'+item]=anchor/item
    for item in ['PREREG.md','analyze.py','archived.py','controller.js','access.js','browser.sh','isolate.py']: paths[item]=orig/item
    pins={k:filehash(p) for k,p in paths.items()}
    assert dict(re.findall(r'^sha256 START (\S+) (\w+)$',receipt,re.M))==pins
    assert pins['weights']==stock_pin
    assert pins['archived_page']==pins['D13_page'] and pins['archived_page'] in source_index.read_text()
    assert pins['isolate.py']=='12d6796be4f6cc6c06b3286577866894426c1995906dbae2089edf1cb207d014'
    print('all',len(pins),'original pinned source digests reproduced before run; stock',pins['weights'],'page',pins['archived_page'])
    paths.update({'sibling/'+p.name:p for p in orig.iterdir() if p.is_file()})
    paths.update({'verifier/'+k:HERE/k for k in ['PREREG.md','verify.py','browser.sh','driver.js','probe.js']})
    paths['sources index']=source_index
    before={p:filehash(p) for p in paths.values()}
    for label,p in sorted(paths.items()):
        print('sha256',label,before[p])
    for key in ['inputs.json','boundary.tsv','poem.txt']: assert before[orig/key] in receipt
    order=['PREREG.md','analyze.py','inputs.json','boundary.tsv','output.txt','brief.md']
    times=[(orig/k).stat().st_mtime for k in order]
    assert times==sorted(times)
    for k,t in zip(order,times): print('sibling mtime',k,datetime.fromtimestamp(t).astimezone().isoformat())
    print('chronology and PREREG start/end pins consistent; cannot attest unrecorded runs')
    confirm('sha256 END weights ',stock_pin,pins['archived_page'],pins['PREREG.md'])
    brief=(orig/'brief.md').read_text()
    assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D136')
    assert re.findall(r'^## (.+)$',brief,re.M)==['Verified','What it means','Open questions']
    assert len((orig/'index_line.txt').read_text().splitlines())==1
    follow=json.loads((orig/'followups.json').read_text());assert 0<len(follow)<=2
    assert all(set(f)=={'title','goal'} and all(isinstance(s,str) and s for s in f.values()) for f in follow)
    for f in ['brief.md','index_line.txt','followups.json']:
        src=(orig/f).read_text(); nums=re.findall(r'\d+(?:\.\d+)?(?:[eE][+-]?\d+)?',src)
        missing=[n for n in nums if n not in receipt]
        print(f,'numbers',len(nums),'missing',missing,'in order',*nums)
        assert not missing
    print('follow-up schema and scope: browser finite grid question; not an observed result')
    return before

EDGES=(128,129,192,193)
TEMPS=(.1,.85,1.,1.6)
PROBES=[0.,1/2**32,1/32,.25,.5,.75,31/32,1-1/2**32]

def archive(m,ports):
    html=page.read_text()
    start='<script type="text/plain" id="worker">'
    assert html.count(start)==1
    source=html.split(start)[1].split('</script>',1)[0]
    meta_text=html.split('\nconst meta = ',1)[1].split(';\n',1)[0]
    meta=json.loads(meta_text)
    packed=html.split("\nconst packed = '",1)[1].split("';",1)[0]
    raw=base64.b64decode(packed,validate=True)
    assert 'id="temp" min=".1" max="1.6" step=".05" value=".85"' in html
    assert meta['c']==m.c and list(meta['page'])==list(m.vocab) and len(set(m.vocab))==384
    keys=[k for k,shape in meta['weights']]
    assert len(keys)==len(set(keys))==31 and set(keys)==set(m.W)
    # Compare against physical safetensors slices too, independent of NumPy/PyTorch loaders.
    f=weight.read_bytes(); off=8+int.from_bytes(f[:8],'little'); header=json.loads(f[8:off]); p=0
    for name,shape in meta['weights']:
        cell=header[name]; i,j=cell['data_offsets']
        assert cell['shape']==shape and cell['dtype']=='F32'
        buf=raw[p:p+j-i]; p+=j-i
        assert buf==f[off+i:off+j]
        x=np.frombuffer(buf,dtype='<f4').reshape(shape)
        assert np.array_equal(x,m.W[name].numpy())
        for port in ports.values():
            assert np.array_equal(x,port.w[name]) and list(m.vocab)==list(port.vocab) and meta['c']==port.cfg
    assert p==len(raw)
    confirm('archived worker bytes ',len(source.encode()),sha(source.encode()),sha(meta_text.encode()))
    confirm('embedded payload in RAM only ',len(raw),sha(raw))
    print('archive worker sha256',sha(source.encode()),'metadata',sha(meta_text.encode()),'payload',sha(raw))
    print('CPU stock, safetensors, D87 ports, page match',len(keys),'tables',p//4,'scalars',len(m.vocab),'characters; temperature slider and default confirmed')
    return source,meta,packed

def generate_cases(m):
    d=json.loads((anchor/'anchors.json').read_text()); assert d['sha256']==stock_pin
    cases={f'anchor{i+1}':row['input_ids'] for i,row in enumerate(d['cases'])}
    enc=lambda s:[m.id[c] for c in s]
    cases['constant']=[m.id['幸']]*194
    cases['duplicate']=enc(('貓貓的幸＊幸幸的貓。'*20)[:194])
    cases['unknown']=[m.id['我'] if j%31==0 else m.id['＊'] for j in range(1,195)]
    rare=np.argsort(m.W['bias'][0].numpy(),kind='stable')[:16]
    cases['rare']=rare[np.random.default_rng(136).integers(16,size=194)].tolist()
    assert set(cases['rare'])==set(rare)
    for c in '我你':cases['twin'+c]=enc(c*64+('貓我愛你。幸你愛我。~我的名字'*10)[:130])
    for seed in [136001,136002]: cases['poem'+str(seed)]=enc(m.generate('~',193,seed=seed,temperature=.85))
    assert list(cases.items())==list(json.loads((orig/'inputs.json').read_text()).items())
    assert m.id['＊']==1 and len(cases)==14 and all(len(ids)==194 for ids in list(cases.values())[6:])
    print('inputs regenerated',len(d['cases']),'anchors',len(cases)-len(d['cases']),'novel streams (194 each); full rare set',len(rare),m.decode(rare))
    poem=m.generate('~',n=80,seed=20261227,temperature=.85)
    assert poem.encode()==(orig/'poem.txt').read_bytes()
    print('stock poem.txt re-generated byte-identically: seed 20261227 length',len(poem),'sha256',sha(poem.encode()))
    return cases,d['cases']

def fixture(m,fixtures):
    dx=dc=0.; count=0
    for d in fixtures:
        cache={}; z=m.forward(torch.LongTensor([d['input_ids']]),cache=cache)
        err=np.abs(np.exp(z[0,-1,d['check_ids']].numpy())-np.exp(d['stock_logp']))
        dx=max(dx,err.max()); dc=max(dc,abs(cache['copy'][0,-1].sum().item()-d['copy_mass']));count+=err.size
    assert len(fixtures)==6 and max(dx,dc)<=1e-12
    print('D87 fixtures',len(fixtures),'of 6 checked probabilities',count,'max errors P',dx,'copy',dc,'tol 1e-12')

def edit(script,old,new):
    assert script.count(old)==1,old
    return script.replace(old,new)

def scripts(src):
    plain=src+(HERE/'probe.js').read_text()
    base=edit(plain,'    logProbs() {','    get notes(){return this.#memory;}\n    get unrounded(){return this.#lastLogProbs;}\n    logProbs() {')
    # The normal copy loop is unchanged. Construct the wrong duplicate accounting in parallel from the same joint law.
    tapped=edit(base,'    return probabilities.map(Math.log);','''    const bad = both.slice(0,c.vocab), used = new Set();
    seenCopy = 0;
    for (let j=memory.length; j--;) {
      let id = memory[j].word, amount = both[c.vocab+j];
      seenCopy += amount;
      if(!used.has(id)) bad[id]+=amount;
      used.add(id);
    }
    brokenRow=bad.map(Math.log);
    return probabilities.map(Math.log);''')
    tapped=edit(tapped,'let draw = rand() * sum;', 'seenDraw = probs.map(q=>q/sum); let draw = rand() * sum;')
    reverse=edit(base,'for (let i = 0; i < a.length; ++i) sum += a[i]*b[i];','for (let i=a.length;i--;) sum+=b[i]*a[i];')
    reverse=edit(reverse,'''for (let j = 0; j < vector.length; ++j) {
      sum += vector[j]*matrix[p++];
    }''','''for (let j=vector.length;j--;) sum+=matrix[i*vector.length+j]*vector[j];''')
    rebuild='for (const {word} of earlier) step(word, this.#memory);'
    stale=edit(plain,rebuild,rebuild+'''
          this.#memory.forEach((slot,i)=>{
            for (const addr in slot) if(addr!=='word') slot[addr].k.set(earlier[i][addr].k);
          });''')
    return {'public':plain,'tap':tapped,'stale':stale,'reverse':reverse}

def get_js(m,cases,source):
    src,meta,packed=source
    def js(d):return json.dumps(d,separators=(',',':'))
    def do(worker,tasks):
        return br.js('checkWorker('+js(worker)+','+js(tasks)+')')
    out={}
    with Browser() as br:
        assert br.js((HERE/'driver.js').read_text()) is True
        assert br.js('globalThis.spec='+js(meta)+';globalThis.encodedWeights='+js(packed)+';true') is True
        sanity=[dict(input='~今夜的月',temperature=.85,seed=7,count=1,length=40),dict(input=m.decode(cases['poem136001'][:128]),temperature=.85,seed=136,count=1,length=8)]
        example,chosen=do(src,sanity)
        assert len(example)==40 and '`'+example+'`' in source_index.read_text() and len(chosen)==8
        confirm('native generation original seed=7 ',example,chosen)
        print('untouched Chromium worker, archive seed 7 reproduced:',repr(example),'slide seed 136:',chosen,flush=True)
        for mode,script in scripts(src).items():
            print('independent probe',mode,'sha256',sha(script.encode()),flush=True)
            out[mode]={}
            if mode in ('public','tap'):
                result=do(script,sanity+[dict(mode='random',seed=136,n=8)])
                assert result[:2]==[example,chosen]
                randoms=result[-1]
            for name,ids in cases.items():
                if len(ids)<=128 and mode=='stale':continue
                task=dict(mode=mode,text=m.decode(ids),temps=TEMPS,probes=PROBES,edges=EDGES)
                row,=do(script,[task]);assert row['global']=='DedicatedWorkerGlobalScope'
                for label,fmt in [('public','<f4'),('internal','<f8'),('last','<f4')]:
                    if label in row:
                        row[label]=np.frombuffer(base64.b64decode(row[label],validate=True),dtype=fmt).reshape(len(ids),384)
                out[mode][name]=row
    return out,randoms,chosen

def references(m,ports,cases):
    # Use the actual stock window policy. At each reset/end evaluate the full causal page for all newly scored rows.
    ref={v:{} for v in ['stock','np32','np64','copy','live']}; saved={}
    for name,ids in cases.items():
        windows=[]; w=[]
        for i in ids:
            w=m._push(w,i); windows.append(w)
        saved[name]=windows
        for v in ref:ref[v][name]=[]
        lo=0
        for t,w in enumerate(windows,1):
            if len(w)<128 and t!=len(ids):continue
            cache={};logs=m.forward(torch.LongTensor([w]),cache)[0].numpy()
            ref['stock'][name].extend(logs[-(t-lo):]);ref['copy'][name].extend(cache['copy'][0].numpy().sum(-1)[-(t-lo):])
            for k,p in ports.items():ref[k][name].extend(p.forward(w)[-(t-lo):])
            lo=t
        # Extra challenge: actual prefix sizes instead of maximal causal pages for all stock rows.
        ref['live'][name]=[m.forward(torch.LongTensor([w]))[0,-1].clone().numpy() for w in windows]
        for v in ref:ref[v][name]=np.asarray(ref[v][name]);assert len(ref[v][name])==len(ids)
    return ref,saved

def prob(x):return np.exp(np.asarray(x,dtype=np.float64))
def tv(a,b):return np.sum(np.abs(a-b),axis=-1)/2
def fmt(a):return format(a,'.9g')
def summarize(a,b,tag,draw=False,compare=True):
    assert a.shape==b.shape and a.shape[1]==384
    assert all(np.all(np.isfinite(x)&(x>=0)) for x in (a,b))
    mass=max(np.max(np.abs(x.sum(1)-1)) for x in (a,b))
    err=np.abs(a-b).max();delta=tv(a,b);peaktv=delta.max()
    flips=np.count_nonzero(a.argmax(1)!=b.argmax(1))
    print(tag,'rows',len(a),'entries',a.size,'meanTV',fmt(delta.mean()),'maxTV',fmt(peaktv),'maxPerr',fmt(err),'maxMassErr',fmt(mass),'top changes',flips)
    if compare:
        confirm(tag+' PASS ',f'rows={len(a)} ',f'entries={a.size} ',f'maxTV={fmt(peaktv)} ',f'maxPerr={fmt(err)} ',f'maxMassErr={fmt(mass)} ',f'topChanges={flips} ',f'meanTV={fmt(delta.mean())} ')
    assert mass<=(1e-12 if draw else 1e-5) and peaktv<=2e-5 and err<=1e-5 and flips==0
    if draw: assert not a[:,1].any() and not b[:,1].any()
    return peaktv

def score_raw(cases,ref,J):
    fused=lambda data:np.concatenate([data[key] for key in cases])
    def col(mode,k):return fused({name:z[k] for name,z in J[mode].items()})
    logs={k:fused(v) for k,v in ref.items() if k!='copy'}
    logs['public']=col('public','public');logs['inner']=col('tap','internal'); logs['rev']=col('reverse','internal')
    assert logs['public'].shape==(2193,384)
    for key,term in [('stock','stock f64'),('public','public f32'),('inner','internal f64')]:
        h=sha(logs[key].tobytes());assert term+' logs sha256 '+h in receipt
        print(term,'logs SHA256 reproduced',h)
    for l in [col('tap','public'),logs['inner'].astype('f4'),logs['stock'].astype('f4'),col('reverse','public')]:
        assert l.tobytes()==logs['public'].tobytes()
    copyerr=np.max(np.abs(col('tap','copy')-fused(ref['copy'])))
    print('copy mass max error (my sum reversed)',copyerr); assert copyerr<1e-11
    p={k:prob(v) for k,v in logs.items()}
    print('RAW: no temperature, no masking, no renormalization; TV <= 2e-5, mass and entry <= 1e-5, margin 2e-5')
    for a,b in [('public','stock'),('public','np64'),('public','np32'),('np64','stock'),('np32','stock')]:
        summarize(p[a],p[b],'RAW '+a+'/'+b)
    summarize(p['live'],p['stock'],'extra: direct prefix vs maximal page (stock)',compare=False)
    summarize(p['public'],p['live'],'extra: public vs direct prefix stock',compare=False)
    print('direct-prefix stock cast mismatches',np.count_nonzero(logs['live'].astype('f4')!=logs['public']))
    assert summarize(p['inner'],p['stock'],'inner/stock')<=1e-11
    summarize(p['rev'],p['inner'],'reverse/inner')
    assert (logs['inner']!=logs['stock']).any()
    n=int(np.count_nonzero(logs['rev']!=logs['inner']));confirm('reverse/inner unequal logs ',n,'unequal f32 logs 0')
    print('PRECISION: all',logs['public'].size,'public float32 logs match casts of stock float64, JS inner, reversed JS and tap. Reversal changed',n,'inner logs.')
    bad=prob(col('tap','last')); norm=lambda z:z/z.sum(axis=1,keepdims=True)
    wrong=tv(bad,p['public']).max(); renorm=tv(norm(bad),norm(p['public'])).max()
    confirm('control: last copy only vs public ',fmt(wrong));confirm('control: last copy only renormalized both ',fmt(renorm))
    print('last contribution per id: maxTV',fmt(wrong),'renormalized both',fmt(renorm));assert min(wrong,renorm)>1e-3
    for name in cases:
        x=prob(J['public'][name]['public'])
        values=[fmt(tv(x,prob(ref[k][name])).max()) for k in ['stock','np64','np32']]
        confirm('case '+name+' ',*values)
    twins=[J['public']['twin'+key]['public'] for key in '我你']
    assert np.array_equal(twins[0][128:],twins[1][128:])
    for t in EDGES:
        delta=fmt(tv(*(prob(z[t-1]) for z in twins)))
        confirm('twins differing only in discarded prefix t='+str(t)+' ','TV='+delta+' ')
        print('twins prefix',t,'TV',delta)

def sample_stock(m,ids,T,expected):
    # Fresh start at each exact boundary prefix. Observe the real argument to multinomial without forcing a successor.
    actual=m.forward; captured=[]; draw=torch.multinomial
    def read(x):
        assert x.tolist()==[expected]
        return actual(x)
    def observe(p,*a,**kw):
        captured.append(p.numpy().copy());return draw(p,*a,**kw)
    with patch.object(m,'forward',read),patch.object(torch,'multinomial',observe):
        m.generate(m.decode(ids),1,temperature=T,seed=136)
    p,=captured
    return p

def heat(logs,T,mask=True):
    x=logs.astype('f8');
    if mask: x[1]=-np.inf
    a=np.exp((x-np.max(x))/T)
    return a/np.sum(a)

def score_slides(m,cases,ref,windows,J):
    with (orig/'boundary.tsv').open() as f:
        inp=csv.DictReader(f,delimiter='\t'); table=list(inp); columns=inp.fieldnames
    assert columns=='case prefix visible T rawTV_vs_stock staleTV rawP1 drawP1 drawTV_vs_stock drawMaxAbs_vs_stock drawTV_vs_np64 drawTV_vs_np32 drawTV_sameLog drawTV_noMask drawTV_noTemp drawTopJS drawTopStock'.split()
    assert len(table)==128
    cols=['JS','stock','np64','np32','stockOnJS']; draw={k:[] for k in cols};pred=[];stale=[];control=[];num=0
    totals={'k':0,'next':0,'v':0};numwindows=0
    for name,ids in cases.items():
        if len(ids)<=128: continue
        clean=J['public'][name]; tap=J['tap'][name]; wrong=J['stale'][name]
        assert np.array_equal(wrong['public'][:128],clean['public'][:128])
        for j,n in enumerate(EDGES):
            base=clean['details'][j]; details=tap['details'][j]; memory=details['state']; size=65 if n%2 else 128
            jslog=clean['public'][n-1]; p=prob(jslog)
            assert n==base['n']==details['n'] and memory['ids']==windows[name][n-1]==ids[n-size:n]
            assert all(memory[k]==0 for k in ['diff','zero','logs','precise'])
            assert memory['tally']=={'k':size*5*128,'next':size*5*64,'v':size*4*128}
            for k in totals: totals[k]+=memory['tally'][k]
            numwindows+=1
            e=tv(p,prob(wrong['public'][n-1]))
            if size==65:
                stale.append((e,name,n));confirm('STALE control t '+str(n)+' ',name+'='+fmt(e))
            raw=tv(p,prob(ref['stock'][name][n-1]))
            for i,T in enumerate(TEMPS):
                q=np.frombuffer(base64.b64decode(details['weights'][i],validate=True),dtype='<f8'); assert q.shape==(384,)
                py=sample_stock(m,ids[:n],T,windows[name][n-1]);same=torch.tensor(jslog.copy(),dtype=torch.float64);same[1]=-torch.inf
                common=(same/T).softmax(-1).numpy()
                n64,n32=[heat(ref[k][name][n-1],T) for k in ('np64','np32')]
                for k,values in zip(cols,(q,py,n64,n32,common)):draw[k].append(values)
                ids_drawn=base['choices'][i]
                assert ids_drawn==details['choices'][i] and 1 not in ids_drawn
                for law in (q,py): assert ids_drawn==[int(np.sum(law.cumsum()<=u)) for u in PROBES]
                num+=len(ids_drawn)
                ctrl=(tv(q,heat(jslog,T,False)),tv(q,heat(jslog,1)))
                if T==.85:control.append(ctrl)
                pred.append([name,n,size,T,raw,e,p[1],q[1],tv(q,py),np.abs(q-py).max(),tv(q,n64),tv(q,n32),tv(q,common),*ctrl,q.argmax(),py.argmax()])
    assert len(pred)==len(table)
    diff=[]
    for actual,r in zip(pred,table):
        for v,k in zip(actual,columns,strict=True):
            if k=='case': assert v==r[k];continue
            if float(r[k])!=float(v): diff.append((k,v,r[k]))
    print('boundary.tsv compared all',len(pred),'rows and',len(columns),'columns; exact field discrepancies',len(diff),diff[:5]);assert not diff
    confirm('live/fresh active slots: ',str(totals),"unequal {'k': 0, 'next': 0, 'v': 0}",'first delayed half nonzero 0 public log differences 0 internal log differences 0')
    print('SLIDE: prefixes',*EDGES,'visible',*[len(windows['rare'][n-1]) for n in EDGES],'; windows',numwindows,'of 32 matched. State cells',totals,'differences 0 incl. live/fresh logs.')
    worst,name,n=max(stale);hits=sum(int(x>1e-3) for x,*rest in stale)
    print('stale .k only (cumulative) over 1e-3 TV',str(hits)+'/'+str(len(stale)),'peak',fmt(worst),name,n)
    assert hits==len(stale)==16 and n==193
    confirm('STALE restoring retained ',fmt(worst),'16/16')
    dd={k:np.stack(v) for k,v in draw.items()};js=dd['JS']
    h=sha(js.tobytes()); confirm('boundary.tsv rows ',h)
    print('SAMPLING: JS weights hash',h,'temperatures',*TEMPS,'id 1 exactly masked, decisions checked',num)
    for key in cols[1:]:
        v=summarize(js,dd[key],'DRAW JS/'+key,True)
        if key=='stockOnJS':assert v<=1e-11
    for tag,size in [('before',128),('after',65)]:
        idx=[r[2]==size for r in pred];summarize(js[idx],dd['stock'][idx],'DRAW['+tag+'] JS/stock',True)
    for label,peak in zip(['noMask','noTemp'],np.max(control,axis=0)):
        confirm('control '+label+' T0.85 ',fmt(peak));assert peak>1e-3
        print('control',label,'at 0.85 maxTV',fmt(peak))

def illustration(m,cases,rnd,expected):
    prompt=m.decode(cases['poem136001'][:128]); native=m.generate(prompt,8,.85,136)[128:]
    assert expected!=native
    replay=''; pairs=[]
    for u in rnd:
        ids=m.encode(prompt+replay); p=sample_stock(m,ids,.85,ids if len(ids)<=128 else ids[64:]); k=int(np.sum(p.cumsum()<=u))
        replay+=m.vocab[k]; pairs.append([u,k])
    assert replay==expected and len(replay)==8
    for text in [native,expected]:assert text in (orig/'brief.md').read_text()
    confirm('browser seed=136 ',str(pairs));confirm('8 draws at T=0.85',expected,native)
    print('native seed 136:',expected,'vs stock',native,'replay via stock probabilities/browser uniforms',replay,'8 of 8')

if __name__=='__main__':
    before=sources()
    sys.path[:0]=[str(anchor),str(tools),str(orig)]
    from np_env import np
    from numpy_port import NumpyDaughter
    from common import load
    from isolate import Browser
    import torch
    for module,root in [('isolate',orig),('np_env',anchor),('tables',anchor),('numpy_port',anchor),('daughter',proj),('common',tools)]:
        assert Path(sys.modules[module].__file__).resolve()==root/(module+'.py')
    with torch.no_grad():
        m=load(threads=1)
        assert torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==torch.float64
        print('CPU threads',torch.get_num_threads(),'nice',os.nice(0),'torch',torch.__version__,'numpy',np.__version__)
        ports={'np32':NumpyDaughter.load(dtype=np.float32),'np64':NumpyDaughter.load(dtype=np.float64)}
        src=archive(m,ports);cases,fixtures=generate_cases(m);fixture(m,fixtures)
        J,rnd,expected=get_js(m,cases,src)
        ref,windows=references(m,ports,cases)
        score_raw(cases,ref,J);score_slides(m,cases,ref,windows,J);illustration(m,cases,rnd,expected)
    print('end SHA256 stock',filehash(weight),'original PREREG',filehash(orig/'PREREG.md'),'verifier PREREG',filehash(HERE/'PREREG.md'))
    assert all(filehash(f)==h for f,h in before.items())
    print('All source and sibling hashes unchanged; 4 of 4 D136 gates SUPPORTED with all corruption controls detected.')
