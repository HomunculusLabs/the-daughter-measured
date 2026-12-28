"""Load the pinned exhibit into our isolated worker and return only output traces."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import base64, json, re
from hashlib import sha256
import numpy as np
from isolate import Browser

PAGE=Path('Sources/sampler/sampler-page.html')
D13=Path('../20261224-wave2-D13/raw/sampler-page.html')
PIN='b64b573c6baa96f0747d6fc91ed2f5b1c61607dc2dd4b3ad92ce6932bc476982'
EDGES=[128,129,192,193]
TEMPS=[0.1,0.85,1.0,1.6]
U=[0.,2**-32,0.03125,0.25,0.5,0.75,0.96875,1-2**-32]

def sha(b):return sha256(b).hexdigest()

def extract(stock,port):
    src=PAGE.read_bytes()
    assert sha(src)==PIN==sha(D13.read_bytes())
    text=src.decode('utf-8')
    def one(rx):
        hits=re.findall(rx,text,re.M|re.S)
        assert len(hits)==1
        return hits[0]
    worker=one(r'<script type="text/plain" id="worker">(.*?)</script>')
    assert '\r' not in worker
    ms=one(r'^const meta = ([^\n]+);$')
    meta=json.loads(ms)
    packed=one(r"^const packed = '([A-Za-z0-9+/=]+)';$")
    blob=base64.b64decode(packed,validate=True)
    print('exact archive',len(src),'sha256',sha(src),'D13_same=True')
    print('archived worker bytes',len(worker.encode()),'sha256',sha(worker.encode()),'meta sha256',sha(ms.encode()))
    print('embedded payload in RAM only bytes',len(blob),'sha256',sha(blob))
    assert list(meta['page'])==list(stock.vocab)==list(port.vocab)
    assert stock.c==port.cfg==meta['c']
    off=0; names=set()
    for name,(r,c) in meta['weights']:
        assert name not in names; names.add(name)
        n=r*c*4; tab=port.w[name]
        assert tab.dtype==np.dtype('<f4') and tab.shape==(r,c)
        assert blob[off:off+n]==tab.tobytes()
        assert np.array_equal(tab,stock.W[name].numpy())
        off+=n
    assert names==set(stock.W)==set(port.w) and off==len(blob)
    print('page vs NumPy32 vs stock64: bytes(page vs file) + values(all) PASS tables',len(names),'scalars',off//4,'vocab_ids',len(meta['page']),'config',meta['c'])
    return worker,ms,packed

def change(s,a,b):
    assert s.count(a)==1, a
    return s.replace(a,b)

def variants(worker):
    # Prefix of 'public' is byte-for-byte the page script. The other variants
    # change no tables, and are compiled separately in fresh workers.
    public=worker+Path('access.js').read_text()
    assert public.startswith(worker)
    peek=change(public,'    logProbs() {','    peek() {return {logs:this.#lastLogProbs,mem:this.#memory};}\n    logProbs() {')
    tapped=change(peek,'    return probabilities.map(Math.log);',
        '    probe.copy=both.slice(c.vocab).reduce((a,b)=>a+b,0);\n    return probabilities.map(Math.log);')
    tapped=change(tapped,'  let draw = rand() * sum;',
        '  probe.weights=probs; probe.total=sum;\n  let draw = rand() * sum;')
    reverse=change(peek,'for (let i = 0; i < a.length; ++i) sum += a[i]*b[i];',
                       'for (let i = a.length-1; i >= 0; --i) sum += a[i]*b[i];')
    reverse=change(reverse,'''for (let j = 0; j < vector.length; ++j) {
      sum += vector[j]*matrix[p++];
    }''','''for (let j = vector.length-1; j >= 0; --j) {
      sum += vector[j]*matrix[p+j];
    }
    p += vector.length;''')
    anchor='for (const {word} of earlier) step(word, this.#memory);'
    stale=change(public,anchor,anchor+'''
          for (let j=0;j<earlier.length;j++) for (const name of Object.keys(earlier[j])) {
            if(name!=='word') this.#memory[j][name].k=earlier[j][name].k;
          }''')
    line='probabilities[memory[i].word] += both[c.vocab + i];'
    dup=change(public,line,'if(!memory.slice(i+1).some(o=>o.word===memory[i].word)) '+line)
    return {'original':worker,'public':public,'tap':tapped,'reverse':reverse,'stale':stale,'lastOnly':dup}

def jsdata(x):return json.dumps(x,ensure_ascii=True,separators=(',',':'))

def execute(source,cases,stock):
    worker,ms,packed=source
    code=variants(worker)
    runs={}
    with Browser() as b:
        assert b.js(Path('controller.js').read_text()) is True
        assert b.js('globalThis.meta='+ms+';globalThis.packed='+jsdata(packed)+';true') is True
        for mode,body in code.items():
            print('worker',mode,'sha256',sha(body.encode()),flush=True)
            assert b.js('launch('+jsdata(body)+')') is True
            def generate(prompt,seed,length):
                cfg=dict(input=prompt,seed=seed,length=length,count=1,temperature=0.85)
                v=b.js('send('+jsdata(cfg)+')')
                assert isinstance(v,str) and len(v)==length
                return v
            if mode in ('original','public','tap'):
                example=generate('~今夜的月',7,40)
                slide=generate(stock.decode(cases['poem136001'][:128]),136,8)
                print('native generation',mode,'seed=7',repr(example),'slide seed=136',repr(slide))
                if mode=='original':
                    runs['example']=example; runs['slide']=slide
                    continue
                assert example==runs['example'] and slide==runs['slide']
            runs[mode]={}
            for name,ids in cases.items():
                isstream=len(ids)>128
                if mode=='stale' and not isstream:continue
                req=dict(inspect=True,mode=mode,ids=ids,temps=TEMPS,edges=EDGES,uniforms=U,isStream=isstream,replay=name=='poem136001')
                got=b.js('send('+jsdata(req)+')')
                assert got['scope']=='DedicatedWorkerGlobalScope'
                for k,dtype,n in [('pub','<f4',384),('internal','<f8',384),('copy','<f8',1)]:
                    if k in got:
                        arr=np.frombuffer(base64.b64decode(got[k],validate=True),dtype=dtype)
                        assert arr.size==len(ids)*n
                        got[k]=arr.reshape(len(ids),n) if n>1 else arr
                got['edges']={int(k):v for k,v in got['edges'].items()}
                runs[mode][name]=got
    print('JS DedicatedWorkerGlobalScope; no UI, no external resources. Native vs access vs tap continuations equal=True')
    return runs
