"""Generate raw page-level D129 measurements with their integrity receipts."""
import sys
sys.dont_write_bytecode=True
import time, json, gzip
from pathlib import Path
from dataclasses import asdict
import sample as s
import experiment as ex
from sample import torch, check, digest, gate

CACHE=Path('measures.json.gz')

def collect():
    if not Path('sample.json').exists(): s.phase1()
    sys.stdout=tee=s.Tee('measure.log')
    try:
        print('D129 | activation patch',time.strftime('%F %T %Z'))
        gate('before measurement'); m=s.stock(); labs=s.families(m); ts=ex.corpus()
        snapshot={k:x.clone() for k,x in m.W.items()}
        rd=m.embed.clone(); wr=m.unembed.clone()
        main,pages,matches,ways,effect,tok,don,delta,pool=ex.design(m,ts,labs)
        data,count,tv=ex.evaluate(m,ts,pages,labs,tok,don,ways,delta)
        picks,axes,axis_mass=ex.panel(m,ts,main,labs,tok,don,ways,delta,effect,pool,data)
        check(all(torch.equal(snapshot[k],m.W[k]) for k in snapshot) and torch.equal(rd,m.embed) and torch.equal(wr,m.unembed),
              'all weights, output and input tables bit-identical after interventions')
        check(torch.equal(data[picks,0,:,:2],axis_mass[:,:,:2]),'coherent panel stock and treatment anchored to the very same prefixes')
        print('n pages includes matched interiors; sufficient statistics in measures.json.gz. Slots zero based; seed=first_seed+poem.')
        name='measures.tmp'
        with open(name,'wb') as f,gzip.GzipFile(mode='wb',fileobj=f,filename='',mtime=0,compresslevel=3) as g:
            report=dict(n=len(main),first_seed=s.BASE,slots=[asdict(x) for x in pages],matches=matches,counts=count.tolist(),
                        layout=['slot',ex.READ,ex.SPLIT,ex.ARM,['donor','original']],data=data.tolist(),
                        tv=tv.tolist(),picks=picks,axis_chars=[m.decode(pair) for pair in axes],
                        vocabulary=m.vocab,panel_layout=['pick',ex.SPLIT,'stock, opposite followed by 39 axes',['donor','original']],
                        panel=axis_mass.tolist())
            g.write(json.dumps(report,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode())
        Path(name).replace(CACHE)
        print('measures.json.gz SHA256',digest(CACHE))
        gate('after measurement'); print('MEASUREMENTS COMPLETE',time.strftime('%F %T %Z'))
    finally:
        sys.stdout=tee.out; tee.file.close()
    Path('measure.lock').write_text(json.dumps({str(p):digest(p) for p in (CACHE,'sample.py','measure.py','experiment.py',s.FILE,'sample.json','measure.log','sample.log','PREREG.md')},indent=2)+'\n')

def reload():
    locks=json.loads(Path('measure.lock').read_text())
    check(all(digest(p)==v for p,v in locks.items()),'generation and measurement inputs, logs, code and sufficient statistics verified against measure.lock')
    with gzip.open(CACHE,'rt',encoding='utf8') as f: raw=json.load(f)
    for k in ('data','panel','tv'): raw[k]=torch.tensor(raw[k],dtype=ex.TYPE)
    raw['counts']=torch.tensor(raw['counts'])
    raw['slots']=[ex.Slot(**x) for x in raw['slots']]
    return raw

if __name__=='__main__': collect()
