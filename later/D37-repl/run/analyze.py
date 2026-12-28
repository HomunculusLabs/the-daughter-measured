"""D37 replication. Invoke from this directory via the campaign's dpy analyze.py.

Without options, regenerate both phases. --resume-anchor consumes this run's
anchor_raw.py computation and log. --resume-both consumes both certified
sufficient-statistic files for re-tabulating the results, not new evidence.
"""
import sys
sys.dont_write_bytecode=True
from contextlib import redirect_stdout
from setup_d37 import *
from engine import Engine
from measures import summarise, Matches
from contrasts import attribution, panel
import anchor_raw


class Tee:
    def __init__(self,logfile,display):self.outputs=(logfile,display)
    def write(self,s):
        for x in self.outputs:x.write(s)
        return len(s)
    def flush(self):
        for x in self.outputs:x.flush()


def reference(result):
    assert result['cert']==(REG,DIGEST,START['anchor'],[SIZE*T]*len(ARMS))
    m=stock()
    seq=pages(m,'anchor','intact')
    for i,arm in enumerate(ARMS):
        assert torch.equal(counts(m,pages(m,'anchor',arm)),result['written'][:,i])
    checker=Matches()
    _,_,resamples=summarise('anchor',m,seq,result,checker)
    attribution('anchor',m,seq,result,resamples,checker)
    ok=checker.finish()
    audit('PHASE 1 END')
    return ok


def fresh_raw():
    audit('PHASE 2 START')
    log('\nIndependent generation and scoring (fused Q/K/OV, cached causal writes).')
    m=stock()
    engines={a:Engine(m,a) for a in (*ARMS,'a0')}
    pages_old=pages(m,'anchor','intact')
    v=len(m.vocab)
    ss=START['fresh']
    gen={a:torch.empty(SIZE,T+1,dtype=torch.long) for a in ARMS}
    st={a:book(v) for a in engines}
    st['sample']=torch.empty((SIZE,T),dtype=F)
    # Test the implementation before generating the main corpus. Includes
    # repeated cues, variable punctuation and the original calibration pages.
    old_noise=seeded_exp(START['anchor'],5,v)
    for a,e in engines.items():
        x=pages_old[:8,:-1]
        worst=(stock(a).forward(x).exp()-e.read(x)).abs().max()
        assert worst<1e-9,(a,worst)
        if a!='a0':
            replay=e.write(old_noise)
            assert torch.equal(replay,pages(m,'anchor',a)[:5]),a
        log(a,'initial checks; max probability gap',f'{worst:.3g}', 'cached vs anchor 5/5' if a!='a0' else 'read only')
    assert m.id['~']==0
    bs=160
    log('Fresh bare-~ draws; seeds',f'{ss}..{ss+SIZE-1}', '| matched arms',len(ARMS),'| weights CPU float64')
    for lo in range(0,SIZE,bs):
        z=seeded_exp(ss+lo,min(bs,SIZE-lo),v)
        for a in ARMS:
            gen[a][lo:lo+bs]=engines[a].write(z)
        if lo==0 or (lo+bs)%640==0 or lo+bs>=SIZE:
            log('Fresh paired draws through',min(lo+bs,SIZE),elapsed())
    for a,seq in gen.items():
        savepages(m,a,seq)
        n=spotcheck(stock(a),'fresh',seq)
        log('Fresh',a,'stock generate identical',f'{n}/3','gzip sha256',sha(textpath('fresh',a)))
    st['written']=torch.stack([counts(m,gen[a]) for a in ARMS],1)
    # Reuse only the new intact pages here. All analysis probabilities from
    # independent teacher forcing, not generated outcomes or the old model API.
    x=gen['intact'][:,:-1]
    for a,e in engines.items():
        ids=x[:8]
        worst=(stock(a).forward(ids).exp()-e.read(ids)).abs().max()
        assert worst<1e-9,(a,worst)
        for lo in range(0,SIZE,40):
            cur=x[lo:lo+40]
            p=e.read(cur)
            record(st[a],m,cur,lo,p)
            if a=='intact':st['sample'][lo:lo+40]=sampler(p.log())[:,:,e.moon]
        log(a,'fresh read vs stock on 8 pages, max |ΔP|',f'{worst:.3g}',elapsed())
    st['cert']=(REG,DIGEST,ss,[sha(textpath('fresh',a)) for a in ARMS])
    audit('FRESH RAW END')
    torch.save(st,'fresh-stats.pt')


def driver(args):
    audit('RUN START')
    log('D37-repl | replicating 20261224-wave4-D37 | flags:',args)
    log('Code hashes',*[str(p)+':'+sha(p) for p in sorted(Path('.').glob('*.py'))])
    if '--resume-anchor' not in args and '--resume-both' not in args:
        with open('anchor.log','w',encoding='utf8') as f, redirect_stdout(Tee(f,sys.stdout)):
            anchor_raw.run()
    else:
        log(Path('anchor.log').read_text(encoding='utf8'))
    log('anchor-stats.pt',sha('anchor-stats.pt'))
    phase1=reference(torch.load('anchor-stats.pt',map_location='cpu',weights_only=True))
    if not phase1:
        log('VERDICT FAILED: anchor mismatch; phase 2 not counted.')
        return
    if '--phase1-only' in args:return
    if '--resume-both' not in args:
        with open('fresh.log','w',encoding='utf8') as f, redirect_stdout(Tee(f,sys.stdout)):
            fresh_raw()
    else:
        log(Path('fresh.log').read_text(encoding='utf8'))
    log('fresh-stats.pt',sha('fresh-stats.pt'))
    st=torch.load('fresh-stats.pt',map_location='cpu',weights_only=True)
    assert st['cert']==(REG,DIGEST,START['fresh'],[sha(textpath('fresh',a)) for a in ARMS])
    m=stock()
    seq=pages(m,'fresh','intact')
    for i,a in enumerate(ARMS):assert torch.equal(st['written'][:,i],counts(m,pages(m,'fresh',a)))
    A,main,b=summarise('fresh',m,seq,st,None)
    split=attribution('fresh',m,seq,st,b,None)
    B=main and split
    log('Fresh results A',A,'B (bare, full and loss)',main,'B (swaps and current-only)',split)
    C=panel(m,seq,st)
    verdict='REPLICATED' if A and B and C else ('PARTIALLY' if A or B else 'FAILED')
    log('\nReplication tests. Anchor',phase1,'A',A,'B',B,'C',C)
    log('D37-repl VERDICT',verdict)
    log('Poem ~ 80 draws, seed 20261225. Ritual only, excluded from analyses.')
    text=m.generate('~',n=80,temperature=TEMP,seed=20261225)
    Path('poem.txt').write_text(text,encoding='utf8')
    log(text)
    audit('RUN END')
    log('PREREG and weights unchanged. Elapsed driver time',elapsed())

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8') as stream, redirect_stdout(Tee(stream,sys.stdout)):
        driver(sys.argv[1:])
