"""First job: verify every token of D27 by a parallel causal replay, computing fresh stock probabilities."""
import sys
sys.dont_write_bytecode=True
import gzip
from support import *

@torch.inference_mode()
def run():
    m=start('D27-repl phase 1a replay')
    oracle=without_pointer(m)
    old=BASE.parent/'20261224-wave4-D27'
    say('Original run 20261224-wave4-D27 output.txt sha256',digest(old/'output.txt'))
    say('replay.py',digest('replay.py'),'support.py',digest('support.py'))
    say('Original seeds',ANCHOR,'through',ANCHOR+M-1,'paired',M,'poems per arm, prompt ~, draws',K,'temperature',TEMP)
    ncheck=32
    for arm in ARMS:
        path=old/f'corpus-{arm}.txt.gz'
        say('Candidate',path.name,digest(path))
        with gzip.open(path,'rt',encoding='utf-8') as f:
            candidate=torch.tensor([m.encode(line.removesuffix('\n').replace('⏎','\n')) for line in f])
        assert candidate.shape==(M,K+1) and (candidate[:,0]==0).all() and not (candidate==1).any()
        buf=[]; discrepancy=0; worst=0
        for i in range(0,M,50):
            expected=candidate[i:i+50]
            on,cut,copy_mass,base=stock(m,expected[:,:K])
            dist=combine(on,cut,arm)
            if i==0:
                sub=slice(0,ncheck)
                worst=check_stock(m,oracle,expected[sub],on[sub],cut[sub],copy_mass[sub],arm,ANCHOR,False)
            # Independent RNG stream per seed; torch.multinomial on exactly one row at a time.
            actual=torch.zeros_like(expected)
            for j,poem in enumerate(dist):
                stream=gen(ANCHOR+i+j)
                actual[j,1:]=torch.cat([torch.multinomial(p,1,generator=stream) for p in poem])
            discrepancy+=int((expected!=actual).sum())
            assert discrepancy==0, (arm,i,discrepancy)
            selected=None
            if arm in ('on','off'):
                selected=torch.stack([p[...,targets(m)] for p in (on,cut)],dim=2)
            record(buf,m,actual,selected,copy_mass if arm=='on' else None,base)
            if (i+len(actual))%1000==0: stamp(f'replay {arm} {i+len(actual)} poems')
        say('REPLAY',arm,'draws',M*K,'mismatches',discrepancy,'clipped',ncheck,'OFF score-mask and causal prefix max abs error',f'{worst:.3e}')
        finish('old',arm,buf)
    say('REPLAY PASS',len(ARMS)*M*K,'draws;',ncheck*len(ARMS),'clipped; no old estimates loaded')
    assure('phase 1a END')

if __name__=='__main__': run()
