"""Run from this directory with the campaign dpy wrapper only.
Default: regenerate both panels. --staged-anchor uses the separate machine.py
anchor job, checking its decoded bytes, files and sampler receipt. All result
numbers printed to stdout, not synthesized from the published targets.
"""
import sys
sys.dont_write_bytecode = True
import argparse, resource
from pathlib import Path
import torch
from machine import open_model, build, load_panel, say, stamp, sha, check_files, TEMP, UNK, pretty, SRC
from measure import Study

# Each expectation is a *published string* from the preregistration, independent
# of computation. Comparisons do not affect the reported estimated numbers.
ANCHOR = {
    'best':('d','207'), 'mean_rank':('.1f','376.9'), 'q_hits':('d','0'), 'k_hits':('d','0'),
    'pre':('.3e','1.104e-05'), 'post':('.3e','8.338e-06'), 'draw':('.3e','2.247e-06'),
    'share':('.3f','0.138'), 'one_in':(',.0f','5,562'), 'luck_best':('d','116'),
    'unknown':('.4f','0.0234'), 'de':('.2f','6.23'), 'de0':('.2f','1.18'),
    'lift88':('.2f','2.19'), 'lift89':('.2f','3.77'), 'rare88':('.2f','1.26'),
    'rare89':('.2f','1.72'), 'lost89':('.3f','0.735'), 'beats89':('.3f','0.985'),
    'neutral':('.2f','362.68'), 'noown':('.2f','1.30'), 'auc_both':('.3f','0.704'),
    'auc_living':('.3f','0.522'), 'auc_house':('.3f','0.926'), 'gain':('.4f','0.0380'),
    'rare_gain':('.4f','0.0406'), 'before':('.2e','5.41e-06'), 'prompt':('.3f','0.125'),
    'prompt_rank':('d','2')
}


def compare(out):
    good = 0
    say('\nANCHOR | measurement | here | D52 at printed precision')
    for field,(form,want) in ANCHOR.items():
        got = format(out[field],form)
        say('match' if got==want else 'DIFFER',field,got,want)
        good += got==want
    say('anchor exact scalar checks',f'{good}/{len(ANCHOR)}')
    return good==len(ANCHOR)


def reach(m,k):
    """Beam over valid paths. Score each next state by cat rank, then q.
    Only a witness checked in isolation via stock forward is a positive.
    """
    cat = m.id['貓']
    def scores(batch):
        chunks = []
        for part in batch.split(128):
            chunks.append(m.forward(part)[:,-1].clone())
        x = torch.cat(chunks)
        x[:,UNK] = -torch.inf
        return x
    beam = torch.tensor([[m.id['~']]])
    lp = scores(beam)
    best = 384
    for depth in range(1,9):
        kids = lp.topk(k,dim=1).indices
        valid = kids!=cat
        idx,j = valid.nonzero(as_tuple=True)
        nxt = torch.cat((beam[idx],kids[idx,j,None]),dim=1)
        lpall = scores(nxt)
        ranks = (lpall>lpall[:,cat,None]).sum(1)+1
        q = (lpall/TEMP).softmax(1)[:,cat]
        order = q.argsort(descending=True,stable=True)
        order = order[ranks[order].argsort(stable=True)][:64]
        beam,lp = nxt[order],lpall[order]
        rank = ranks[order[0]].item()
        best = min(best,rank)
        say('SEARCH',f'k={k} depth={depth} children={len(nxt)} best allowed={rank} q={float(q[order[0]]):.7g}',
            pretty(m.decode(beam[0].tolist())))
        if rank<=k:
            prefix = beam[0].tolist()
            assert cat not in prefix and UNK not in prefix
            target = torch.tensor(prefix[1:]+[cat])
            z = m.forward(torch.tensor([prefix]))[0]
            z[:,UNK] = -torch.inf
            ix = torch.arange(len(target))
            path_ranks = 1+(z>z[ix,target,None]).sum(1)
            top = z.topk(k,dim=1)
            assert (top.indices==target[:,None]).any(1).all() and int(path_ranks[-1])==rank
            steps = ((z[ix,target]/TEMP) - torch.logsumexp(top.values/TEMP,dim=1)).exp()
            assert int(path_ranks.max())<=k and float(steps.prod())>0
            text=pretty(m.decode(prefix))
            say(f'GATE reachable k={k} prefix {text} → 貓; path ranks {path_ranks.tolist()}; '
                f'conditional draw probabilities {[format(v,".6g") for v in steps.tolist()]}; '
                f'joint P(exact path incl 貓 | ~, k={k}, T={TEMP}) {float(steps.prod()):.9e}')
            return
    say('NO WITNESS',f'k={k} best allowed {best}; width 64, depth 8, not exhaustive')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--staged-anchor',action='store_true')
    args=parser.parse_args()
    m = open_model()
    for f in ['machine.py','measure.py','analyze.py']:
        say('code',f,sha(Path(f).read_bytes()))
    say('reference D52 output sha256',sha((SRC/'output.txt').read_bytes()))
    if args.staged_anchor:
        receipt = Path('anchor_build.log').read_text()
        assert 'anchor sampler complete' in receipt and 'stock generate exact 3/3' in receipt
        assert 'corpus byte-identical: True' in receipt
        say('\nReplaying receipt from this run: dpy machine.py anchor')
        say(receipt.strip())
        data = load_panel(m,'anchor')
    else:
        data = build(m,'anchor')
    anchors,_ = Study(m,'anchor',data).measure()
    if not compare(anchors):
        check_files('POST')
        say('VERDICT FAILED | anchor disagreement; fresh phase not credited or run')
        raise SystemExit(2)
    check_files('INTERPHASE')
    say('\nGATE ANCHOR PASS. Beginning independent test panel.')
    independent = build(m,'fresh')
    _,verdict = Study(m,'fresh',independent).measure()
    say('Fresh primary decisions',sorted(verdict.items()))
    assert set(verdict)==set('ABCDE')
    score = sum(verdict.values())
    say('\nREACHABILITY | constructive control only, not a sample or prevalence estimate')
    for k in (40,200):
        reach(m,k)
    poetry = m.generate('~',80,temperature=TEMP,seed=20261225)
    Path('poem.txt').write_text(poetry+'\n',encoding='utf-8')
    say('stock ritual poem seed 20261225 (not in the study)',pretty(poetry))
    check_files('POST')
    say('peak RSS KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    stamp('analysis complete')
    name = 'REPLICATED' if score==5 else 'PARTIALLY' if score else 'FAILED'
    say('VERDICT',name,'fresh',f'{score}/5',', '.join(f'{letter}={verdict[letter]}' for letter in 'ABCDE'))

if __name__=='__main__':
    main()
