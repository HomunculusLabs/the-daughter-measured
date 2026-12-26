"""U2 replication and a crossover restricted to the previous end's input-final rows."""
import copy
import math
import torch
from measures import interval, resamples


def losses(m, texts):
    rows = torch.tensor([m.encode(t) for t in texts[:40]])
    def value(read, write):
        v = copy.copy(m)
        v.embed, v.unembed = read, write
        likelihood = v.forward(rows[:,:-1]).gather(2,rows[:,1:,None])
        return -float(likelihood.mean())
    w = m.W
    intact = value(m.embed,m.unembed)
    def remove(a, what):
        own = w[a+'.word']
        if what=='all':
            return own.T
        r = 96 if what=='sound' else 128
        proj = w[a+'.meaning'][:,:r] @ w['descriptors'][:r]
        return (proj if what=='word' else proj+own).T
    diffs = [value(remove('input',what),remove('output',what))-intact for what in ['sound','all','word']]
    print(f'raw nats per char seeds 1..40, 3200 targets: stock={intact:.3f} drop sound={diffs[0]:+.3f} drop all descriptors={diffs[1]:+.3f} drop both word matrices={diffs[2]:+.3f}')
    return [f'{v:.3f}' for v in [intact]+diffs]


class AtCue:
    """Indexing hook used exactly once per stock forward call; no changes to token ids."""
    def __init__(self, table, positions, delta):
        self.table, self.positions, self.delta = table, positions, delta

    def __getitem__(self, ids):
        h = self.table[ids]
        h[torch.arange(len(ids)), self.positions] += self.delta
        return h


def inspect_path(m, ids, index, donor, effect):
    # A second implementation for prefixes where that character occurs only once:
    # actually rebuild the entire input dictionary from patched descriptor values.
    orig = int(ids[index])
    assert int((ids==orig).sum()) == 1
    alternative = copy.copy(m)
    D = m.W['descriptors'].clone()
    D[96:115,orig] = D[96:115,donor]
    alternative.embed = (m.W['input.meaning'] @ D + m.W['input.word']).T
    check = copy.copy(m)
    loc = torch.tensor([index])
    check.embed = AtCue(m.embed,loc,(effect[donor]-effect[orig])[None,:])
    a, b = alternative.forward(ids[None,:]).exp(), check.forward(ids[None,:]).exp()
    check.embed = AtCue(m.embed,loc,(effect[orig]-effect[orig])[None,:])
    untouched, sham = m.forward(ids[None,:]).exp(), check.forward(ids[None,:]).exp()
    return float((a-b).abs().max()), float((untouched-sham).abs().max()), float((a-untouched).abs().max())


def masses(p, donors, lab):
    # For every intervention k, ask about all the donors j. Exclude j itself.
    n, K, _ = p.shape
    buckets = lab.clone()
    buckets[buckets<0] = 18
    prob = torch.zeros(n,K,19).scatter_add_(2,buckets.expand_as(p),p)
    ids = donors[:,None,:].expand(n,K,-1)
    each = p.gather(2,ids)
    return prob.gather(2,lab[ids])-each, each


def metric_u2(prob, donors, lab):
    # Pool the mass of each donor's other rhyme partners against the average mass
    # from its eligible counterfactual conditions; one numerator/denominator per page.
    match, individual = masses(prob,donors,lab)
    different = lab[donors].unsqueeze(2) != lab[donors].unsqueeze(1)
    nfoil = different.sum(1)
    under = match.diagonal(dim1=1, dim2=2)
    pos = (under*(nfoil>0)).sum(1)
    ref = ((match*different).sum(1)/nfoil.clamp_min(1)).sum(1)
    pos_id = individual.diagonal(dim1=1, dim2=2).sum(1)
    ref_id = (individual.sum((1,2))-pos_id)/(donors.size(1)-1)
    return torch.stack([pos,ref,pos_id,ref_id],1)


def contributors(prob, pair, lab):
    # For each page read both locations from the very same forward pass. Donor classes
    # are distinct and also disjoint from original; removing the donor therefore removes
    # all exact identities from each target group.
    groups = []
    for q in prob.unbind(2):
        rhyme, identity = masses(q,pair,lab)
        groups.append(torch.stack((rhyme,identity),1))
    return torch.stack(groups,1) # page, location (final/penult), metric, intervention, group


def probe_pages(m, texts, info, lab, seed, crossover=False):
    endings, _, _, slots = info
    g = torch.Generator().manual_seed(seed)
    options = torch.tensor([j for j,n in endings.items() if n>=5])
    print('probe first adjacent slot n=',len(slots),'pool=',len(options),'options per slot=8 RNG=',seed)
    if not crossover:
        assert len(slots)==400 and len(options)==116
    cases = []
    donors_all = []
    for idx, cue, pen, endpoint in slots:
        prefix = m.encode(texts[idx][:endpoint])
        orig = prefix[cue]
        available = options[options!=orig]
        d = available[torch.randperm(len(available),generator=g)[:8]]
        donors_all.append(d)
        chosen = []
        if crossover and pen>=0:
            seen = {int(lab[orig])}
            for k, q in enumerate(lab[d].tolist()):
                if q not in seen:
                    chosen.append(k)
                    seen.add(q)
                if len(chosen)==2:
                    break
        cases.append((len(prefix),len(donors_all)-1,prefix,cue,pen,chosen))
    donors_all = torch.stack(donors_all)
    # Sort for low padding, keeping the assignments made in poem order.
    cases.sort(key=lambda z:z[0])
    effect = (m.W['input.meaning'][:,96:115] @ m.W['descriptors'][96:115]).T
    summaries, cue_only, full, distances, checks = [], [], [], [], []
    for start in range(0,len(cases),32):
        chunk = cases[start:start+32]
        L = chunk[-1][0]
        n = len(chunk)
        ix = torch.arange(n)
        batch = torch.zeros(n,L,dtype=torch.long)
        where = torch.tensor([z[3] for z in chunk])
        end = torch.tensor([z[0]-1 for z in chunk])
        subs = donors_all[[z[1] for z in chunk]]
        which, pairs, penuls = [],[],[]
        for r, (length, _, prefix, cue, pen, chosen) in enumerate(chunk):
            batch[r,:length] = torch.tensor(prefix)
            if len(chosen)==2:
                which.append(r)
                penuls.append(pen-1)
                pairs.append(chosen)
                if len(checks)<8 and prefix.count(prefix[cue])==1:
                    checks.append(inspect_path(m, batch[r,:length],cue,int(subs[r,chosen[0]]),effect))
        # Whole-word replacements, include raw (uncorrected by temperature) logits.
        changed = batch[:,None,:].repeat(1,8,1)
        changed[ix,:,where] = subs
        out = m.forward(changed.view(-1,L)).view(n,8,L,-1)
        whole = out[ix,:,end].exp()
        summaries.append(metric_u2(whole,subs,lab))
        if which:
            rows = torch.tensor(which)
            selected = torch.tensor(pairs)
            prev = torch.tensor(penuls)
            assert (prev>=0).all() and (prev<end[rows]).all() and (where[rows]<prev).all()
            two = subs[rows[:,None],selected]
            original = batch[rows,where[rows]]
            assert (lab[two[:,0]]!=lab[two[:,1]]).all() and (lab[two]!=lab[original,None]).all()
            probe = torch.stack([whole[rows[:,None],selected], out[rows[:,None],selected,prev[:,None]].exp()],2)
            full.append(contributors(probe,two,lab))
            altered = copy.copy(m)
            pos = where[rows].repeat_interleave(2)
            delta = effect[two.flatten()]-effect[original.repeat_interleave(2)]
            altered.embed = AtCue(m.embed,pos,delta)
            alt = altered.forward(batch[rows].repeat_interleave(2,dim=0)).view(len(rows),2,L,-1)
            sel = torch.arange(len(rows))
            dist = torch.stack([alt[sel,:,end[rows]],alt[sel,:,prev]],2).exp()
            distances.append((dist[:,0]-dist[:,1]).abs().sum(-1)*.5)
            cue_only.append(contributors(dist,two,lab))
        del out
        if start and start%1600 == 0:
            print('fixed-prefix pages through',start+n)
    values = torch.cat(summaries)
    ratios = values.sum(0).view(2,2)
    u, same = (ratios[:,0]/ratios[:,1]).tolist()
    print(f'U2 rhyme={u:.3f} ({u:.7f}) same-character={same:.3f} ({same:.7f})')
    if not crossover:
        return [f'{a:.3f}' for a in (u,same)]
    assert len(checks)==8
    check = torch.tensor(checks)
    tv = torch.cat(distances)
    print(f'GATE alternative reconstruction n={len(check)} max |Δp|={check[:,0].max():.4g}; sham max={check[:,1].max():.4g}; min peak change vs stock={check[:,2].min():.4g}')
    print(f'input rows 96-114 intervention n={len(tv)} skipped={len(slots)-len(tv)} TV(A,B) final mean={tv[:,0].mean():.8f} median={tv[:,0].median():.8f} penult mean={tv[:,1].mean():.8f} nonzero={int((tv[:,0]>0).sum())}')
    assert check[:,0].max()<1.e-10 and check[:,1].max()==0
    return values, torch.cat(cue_only), torch.cat(full), float(tv[:,0].mean())


def summarize(draws, values, what):
    # The target cells are (A,A),(B,B); the two mismatches supply a within-page baseline.
    diag = values.diagonal(dim1=-2,dim2=-1).sum(-1)
    alt = values[:,:,0,1]+values[:,:,1,0]
    lifted = (draws @ diag)/(draws @ alt)
    end = interval(what+' final lift',lifted[:,0])
    interval(what+' penultimate lift',lifted[:,1])
    contrast = interval(what+' final/penultimate lift',lifted[:,0]/lifted[:,1])
    return end, contrast


def calibration(values):
    # Each row of group probabilities is under one intervention. Reassign groups
    # within each page without changing which arm is which across positions.
    # Order of the last axis below: final match, final mismatch, penult match, penult mismatch.
    g = torch.Generator().manual_seed(151208)
    n = len(values)
    direct = torch.stack((values[:,:,0,0],values[:,:,1,1]),-1)
    cross = torch.stack((values[:,:,0,1],values[:,:,1,0]),-1)
    assert float(torch.min(values))>=-1.e-14 and float(values.sum(-1).max())<=1+1e-12
    seen, planted = [], []
    for _ in range(20):
        flip = torch.randint(2,(25,n,1,1),generator=g).bool()
        plus, minus = torch.where(flip,cross,direct), torch.where(flip,direct,cross)
        for plant, store in ((False,seen),(True,planted)):
            den = 1+.10*plus[:,:,0] if plant else 1.
            columns = torch.stack(((plus[:,:,0]*(1.10 if plant else 1)/den).sum(-1),
                                  (minus[:,:,0]/den).sum(-1),plus[:,:,1].sum(-1),minus[:,:,1].sum(-1)), -1)
            avg = columns.mean(1)
            sign = torch.tensor([1.,-1.,-1.,1.])
            theta = (avg.log()*sign).sum(1)
            se = ((columns/avg[:,None,:])*sign).sum(-1).std(dim=1)/math.sqrt(n)
            store.append(torch.stack([theta,se],1))
    rates = []
    for title, parts in [('exchange null',seen), ('planted x1.10 final odds',planted)]:
        effect, error = torch.cat(parts).T
        count = int((effect>1.645*error).sum())
        rates.append(count/len(effect))
        print(f'calibration {title}: {count}/{len(effect)} = {rates[-1]:.2%} positive, median ratio={effect.median().exp():.6f}, mean log SE={error.mean():.6g} cutoff=1.645 SE')
    return rates[0]<=.10 and rates[1]>=.80


def contrasts(values, cue, whole, tv):
    print('paired bootstrap n=2000 intervals=95% seed=151207')
    g = torch.Generator().manual_seed(151207)
    totals = resamples(len(values),g) @ values
    interval('U2 all pages partner lift',totals[:,0]/totals[:,1])
    pos = interval('U2 all pages same-character lift',totals[:,2]/totals[:,3])
    draws = resamples(len(cue),g)
    a,b = summarize(draws,cue[:,:,0],'sound only')
    summarize(draws,whole[:,:,0],'whole word, rhyme')
    summarize(draws,whole[:,:,1],'whole word, exact donor')
    power = calibration(cue[:,:,0])
    controls = pos[1]>1 and len(cue)>=2000 and tv>0 and power
    equiv = all(1/1.1<=r[1] and r[2]<=1.1 for r in (a,b))
    large = min(a[1],b[1])>1.10
    print(f'controls={controls} equivalence both in [{1/1.1:.6f}, 1.10]={equiv} lower_both_above_1.10={large}')
    return controls,equiv,large
