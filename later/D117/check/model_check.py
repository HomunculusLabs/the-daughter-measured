"""D117-v. CPU only. No saved weights; canonical direct & batched causal replay."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import csv, json, gzip, hashlib


def main():
    def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
    p=Path('../20261227-burn-D117'); source=Path('../20261225-xmas-D68')
    stock=Path('~/Projects/daughter-eim1/weights/daughter-eim1')
    fork=Path('~/Projects/daughter-furnished')
    weights=[f/'model.safetensors' for f in [stock,fork]]
    known=['7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90','87d96e8032d4b12513b4e3afd1cfc7fa24f6a91d6b877406f6c3ca0081c59fff']
    print('D117-v models | stock then fork starting hashes:',*[sha(x) for x in weights]);assert list(map(sha,weights))==known
    pre=json.loads((p/'anchor.json').read_bytes())
    assert all(sha(p/f)==v for f,v in pre['inputs'].items())
    assert sha(stock/'config.json')==sha(fork/'config.json')
    sys.path.insert(0,str(Path('../../tools').resolve()))
    from common import load,Daughter
    import torch
    torch.set_grad_enabled(False);s=load(threads=1); f=Daughter.load(fork)
    print('CPU torch',torch.__version__,'threads',torch.get_num_threads()); assert torch.get_num_threads()==pre['threads']==1
    assert s.vocab==f.vocab and s.c==f.c and s.W.keys()==f.W.keys() and len(s.W)==pre['count']
    assert all(t.device.type=='cpu' for m in [s,f] for t in m.W.values())
    changed={k for k in s.W if not torch.equal(s.W[k],f.W[k])};assert changed=={'bias'}
    a,b=s.W['bias'],f.W['bias'];assert list(a.shape)==pre['bias_shape']==[128,384]
    for t in [a,b]:assert torch.equal(t[0].expand_as(t),t)
    cols=[i for i in range(a.size(1)) if a[0,i]<b[0,i]]
    assert torch.all(b>=a) and cols==pre['columns']
    edits=json.loads((source/'design.json').read_text())['edit']
    assert {e['id']:(e['char'],e['old'],e['new']) for e in edits}=={i:(s.vocab[i],a[0,i].item(),b[0,i].item()) for i in cols}
    key=json.loads((p/'key.json').read_text());ls=key['lists']; changedchars={s.vocab[i] for i in cols}
    assert set(ls['true'])==changedchars and len(changedchars)==16
    counts=(a[0].softmax(0)*57714).round().long()-1
    with (source/'place-vs-read.tsv').open() as tab:
        tabrows=list(csv.DictReader(tab,delimiter='\t'))
    assert counts.tolist()==[int(rec['read']) for rec in tabrows]
    for g,real,rc,decoy,dc in key['matches']:
        assert real in changedchars and decoy not in changedchars
        assert counts[s.id[real]]==rc and counts[s.id[decoy]]==dc and dc==int(tabrows[s.id[decoy]]['read'])
    print(len(s.W),'tensors, changed only bias,',list(a.shape),len(cols),'increased columns repeated every row:',ls['true'],'; all stock counts and matches verified from bias; no decoy is edited.')
    seeds=[row['seed'] for row in key['rows']];chosen=set(seeds);bench=set(seeds[::24]); tally=[];causal=0
    for model,arm in [(s,'stock'),(f,'fork')]:
        with gzip.open(source/(arm+'-poems.jsonl.gz'),'rt') as src: sample={r['seed']:r['text'] for r in map(json.loads,src) if r['seed'] in chosen}
        assert set(sample)==chosen
        # Test every response's source via independent RNG draws on the full vectorized prefix sequence.
        for lo in range(0,len(seeds),16):
            ids=seeds[lo:lo+16];texts=[sample[k] for k in ids]
            tokens=torch.tensor([model.encode(t) for t in texts]);assert not (tokens==1).any()
            logp=model.forward(tokens[:,:-1]); logp[:,:,1]=-torch.inf
            probs=torch.softmax(logp/.85,dim=-1)
            for k,t,pr in zip(ids,texts,probs,strict=True):
                rng=torch.Generator().manual_seed(k)
                draws=[int(torch.multinomial(v,1,generator=rng)) for v in pr]
                assert '~'+model.decode(draws)==t,(k,arm);causal+=1
                if k in bench:
                    assert model.generate('~',n=80,seed=k,temperature=.85)==t,(k,arm)
                    tally.append([k,arm])
    assert sorted(tally)==sorted(pre['direct'])
    print('D68 both arms, 80 draws after ~ temperature 0.85. Causal sampled-text replays',causal,'of',2*len(chosen),'direct generate() first per block',len(tally),'of',len(pre['direct']),'all exact.')
    ritual=s.generate('~',n=80,temperature=.85,seed=20261227)
    assert (p/'poem.txt').read_text()=='Stock | seed 20261227 | ~ | T=0.85 | 80 draws\n'+ritual+'\n'
    assert sha(p/'poem.txt')==pre['ritual']
    print('Stock seed 20261227 poem.txt exact, sha256',sha(p/'poem.txt'))
    print('End weights unchanged:',*[sha(x) for x in weights]);assert list(map(sha,weights))==known
    assert all(sha(p/f)==v for f,v in pre['inputs'].items())

if __name__=='__main__':main()
