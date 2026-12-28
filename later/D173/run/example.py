"""Post-hoc arithmetic illustration of the preselected first R witness. Run after display.py with dpy."""
import sys
sys.dont_write_bytecode=True
import re,csv,gzip,json,math
from collections import defaultdict
from pathlib import Path
import torch
from sample import sha,setup,WFILE,PIN,BANKS,norm

def loadrows(file):
    with open(file) as f: return [json.loads(line)[1] for line in f]

@torch.inference_mode()
def main():
    text=Path('output.txt').read_text().split('=== First witness detail ===')[0]
    assert 'All row counts, slot membership' in text
    ex=re.search('First R witness .*?seed (\\d+) t=(\\d+)',text)
    n,t=map(int,ex.groups()); i=n-BANKS['recipient']; model=setup()
    x=loadrows('recipient.jsonl')[i][:t+1]; donors=loadrows('A.jsonl')
    picks={}
    with gzip.open('A-matches.tsv.gz','rt') as f:
        for rec in csv.DictReader(f,delimiter='\t'):
            if int(rec['recipient'])!=i: continue
            j=int(rec['slot'])
            if j<t and x[j-1]==x[t] and int(rec['same_donor'])>=0:
                picks[j]=[int(rec[k]) for k in ['same_donor','different_donor']]
    with gzip.open('A-queries.tsv.gz','rt') as f:
        row=next(r for r in csv.DictReader(f,delimiter='\t') if int(r['r'])==i and int(r['t'])==t)
    bank=[x]; loc={}
    for j in picks:
        for c,d in enumerate(picks[j]):
            assert donors[d][j]==x[j] and (donors[d][j-1]==x[t])==(c==0)
            loc[j,c]=len(bank); bank.append(donors[d][:t+1])
    w=model.W; acts={}; native=model._scores
    def capture(z,k,h):
        acts[k]=z; return native(z,k,h)
    model._scores=capture
    cache={}; model.forward(torch.tensor(bank),cache=cache)
    stock=cache['copy'][0,t]; final=acts['pointer'][0]; query=w['pointer.q']@final[t]
    lines=['=== First witness detail ===','Post hoc scalar check; same preselected witness. Rebuild from stock inputs by substitution before value aggregation; no new selection.']
    targets=[model.id[a] for a in ['的','還']]
    for c,cond in enumerate(['base','joint.same','joint.diff']):
        # Recipients static; recompute one patched follower at a time, in isolation.
        alt=final.clone()
        for j in picks:
            residual=model.embed[x[j]].clone()
            for layer in [0,1]:
                for h in [0,1]:
                    key=f'layers.{layer}.heads.{h}'
                    z=acts[key][0].clone()
                    if h==0 and c>0: z[j-1]=acts[key][loc[j,c-1],j-1]
                    v=z@w[key+'.v'].T
                    residual+=w[key+'.o']@(cache[key][0,j]@v)
                residual+=w[f'layers.{layer}.second']@(w[f'layers.{layer}.first']@norm(residual)).relu()
            alt[j]=norm(residual)
        scores=[]
        for j in range(t+1):
            shifted=w['pointer.k'][:64]@final[j-1] if j else torch.zeros_like(query[:64])
            own=w['pointer.k'][64:]@alt[j]
            scores.append(query.dot(torch.cat([shifted,own]))/math.sqrt(len(query))+w['position.2'][t,j])
        val=torch.stack(scores).softmax(0)
        if c==0: assert (val-stock/stock.sum()).abs().max()<1e-9
        bychar=defaultdict(float); bymatch=defaultdict(float)
        for j,y in enumerate(x):
            bychar[y]+=float(val[j]);
            if j>0 and x[j-1]==x[t]: bymatch[y]+=float(val[j])
        winner=max(bychar,key=bychar.get); ix=int(val.argmax()); label='on.'+cond+'.'
        assert int(row[label+'win'])==winner and int(row[label+'slot'])==ix
        assert abs(sum(bychar[k] for k in bymatch)-float(row[label+'mass']))<1e-9
        lines.append(f'{cond} pooled winner {model.vocab[winner]}, top slot {ix}, winner restricted to matching positions {model.vocab[max(bymatch,key=bymatch.get)]}')
        for y in targets:
            sym=model.vocab[y]; terms=' '.join(f'{j}:{model.decode(x[j-1:j+1])}={val[j]:.6f}' for j in range(1,t+1) if x[j]==y)
            assert f'P({sym})={bychar[y]:.6f}' in text
            lines.append(f'{cond} P({sym}|copy)={bychar[y]:.6f} from cue={bymatch[y]:.6f} from other predecessors={bychar[y]-bymatch[y]:.6f} slots {terms}')
    assert sha(WFILE)==PIN
    lines.append('Checked first R witness and unchanged weights '+PIN+'; example.py '+sha('example.py'))
    print('\n'.join(lines)); Path('output.txt').write_text(text+'\n'.join(lines)+'\n')
if __name__=='__main__': main()
