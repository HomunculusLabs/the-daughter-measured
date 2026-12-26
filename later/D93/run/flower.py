"""Post-result cross-tab for D93. dpy flower.py, after dpy analyze.py. No model jobs here."""
import sys
sys.dont_write_bytecode=True
import json, gzip, hashlib
from pathlib import Path
import analyze as A
from generate import torch, IMAGES, S, MARK, MODES, cache_file, STRIDE, sha, WEIGHTS, SHA, REG, registration

out=Path('output.txt')
marker='EXPLORATORY — flower.py'
base=out.read_text(encoding='utf8').split('\n'+marker)[0]
assert 'DONE D93' in base and 'FAIL' not in base and registration()==REG and sha(WEIGHTS)==SHA
lines=[]
def emit(*args):
    s=' '.join(map(str,args)); lines.append(s); print(s,flush=True)

emit(marker,'(after registered result; no verdict weight)')
emit('primary bytes sha256',hashlib.sha256(base.encode()).hexdigest(),'flower.py sha256',sha(__file__))
n=int(Path('sample_n.txt').read_text()); count=n*len(A.FRAMES)
s=json.loads(Path('sampling.json').read_text())
parts=[]
for j in range(0,n,STRIDE):
    file=cache_file(j); assert sha(file)==s['parts'][file.name]
    parts.append(torch.load(file,weights_only=True,map_location='cpu')['stats'])
z=torch.cat(parts,dim=1).reshape(count,13,10,len(MARK))
weights=A.weights(n)
with gzip.open('continuations.jsonl.gz','rt',encoding='utf8') as fp:
    text=[json.loads(a) for a in fp]
assert len(text)==13*count and sha('continuations.jsonl.gz') in base
emit('Late 41–80; disjoint components of pooled excess per 1000 generated positions; expected and realized. Counts are own vs other/3. 95% paired intervals are descriptive only.')
for j,mode in enumerate(MODES):
    obs=[]; together=[]
    for b in range(count):
        own=[0]*4; other=[0]*4
        left=[0]*4; alt=[0]*4
        for k in range(4):
            r=text[b*13+j*4+k]; assert r['cue']==S[k] and r['arm']==mode
            t=r['continuation']
            for i in range(40,80):
                ch=t[i]
                for a,L in enumerate(IMAGES):
                    if ch not in L: continue
                    which=0 if ch=='花' else 2
                    which+=int(ch in t[:i]); (own if k==a else other)[which]+=1
                if ch=='花' and i<79:
                    cat=int(t[i-1]=='春')+2*int(t[i+1]=='兒')
                    (left if k==0 else alt)[cat]+=1
        obs.append([own,other]); together.append([left,alt])
    tot=z[:,4*j:4*j+4,4:6].sum(2); first=z[:,4*j:4*j+4,6]; repeat=tot-first
    assert repeat.min()>=-1e-11
    flower=('花','','','')
    # Keep the pooling denominator fixed: the other three image lists have zero flower contribution.
    def flower_matrix(a):
        m=torch.zeros(count,4,4); m[:,:,0]=a[:,:,MARK.index('花')]; return m
    def delta(M):
        d,o=A.pairs(M); return (d-o).mean(1)*1000/40
    data=torch.stack([delta(flower_matrix(first)),delta(flower_matrix(repeat)),
                      delta(A.matrix(first,A.SENS['drop-flower'])),delta(A.matrix(repeat,A.SENS['drop-flower']))],1)
    assert torch.allclose(data.sum(1),delta(A.matrix(tot)),rtol=1e-12,atol=1e-12)
    hits=torch.tensor(obs); pairs=hits.sum(0)
    total_hits=pairs.sum(1)
    assert f'draws={int(total_hits[0])} vs {int(total_hits[1])}/3' in base
    sampled=(hits[:,0]-hits[:,1]/3)*1000/(40*4)
    for k,tag in enumerate(('花 first','花 repeat','other first','other repeat')):
        v=data[:,k]; a,b=A.ci(weights@v); u=sampled[:,k]; lo,hi=A.ci(weights@u)
        emit(f'{mode} {tag:<13} expected {v.mean():+.6f} [{a:+.6f}, {b:+.6f}], rounded {v.mean():+.3f} [{a:+.3f}, {b:+.3f}]; sampled {u.mean():+.6f} [{lo:+.6f}, {hi:+.6f}], draws={int(pairs[0,k])} vs {int(pairs[1,k])}/3')
    emit(f'{mode} summed {data.sum(1).mean():+.6f}, sampled {sampled.sum(1).mean():+.6f}; point share from returning 花={100*data[:,1].mean()/data.sum(1).mean():.1f}% (components can cancel).')
    t=torch.tensor(together); tab=t.sum(0)
    emit(f'{mode} written 花 41–79, spring cue vs other cues/3, mutually exclusive adjacency; both neighbors observed:')
    for k,tag in enumerate(('neither','春 on left only','兒 on right only','both')):
        y=t[:,0,k]-t[:,1,k]/3; lo,hi=A.ci((weights@y)*count)
        emit(f'  {tag}: {tab[0,k]} vs {tab[1,k]}/3; extra hits {(tab[0,k]-tab[1,k]/3):+.3f} [{lo:+.3f}, {hi:+.3f}]')
    emit(f'  Total: {tab[0].sum()} vs {tab[1].sum()}/3; extra hits {(tab[0].sum()-tab[1].sum()/3):+.3f}')
assert sha(WEIGHTS)==SHA and registration()==REG
emit('PASS exploratory cross-tab, prefix preserved, no model edits. Final weights sha256',sha(WEIGHTS))
# Preserve the registered output byte for byte; do not overwrite it on first use.
if marker not in out.read_text():
    with out.open('a',encoding='utf8') as fp: fp.write('\n'+'\n'.join(lines)+'\n')
else:
    assert out.read_text()==base+'\n'+'\n'.join(lines)+'\n'
