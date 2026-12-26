"""Independent excerpt search on the authorized local archive. No sound emitted or saved.
Run in the verifier's directory via dpy. CPU single thread, no EIM or ASR model.
"""
import sys,os,subprocess,collections,itertools,json
from pathlib import Path
sys.dont_write_bytecode=True
P=Path.cwd();assert P.name=='20261225-burn-D62-brief-v'
os.environ.update(TMPDIR=str(P),PYTHONDONTWRITEBYTECODE='1',XDG_CACHE_HOME=str(P),TORCH_HOME=str(P),CUDA_VISIBLE_DEVICES='')
A=Path('Sources/report-recordings')
R=Path('../20261225-xmas-D62')
log=Path('wave-results.txt').open('w')
def emit(*s):print(*s,flush=True);print(*s,file=log,flush=True)
emit('Independent excerpt search: no raw audio in results. Loading CPU math library.')
import torch as T
T.set_num_threads(1);T.set_num_interop_threads(1)
rate=2000
paths={f['n']:A/f['saved_as'] for f in json.loads((R/'fetch.json').read_text())}
def down(path):
    cmd=['ffmpeg','-nostdin','-loglevel','error','-xerror','-threads','1','-filter_threads','1','-i',path,'-map','0:a:0','-ac','1','-ar',str(rate),'-threads','1','-f','f32le','pipe:1']
    data=subprocess.run(cmd,capture_output=True,check=True)
    assert not data.stderr
    return T.frombuffer(bytearray(data.stdout),dtype=T.float32).double()
# Use exact PCM ties checked already. Redo relationships among ALL nonidentical decodes.
reps={1:[1],2:[2],3:[3],4:[4,9],5:[5,12],6:[6,11],7:[7],8:[8],10:[10],13:[13]}
wave={}
for k in reps:
    wave[k]=down(paths[k]);emit('read',k,len(wave[k]),'frames at',rate,'Hz')
# Linear convolution with a reversed, mean-centered pattern. Compute Pearson r for every possible contained window.
# Different from the original uncentered cosine at 8 kHz. Cache transforms by long file and FFT size.
fft={};sums={}
def scores(i,j):
    small=wave[i]-wave[i].mean(); big=wave[j]; n=small.numel();m=big.numel()
    N=1<<(n+m-2).bit_length()
    if (j,N) not in fft:fft[j,N]=T.fft.rfft(big,n=N)
    if j not in sums:
        sums[j]=tuple(T.nn.functional.pad(T.cumsum(v,dim=0),(1,0)) for v in (big,big.square()))
    s,s2=sums[j];var=(s2[n:]-s2[:-n]-(s[n:]-s[:-n]).square()/n).clamp(min=1.e-10)
    numer=T.fft.irfft(fft[j,N]*T.fft.rfft(small.flip([0]),n=N),n=N)[n-1:m]
    vals=numer/(small.norm()*var.sqrt());best=int(vals.argmax())
    return vals[best].item(),best/rate
edges=[];scores_all={}
for i,j in itertools.combinations(sorted(wave,key=lambda k:(len(wave[k]),k)),2):
    r,dt=scores(i,j); scores_all[i,j]=(r,dt)
    if r>.95:edges.append((i,j))
    if r>.30:emit('pair',i,j,'best r',f'{r:.6f}','lag',f'{dt:.4f}','s',f'{int(dt//60)}:{dt%60:05.2f}')
other=[r for pair,(r,_) in scores_all.items() if pair not in edges]
emit('pairs checked',len(scores_all),'r > 0.95',sorted(edges),'largest r outside',round(max(other),6))
assert set(edges)=={(1,7),(5,10),(5,13),(10,13)}
assert scores_all[5,13][1]==454.35 and scores_all[10,13][1]==420 and scores_all[5,10][1]==34.35 and scores_all[1,7][1]==0
clusters=[set(v) for v in reps.values()]
for (i,j) in edges:
    a=next(c for c in clusters if i in c);b=next(c for c in clusters if j in c)
    if a!=b:a.update(b);clusters.remove(b)
emit('groups after merging identical decodes + clear full-file alignments',len(clusters),[sorted(c) for c in clusters]);assert len(clusters)==7
emit('PASS 7 groups (count the later and early versions of Copy separately); independent 7:34.35 alignment, Red Umbrella. Unrelated pairs reject global copy, including the two versions as a single waveform. This grouping is descriptive, not a claim of compositional independence.')
