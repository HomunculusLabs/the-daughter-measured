"""Mechanical checks independent of analyze.py's last-token reader: dpy crosscheck.py.
Read primary and natural TSVs, test selected rows against full-length sequences.
The model does not need to be changed, even in memory. No fitting, no model downloads.
"""
import sys
sys.dont_write_bytecode=True
import csv, json, gzip, math, hashlib, itertools
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from tools.common import WDIR, load
from daughter import rms_norm
import torch
torch.set_grad_enabled(False)
sha=lambda:hashlib.sha256((Path(WDIR)/'model.safetensors').read_bytes()).hexdigest()
original=sha();assert original=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
m=load(threads=1);w=m.W
image=torch.tensor([ch in '月花春青日白風天輕晚夜枝雨落冬梨秋葉水雪光紅流朵吹雲空星霜舟冷山飛寒夏塵依荷桃香淚蝶漢潮樹煙草木橋江滴' for ch in m.vocab])
word=torch.tensor([ch not in '。，？！\n ~＊' for ch in m.vocab])

def conditional(logp):
    a=logp/.85
    return (a[:,image].logsumexp(1)-a[:,word].logsumexp(1)).exp()

def read(x,ids):
    x=rms_norm(x)
    z=x[:,-1]@m.unembed.T+w['bias'][ids.size(1)-1]
    p=m._scores(x,'pointer',2)[:,-1]
    q=torch.cat((z,p),1).softmax(-1)
    return conditional(q[:,:384].scatter_add(1,ids.expand(len(q),-1),q[:,384:]).log())

def slow(text,don=None,units=(),attention=(),mode='whole'):
    ids=torch.tensor([m.encode(text)])
    x=m.embed[ids]; stream=[x];out={};stem={}
    for l in range(2):
        r=rms_norm(x)
        for h in range(2):
            label=f'L{l}H{h}';key=f'layers.{l}.heads.{h}'
            a=m._scores(r,key,h).softmax(-1);v=r@w[key+'.v'].T
            out[label]=(a,v)
            if label in attention:
                if mode!='value':a=don[0][label][0]
                if mode!='weights':v=don[0][label][1]
            stream.append((a@v)@w[key+'.o'].T)
        x=sum(stream)
        act=(rms_norm(x)@w[f'layers.{l}.first'].T).relu()
        if units:
            for j in units:
                if j//128==l:act[:,-1,j%128]=don[1][l][:,-1,j%128]
        stem[l]=act;stream.append(act@w[f'layers.{l}.second'].T);x=sum(stream)
    return float(read(x,ids)),(out,stem,stream)

# Explicit subset counterfactuals for the last-writer game, stock _scores with full history.
def last_check(text,c,t):
    players=['input','L0H0','L0H1','MLP0','L1H0','L1H1','MLP1']
    ids=torch.tensor([m.encode(text)])
    states=[];masks=[]
    for bits in itertools.product([0,1],repeat=7):
        masks.append(bits);states.append(sum((c,t)[bit][2][j] for j,bit in enumerate(bits)))
    val=read(torch.cat(states,0),ids).tolist()
    for j,k in enumerate(players):
        v=0.
        for mask,p in zip(masks,val):
            s=sum(mask)
            v+=p*(math.factorial(s-1)*math.factorial(7-s) if mask[j] else -math.factorial(s)*math.factorial(6-s))/math.factorial(7)
        yield 'last_'+k,v

with gzip.open('poems-D84.jsonl.gz','rt') as f:poems=[json.loads(x) for x in f]
with open('neurons.tsv') as f:units=list(csv.DictReader(f,delimiter='\t'))
indices=[128*int(r['unit'][1])+int(r['unit'][3:]) for r in units]
assert sorted(indices)==list(range(256))
errors=[];nrows=0
for arm in ('primary','natural'):
    with open(arm+'-sites.tsv') as f:rows=list(csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE))
    assert len(set(r['seed'] for r in rows))==len(rows)
    for r in rows:
        s=json.loads(r['prefix_json']);text=poems[int(r['seed'])-84026001];n=len(s)
        assert n==int(r['prefix_length']) and s.endswith('。') and text.startswith(s)
        if arm=='primary':assert text[n] not in '。，？！\n ~＊' and any(ch not in '。，？！\n ~＊' for ch in s.split('~')[-1])
        else:assert text[n]=='~' and text[n+1] not in '。，？！\n ~＊'
        for stage in ('first_','last_'):
            err=sum(float(v) for k,v in r.items() if k.startswith(stage))-float(r['T_image'])+float(r['C_image']);assert abs(err)<1e-9
    print(arm,'rows, corpus/prefix and allocation consistency PASS',len(rows))
    bylen=sorted(rows,key=lambda r:int(r['prefix_length']))
    for k in [0,len(rows)//4,len(rows)//2,len(rows)-1]:
        r=bylen[k];s=json.loads(r['prefix_json']);nrows+=1
        def check(key,p):errors.append((abs(p-float(r[key])),key))
        for key,sign in {'T':'~','C':'。','A':'','N':'\n'}.items():
            if key+'_image' in r:check(key+'_image',float(conditional(m.forward(torch.tensor([m.encode(s+sign)]))[:,-1])))
        t,donT=slow(s+'~');c,donC=slow(s+'。')
        for key,v in last_check(s+'~',donC,donT):check(key,v)
        for label,js in [('top8',indices[:8]),('bottom8',indices[-8:]),('MLP0',range(128)),('MLP1',range(128,256)),('bothMLP',range(256))]:
            check(label+'_loss',t-slow(s+'~',donC,js)[0]);check(label+'_rescue',slow(s+'。',donT,js)[0]-c)
        att=('L0H0','L0H1','L1H0','L1H1')
        for label in list(att)+['allHeads']:
            for tag,base,sign,don,sgn in [('loss',t,'~',donC,-1),('rescue',c,'。',donT,1)]:
                def score(mode):
                    z=slow(s+sign,don,attention=att if label=='allHeads' else (label,),mode=mode)[0]
                    return sgn*(z-base)
                y=score('whole');check(label+'_'+tag,y)
                if label!='allHeads':
                    a=score('weights');b=score('value')
                    check('weights-'+label+'_'+tag,(y+a-b)/2);check('value-'+label+'_'+tag,(y+b-a)/2)
print('full-length recalculation: pages',nrows,'comparisons',len(errors),'maximum absolute error %.4g'%max(errors)[0],max(errors)[1])
assert max(errors)[0]<1e-9 and sha()==original
print('crosscheck PASS weights unchanged',sha())
if 'D84 full-sequence crosscheck' not in Path('output.txt').read_text():
    with open('output.txt','a') as f:
        print('D84 full-sequence crosscheck PASS pages',nrows,'comparisons',len(errors),'maximum absolute error %.4g'%max(errors)[0],'weights unchanged',sha(),file=f)
