"""D131 post-hoc coverage check; campaign dpy native.py after analyze.py."""
import sys
sys.dont_write_bytecode=True
import csv,gzip,re,json,io
from collections import Counter,defaultdict
from contextlib import redirect_stdout
from pathlib import Path
import torch as t
from analyze import pins, digest, load, PINS, X, TARGET, CUES, fmt, check, ERR
from daughter import rms_norm

SUP='acd71ff0b173e2dd466127e1c1199756d5e128a8feeb4521f4626b528ba1b9cc'
OUT=Path('output.txt'); SEP='=== D131 post-hoc native spelling coverage ==='

def measure(m,ch,bridge,rows):
    # Read only literal observed frames. All variants have the SAME ids; even V for other uses of X stays.
    w=m.W;n=len(rows);ii=t.arange(n);pos=t.tensor([len(p)-1 for _,p in rows]);s=pos-1-bridge
    ids=t.zeros((n,int(pos.max())+1),dtype=t.long)
    for j,(_,p) in enumerate(rows):ids[j,:len(p)]=t.tensor(m.encode(p))
    assert (ids[ii,s]==m.id[ch]).all() and (ids!=1).all()
    modern=ch in '我你妳';first=ch in '我吾'
    alts=('你妳' if modern else '汝君') if first else ('我' if modern else '吾')
    f,secs=('吾','汝君') if modern else ('我','你妳')
    assert not set(f+secs).intersection(alts+ch)
    # A pre-V normalized vector for each arm. Role-only donors retain every other descriptor value.
    v=[m.embed[m.id[ch]]]
    for d in alts:
        card=w['descriptors'][:,m.id[ch]].clone();card[2:4]=w['descriptors'][2:4,m.id[d]]
        v += [m.embed[m.id[d]],w['input.word'][:,m.id[ch]]+w['input.meaning']@card]
    v=rms_norm(t.stack(v));arms=len(v)
    c={};base=m.forward(ids,c)[ii,pos].exp().scatter_add(1,ids,-c['copy'][ii,pos]);base/=base.sum(1,keepdim=True)
    # Full sequence, no cached context or subtraction-and-add-back of an attention write.
    x=m.embed[ids.repeat(arms,1)];rr=t.arange(n*arms);p=pos.repeat(arms);su=s.repeat(arms)
    for layer in (0,1):
        h=rms_norm(x); add=0
        for head in (0,1):
            name=f'layers.{layer}.heads.{head}'
            a=m._scores(h,name,head).softmax(-1);val=h@w[name+'.v'].T
            if layer==head==0:
                val[rr,su]=v.repeat_interleave(n,dim=0)@w[name+'.v'].T
                # We use the modified value only in the final row of this attention matrix.
                z=a@(h@w[name+'.v'].T);z[rr,p]=t.bmm(a[rr,p].unsqueeze(1),val).squeeze(1)
            else:z=a@val
            add+=z@w[name+'.o'].T
        x=x+add
        x=x+(rms_norm(x)@w[f'layers.{layer}.first'].T).relu()@w[f'layers.{layer}.second'].T
    logits=(rms_norm(x[rr,p])@m.unembed.T+w['bias'][p]).view(arms,n,-1)
    check('literal receiver vs stock vocab',logits[0].softmax(-1)-base)
    score=logits[:,:,m.encode(secs)].mean(-1)-logits[:,:,m.id[f]]
    delta=(score[:1]-score[1:])*(1 if first else -1)
    return delta.view(len(alts),2,n).mean(0).T

def show(a):
    return f'mean {a.mean():+.5f} range [{a.min():+.5f}, {a.max():+.5f}] positive {int((a>0).sum())}/{len(a)}'

@t.inference_mode()
def run():
    pins('supplement-start');assert digest('SUPPLEMENT.md')==SUP
    print('SUPPLEMENT sha256',SUP,'native.py',digest('native.py'))
    print('Descriptive only. First eligible frame per poem, pooled targets within original spelling. Up to 64 unused seeds each. Full V vs role-only swap on the actual recipient; F minus S sign.')
    m=load(threads=1);assert m.embed.device.type=='cpu' and t.get_num_threads()==1
    with open('frames.tsv',encoding='utf8') as stream:
        main=[r for r in csv.DictReader(stream,delimiter='\t') if r['source']=='native']
    used={int(r['seed']) for r in main};assert len(used)==len(main)
    print('Excluding',len(used),'primary native seeds. Reference checks below on separate exact cases in that sample.')
    # Recalculate up to two primary original recipients per form and gap. Not in extension results.
    tested=0
    for b in (0,1):
        for ch in X:
            obs=[r for r in main if r['original']==ch and int(r['bridge'])==b][:2]
            if not obs:continue
            samples=[(int(r['seed']),json.loads(r['history_json'])+ch+('也' if b else '')+r['cue']) for r in obs]
            check('primary V actual from TSV',measure(m,ch,b,samples)[:,0]-t.tensor([float(r['actual']) for r in obs]));tested+=len(obs)
    print('Receivers compared against original per-frame table',tested)
    pattern=re.compile('(['+X+'])(也?)(['+CUES+'])');pools=defaultdict(list)
    with gzip.open(PINS['D53'][0],'rt',encoding='utf8') as fp:
        for i,line in enumerate(fp):
            seed=53000001+i
            if seed in used:continue
            text=json.loads(line);hit=pattern.search(text[:-1])
            if not hit or hit[3] not in TARGET:continue
            k=(int(bool(hit[2])),hit[1]);q=pools[k]
            if len(q)<64:q.append((seed,text[:hit.end()]))
        assert i==289999
    allv=[]
    with open('native.tsv','w',encoding='utf8',newline='') as stream:
        out=csv.writer(stream,delimiter='\t',lineterminator='\n');out.writerow(['seed','position','original','bridge','cue','fullV','roleOnly'])
        for b in (0,1):
            for ch in X:
                q=pools[b,ch];n=len(q)
                if n==0:
                    print('extra native',b,ch,'no eligible frames');continue
                a=t.cat([measure(m,ch,b,q[k:k+16]) for k in range(0,n,16)])
                assert t.isfinite(a).all();allv.append(a)
                print('extra native',b,ch,'n',n,'thin' if n<32 else '','cue counts',dict(Counter(z[-1] for _,z in q)),'fullV',show(a[:,0]),'roleOnly',show(a[:,1]))
                for j,(seed,text) in enumerate(q):
                    assert seed not in used;used.add(seed)
                    out.writerow([seed,len(text)-2-b,ch,b,text[-1],*['%.10f'%v for v in a[j]]])
    pooled=t.cat(allv);print('extra descriptive only (nonrepresentative, pooled over rows) fullV',show(pooled[:,0]),'roleOnly',show(pooled[:,1]))
    print('native.tsv',digest('native.tsv'))
    for k,d in ERR.items():print('GATE',k,'max abs %.4g'%d)
    pins('supplement-end');print('GATES PASS supplement')

if __name__=='__main__':
    text=OUT.read_text(encoding='utf8').split(SEP)[0]
    assert 'GATES PASS' in text and digest('frames.tsv') in text and digest('analyze.py') in text
    stream=io.StringIO()
    with redirect_stdout(stream):run()
    OUT.write_text(text+SEP+'\n'+stream.getvalue(),encoding='utf8')
    print(stream.getvalue())
