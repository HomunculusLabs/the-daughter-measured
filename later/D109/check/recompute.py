"""D109-v, step 2: dpy recompute.py. Independent from worker prepare/analyze.
Use the stock net for the ON arm, reconstruct final scores directly (not by
subtracting copy mass) to compute the OFF arm and test pre-softmax additivity.
"""
import sys
sys.dont_write_bytecode=True
from replay import t, log, pins, sha, stock, archive, table, prefix_data, SRC, OLD, HERE, ORIG
from itertools import combinations, product
from copy import copy
from collections import defaultdict
from pathlib import Path
import json, math, re

GROUP='你妳我他她吾汝君自人誰兒女童姊姐娘妹'
TRIO=(31,45,87)
SINGLES=[(i,) for i in TRIO]
MODES=('ON','OFF')
def subsets(rows): return [k for n in range(4) for k in combinations(rows,n)]
def name(k): return ','.join(str(a) for a in k) if k else 'none'
def glyph(c): return {'\n':'⏎',' ':'␣','\t':'TAB'}.get(c,c)
def val(x): return t.as_tensor(x,dtype=t.float64)
def compare(x,y):
    err=(val(x)-val(y)).abs().max().item()
    assert err<1e-7,err
    return err

def mark_differences(model):
    j=model.id['疼']; desc=model.W['descriptors'][:96]
    floor=desc.min(dim=1).values
    assert t.equal(desc>0.30,desc>floor[:,None])
    act={i:model.W['input.meaning'][:,i]*(desc[i,j]-floor[i]) for i in range(len(desc)) if desc[i,j]>floor[i]}
    assert list(act)==[10,11,31,45,79,87]
    log('active rows',list(act),'D26-repl proxy PERSON',GROUP,'length',len(GROUP),'T=1 unmasked ＊')
    return act

class Bank:
    def __init__(self,model,strings):
        self.m=model; self.size=len(strings); self.v=len(model.vocab)
        # Sort by length for narrow-batch scoring; restore true archive order below.
        self.ids=t.nn.utils.rnn.pad_sequence([t.tensor(model.encode(s)) for s in strings],batch_first=True,padding_value=model.id['＊'])
        self.last=t.tensor([len(s)-1 for s in strings]); self.width=self.ids.shape[1]
        assert (self.ids[t.arange(self.size),self.last]==model.id['疼']).all()
        self.ix=self.last.argsort().split(24)
        self.err=self.mass=0.
    def get(self,shift,scores=False):
        sub=copy(self.m); sub.embed=self.m.embed.clone(); sub.embed[sub.id['疼']]-=shift
        n=self.size; v=self.v
        # Capture the exact post-normalization state passed into the stock pointer.
        # Never change the stock pointer on the main pass.
        capture={}
        def observe(x,key,i):
            out=self.m._scores(x,key,i)
            if key=='pointer': capture.update(final=x,ptr=out)
            return out
        sub._scores=observe
        yes=t.empty((n,v),dtype=t.float64); no=t.empty_like(yes)
        if scores: full=t.full((n,v+self.width),-t.inf,dtype=t.float64)
        for ix in self.ix:
            z=self.last[ix]; w=z.max().item()+1; loc=(t.arange(len(ix)),z)
            inp=self.ids[ix,:w]; yes[ix]=sub.forward(inp)[loc].exp()
            raw=t.nn.functional.linear(capture['final'][loc],sub.unembed)+sub.W['bias'][z]
            p=capture['ptr'][loc]
            no[ix]=raw.softmax(-1)
            joint=t.cat((raw,p),dim=-1)
            if scores: full[ix,:v+w]=joint
            mixed=joint.softmax(-1)
            back=mixed[:,:v].scatter_add(1,inp,mixed[:,v:])
            self.err=max(self.err,compare(back,yes[ix]))
        for x in (yes,no):
            assert x.min()>0
            self.mass=max(self.mass,compare(x.sum(1),1.))
        return {'ON':yes,'OFF':no},full if scores else None
    def additive(self,scores):
        # Preserve the mask, add *raw* scores in joint space, and merge copies only at the end.
        baseline=scores[()]; mask=t.isfinite(baseline)
        assert all(t.equal(t.isfinite(s),mask) for s in scores.values())
        z=baseline.clone()
        z[mask]=t.stack([scores[key][mask] for key in SINGLES]).sum(0)-2*baseline[mask]
        joint=z.softmax(-1)
        return {'ON':joint[:,:self.v].scatter_add(1,self.ids,joint[:,self.v:]),'OFF':z[:,:self.v].softmax(-1)}

def anchor(m,act,p):
    poems=archive('fresh.jsonl.gz',OLD); rows=table('fresh-sites.tsv',OLD)
    assert len(poems)==20000 and sum('疼' in s for s in poems)==346
    allsites=[(i+1726030001,j) for i,text in enumerate(poems) for j in range(2,80) if text[j]=='疼']
    scores=t.rand(len(allsites),generator=t.Generator().manual_seed(172603)).tolist()
    picked={}
    for _,(seed,pos) in sorted(zip(scores,allsites)):
        picked.setdefault(seed,pos)
        if len(picked)==300: break
    assert list(picked.items())==[(int(r['seed']),int(r['position'])) for r in rows]
    old=Bank(m,[poems[seed-1726030001][:q+1] for seed,q in picked.items()]); base=old.get(0)[0]['ON']
    worst=compare(base[:,p].sum(1),[float(r['stock_person']) for r in rows])
    for k,col in [(TRIO,'HURT'),((45,),'tag45')]:
        y=old.get(sum(act[r] for r in k))[0]['ON']; diff=100*(y-base)
        d=diff[:,p].sum(1); tv=diff.relu().sum(1)
        worst=max(worst,compare(d,[float(r['pp_'+col]) for r in rows]),compare(tv,[float(r['tv_pp_'+col]) for r in rows]))
        result=f'{col} PERSON {d.mean():+.2f} TV {tv.mean():.2f} pp'
        assert result in ORIG
        log('D26-repl archived calibration',len(rows),result)
    assert worst<1e-8
    log('D26-repl seeded site selection and paired effects PASS; worst pp',worst)

# Work with twice each group's half-variation. The signed surplus is the
# difference in total group mass. Half the remainder must match internally
# under a minimum-crossing assignment. The lower endpoint permits crossing
# in both directions, reducing each group by at most the other internal term.
def account(delta,p):
    a=delta[:,p]; b=delta[:,~p]
    ds=a.sum(1); mag=ds.abs(); ap=a.abs().sum(1); ac=b.abs().sum(1)
    tv=delta.relu().sum(1); internal=(ap-mag)/2; rest=(ac-mag)/2
    assert compare(ds,-b.sum(1))<1e-9 and compare(internal+rest+mag,tv)<1e-9
    return {'TV':tv,'P':internal,'C':rest,'B':mag,'D':ds,'intoP':(mag+ds)/2,'outP':(mag-ds)/2,'Pmin':(internal-rest).relu()}

def positive_controls():
    x=val([[2,-2,0,0],[0,0,-3,3],[2,0,-2,0],[0,-2,0,2],[3,-4,2,-1]])
    got=account(x,t.tensor([True,True,False,False]))
    for k,want in {'TV':[2,3,2,2,5],'P':[2,0,0,0,3],'C':[0,3,0,0,1],'B':[0,0,2,2,1],'D':[0,0,2,-2,-1],'Pmin':[2,0,0,0,2]}.items(): compare(got[k],want)
    log('Known-answer internal, external, opposing boundary and mixed-flow controls PASS')

def aggregate(a):
    out={k:v.mean().item() for k,v in a.items()}
    out['absD']=abs(out['D']); out['cancel']=2*min(out['intoP'],out['outP'])
    for k in ('P','C','B','absD','cancel','Pmin'): out[k+'%']=100*out[k]/out['TV'] if out['TV'] else 0.
    out['canB%']=100*out['cancel']/out['B'] if out['B'] else 0.
    return out

def take(d,mask): return {key:x[mask] for key,x in d.items()}

def audit_tables(m,bank,where,results,norms,p):
    primary=t.tensor([v[2] for v in where]); seeds=[s for s,_,_,_ in where]
    site=defaultdict(list)
    for row in table('sites.tsv'): site[row['mode'],row['cut']].append(row)
    total=table('subsets.tsv'); subs={(r['mode'],r['cut']):r for r in total}
    expected=set(product(MODES,[name(k) for k in norms])); assert len(total)==len(expected) and set(site)==set(subs)==expected
    chars=table('characters.tsv'); assert len(chars)==len(MODES)*len(m.vocab)
    charmap={(r['mode'],r['char']):r for r in chars}
    st_err=ag_err=ch_err=0.; nr=0; summary={}; data={}
    for mode,probs in results.items():
        base=probs[()]; summary[mode]={}
        for k,q in probs.items():
            delta=100*(q-base); acc=account(delta,p)
            acc['d你']=delta[:,m.id['你']]; acc['d我']=delta[:,m.id['我']]; acc['PERSON%']=100*q[:,p].sum(1)
            key=(mode,name(k)); rows=site[key]; nr+=len(rows)
            assert [int(r['seed']) for r in rows]==seeds
            assert [(int(r['pos']),int(r['primary'])) for r in rows]==[(z,int(ok)) for _,z,ok,_ in where]
            assert set(rows[0])==set(acc)|{'mode','cut','seed','pos','primary'}
            for field,series in acc.items():
                st_err=max(st_err,compare(series,[float(r[field]) for r in rows]))
            stats=aggregate(take(acc,primary)); stats['norm']=norms[k]
            assert set(subs[key])==set(stats)|{'mode','cut'}
            ag_err=max(ag_err,compare(list(stats.values()),[float(subs[key][field]) for field in stats]))
            summary[mode][k]=stats
            textline=' '.join([mode,name(k),*[f'{stats[col]:.4f}' for col in list(subs[key])[2:]]])
            # tiny zeros can change sign under independent summation
            assert textline.replace(' -0.0000 ',' 0.0000 ') in ORIG.replace(' -0.0000 ',' 0.0000 '),textline
            if k==TRIO:
                data[mode]=take(acc,primary)
                for sens,ix in [('1..80',t.ones_like(primary)),('2..79',primary&(bank.last>=2))]:
                    b=aggregate(take(acc,ix)); line=' '.join([f'SENSITIVITY {mode} {sens} n {int(ix.sum())}',*[f'{c}={b[c]:.3f}' for c in ('TV','P','C','B','D','cancel','P%')]])
                    assert line in ORIG; log(line)
                by_char={'in_P':p,'base_pct':base[primary].mean(0)*100,'triple_pct':q[primary].mean(0)*100,'net_pp':delta[primary].mean(0),'gross_gain_pp':delta[primary].relu().mean(0),'gross_loss_pp':(-delta[primary]).relu().mean(0)}
                for field,vec in by_char.items():
                    ch_err=max(ch_err,compare(vec,[float(charmap[mode,glyph(c)][field]) for c in m.vocab]))
                loss=by_char['gross_loss_pp']; leader=int(loss.masked_fill(p,-1).argmax()); assert m.vocab[leader]=='。'
                log('largest complement loss all-site mean',mode,'。',f'{loss[leader]:.4f}','pp')
                assert '。:'+format(loss[leader],'.4f') in ORIG
        for focal in subsets(TRIO)[1:]:
            others=[v for k,v in summary[mode].items() if k!=focal and len(k)==len(focal)]
            rankline=next(v for v in ORIG.splitlines() if v.startswith(f'RANK {mode} {name(focal)} '))
            for field in ['TV','absD','P%','B','cancel','canB%']:
                value=summary[mode][focal][field]; alt=[row[field] for row in others]; rank=1+sum((x<value if field=='absD' else x>value) for x in alt)
                assert f'{field}={value:.3f} rank {rank}/{len(others)+1} others median {val(alt).quantile(.5):.3f}' in rankline
                if focal==TRIO:
                    if field in ['TV','absD','P%']: assert rank==(len(others)+1 if field=='TV' else 1)
                    log('ranking',mode,field,format(value,'.3f'),'rank',rank,'of',len(others)+1,'other',len(others),'range',f'{min(alt):.3f}',f'{max(alt):.3f}')
    log('PASS sites.tsv',nr,'rows all columns incl sensitivities; max error',st_err,'subsets.tsv',len(total),'rows + printed table and ranks; max error',ag_err,'characters.tsv',len(chars),'rows; max error',ch_err)
    return data,primary

def run():
    pins('begin direct recomputation'); m=stock(); act=mark_differences(m)
    p=t.tensor([c in GROUP for c in m.vocab]); assert int(p.sum())==len(GROUP)==len(set(GROUP))
    positive_controls(); anchor(m,act,p)
    _,where=prefix_data(); bank=Bank(m,[s for _,_,_,s in where])
    results={mode:{} for mode in MODES}; scores={}; norms={}
    for k in subsets(tuple(act)):
        shift=sum((act[r] for r in k),t.zeros_like(m.embed[0])); norms[k]=shift.norm().item()
        probs,score=bank.get(shift,k==() or k in SINGLES)
        if score is not None: scores[k]=score
        for mode in MODES: results[mode][k]=probs[mode]
    assert max(bank.err,bank.mass)<1e-10
    log('stock + raw joint logits all modes:',len(norms),'cuts including',len(subsets(TRIO)),'hurt subsets; max reconstruction error',bank.err,'mass error',bank.mass)
    data,primary=audit_tables(m,bank,where,results,norms,p)
    from statistics_check import inference
    inference(m,results,bank.additive(scores),data,primary,p)
    pins('end direct recomputation')
    snapshot=json.loads(Path('source_sha256.json').read_text())
    assert {f.name:sha(f) for f in SRC.iterdir() if f.is_file()}==snapshot
    log('PASS unchanged D109 source snapshot',len(snapshot),'files')
if __name__=='__main__':
    with t.inference_mode(): run()
