"""Independent reconstruction: D38 raw cache and D24 plants -> OLD display/grade,
join to new blind text/grade ON TEXT, not on the reread key or their export.
Check those as predictions. Replay every saved poem's sampling path with stock
causal forward and teacher forcing; score each stanza by full-sequence likelihood.
Run with the campaign dpy, from the verifier directory only.
"""
import sys
sys.dont_write_bytecode=True
import csv, gzip, hashlib, json, math, os, random, re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from contextlib import redirect_stdout

HOME=Path(__file__).resolve().parent
assert HOME==Path.cwd() and HOME.name=='20261225-burn-D38-reread-v'
R=HOME.parent/'20261225-burn-D38-reread'
D=HOME.parent/'20261224-wave4-D38'
PL=HOME.parent/'20261224-wave3-D24'/'output.txt'
W=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
sys.path.insert(0,str(HOME.parents[1]))
from tools.common import load
import torch

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def text(p):return p.read_text(encoding='utf-8')
def lines(p):return text(p).splitlines()
def doc(p):return json.loads(text(p))
def head(t):return re.sub('[~ ⏎\n。，？！]','',t)[:2]
def dial(a):return format(a/4,'g')
def anchor(m,f,chk,t):
    assert m in '012' and f in '-srh' and (f=='-')==(m=='2') and chk==head(t),(m,f,chk,t)

def files():
    print('D38-reread-v 2026-12-25: independent checks of 20261225-burn-D38-reread; source 20261224-wave4-D38')
    print('verifier prereg',sha(HOME/'PREREG.md'),'script',sha(HOME/'evidence.py'))
    print('weights initial',sha(W));assert sha(W)==expected
    ob=text(R/'output.txt'); r=doc(R/'setup.json'); d=doc(R/'confidence.json')
    assert sha(R/'output.txt')=='51e72730e0d5b35da0bfc87ba4344365e9f2902ee0b02bc931d75a458795cbc0'
    assert sha(R/'brief.md')=='d0bddfae1efaf7f3a641c29457126bb54a0dc16fc662b071ef8ce9e7ec29f15e'
    assert sha(R/'PREREG.md')=='64bdaed78ad8e9acbbf2cc66fb7468b036cc84349d629855e91f251ca9792ff5'
    assert sha(R/'marks-locked.sha256')=='f4b8a0349a1532ed922a3dd8b00b01481074bf0a0895208b0d6c539c68732e14'
    assert r['weight_start']==d['weights_start']==d['weights_end']==expected
    assert sha(R/'PREREG.md')==d['prereg'] and sha(R/'marks-locked.sha256')==d['seal']
    assert d['score_py']==sha(R/'score.py') and d['cpu_threads']==1
    assert sha(R/'key.json')==r['key_sha256']==d['key']
    paths=sorted(R.glob('*.marks'))
    locked={k:h for h,k in (x.split('  ') for x in lines(R/'marks-locked.sha256'))}
    assert set(locked)==set(p.name for p in paths)|{'blind.py','S.txt','P.txt','setup.json','lock.py','PREREG.md'}
    for k,h in locked.items():assert h==sha(R/k)
    for k,h in r['local'].items():assert h==locked[k]
    assert set(r['source'])=={str(p.relative_to(D.parent)) for p in [PL,D/'poems.json.gz']+[D/f'{v}{i}.txt' for v in ('sheet','ratings','guess') for i in (1,2,3)]}
    for k,h in r['source'].items():
        assert h==sha(D.parent/k) and h in ob
        if k.endswith('.txt') and (D.parent/k)!=PL:assert h in text(D/'PREREG.md')
    assert text(D/'PREREG.md').startswith(text(D/'PREREG-as-registered.md'))
    for p in [R/k for k in ['output.txt','brief.md','index_line.txt','PREREG.md','marks-locked.sha256','setup.json','key.json','paired.tsv','confidence.json','poem.txt','analyze.py']]+[D/'output.txt']:
        if p.name not in ('brief.md','index_line.txt') and p!=R/'output.txt':assert sha(p) in ob
        print(p.parent.name,p.name,sha(p))
    ts=lambda p:p.stat().st_mtime_ns
    assert ts(R/'PREREG.md')<min(ts(R/x) for x in ['S.txt','P.txt','key.json','setup.json'])
    assert max(ts(R/x) for x in ['S.txt','P.txt','key.json','setup.json'])<min(map(ts,paths))
    assert max(map(ts,paths))<ts(R/'marks-locked.sha256')<ts(R/'unblind.py')<ts(R/'confidence.json')<ts(R/'output.txt')<ts(R/'brief.md')
    for p in [R/'PREREG.md',R/'setup.json',*sorted(paths,key=ts),R/'marks-locked.sha256',R/'unblind.py',R/'confidence.json',R/'output.txt',R/'brief.md']:
        print('mtime',datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat(),p.name)
    print('key access timestamp on inspection',datetime.fromtimestamp((R/'key.json').stat().st_atime).astimezone().isoformat(),'not a proof of no earlier read')
    print('PASS seal entries',len(locked),'marks files',len(paths),'source pins',len(r['source']),'D38 grades/sheets/guesses in original dated log. Last pre-lock files S121/S601 match reported anchor edits.')

def sources():
    # Control sample identified from the D24 output, not from reread files.
    pl=text(PL).partition('SHEET 1 UNBLINDED')[2].partition("\nthe brief's example")[0].splitlines()
    plants=[]; heat=0
    for i,l in enumerate(pl):
        if re.match('^#\\d+ heat seed ',l):heat+=1
        if l.startswith('#') and ' matched seed ' in l:
            s=int(l.split()[3]); a={}
            for u in pl[i+1:i+3]:
                kind,g,t=re.fullmatch(r'  (ON|OFF) +(\d)  (.*)',u).groups(); a[kind]=(g,t)
            if s!=240001:plants.append((s,a))
    assert heat==60 and len(plants)==119
    rng=random.Random(38); rng.shuffle(list(range(2*heat)));rng.shuffle(plants)
    controls=[];allpoems=[]
    for j,(s,a) in enumerate(plants[:30]):
        k='ON' if j%2==0 else 'OFF'; mark,t=a[k]; arm=4 if k=='ON' else 0
        controls.append((s,t,[arm],mark)); allpoems.append((0,s,arm,t.replace('⏎','\n')))
    cache=json.loads(gzip.decompress((D/'poems.json.gz').read_bytes()))
    out={}; byold={}
    for q in (1,2,3):
        raw=cache[f'sheet {q}']; k=5 if q!=3 else 3
        if q==1: records=[(390001+i,[v[0] for v in row]) for i,row in enumerate(zip(*raw))]
        else: records=raw
        assert [row for s,row in records]==(cache['stock'][q-1] if q!=3 else cache['stock 3'])
        assert len(records)==[0,80,100,120][q] and [s for s,_ in records]==sorted(set(s for s,_ in records))
        items={}; armtext={}
        for seed,ps in records:
            assert len(ps)==k
            for arm,p in enumerate(ps):
                assert len(p)==81 and p.startswith('~')
                allpoems.append((q,seed,arm,p))
                if q==1:t=p
                else:
                    closed=[v.strip(' \n') for v in p.split('~')[1:-1]]
                    t=[v for v in closed if 10<=len(v)<=30][-1]
                t=t.replace('\n','⏎');armtext[seed,arm]=t
                items.setdefault((seed,t),[]).append(arm)
        # Recreate the Latin-square presentation, independent of unblinding files.
        seq=[s for s,_ in records]; insert=controls[:] if q==1 else []
        rng=random.Random(382023+q);rng.shuffle(seq);rng.shuffle(insert)
        blocks=[[] for _ in range(k)]
        for j,s in enumerate(seq):
            for t in set(armtext[s,i] for i in range(k)):
                at=items[s,t]; b=min((a-j)%k for a in at)
                blocks[b].append((s,t,at,''))
        displays=[]; rendered=[]
        for b,block in enumerate(blocks):
            block.extend(insert[b::k]);rng.shuffle(block)
            rendered.append(f'== block {b+1} ==')
            for row in block:
                displays.append(row);rendered.append(f'{len(displays)}  {row[1]}')
        assert ('\n'.join(rendered)+'\n').encode()==(D/f'sheet{q}.txt').read_bytes()
        guesses={}
        for ln in lines(D/f'guess{q}.txt'):
            if not ln:continue
            first,*raw=ln.split()
            for j,c in enumerate(''.join(raw),int(first)):
                assert j not in guesses;guesses[j]=int(c)
        marks={}
        for ln in lines(D/f'ratings{q}.txt'):
            i,g,f,c=ln.split();i=int(i);assert i not in marks;marks[i]=(g,f,c)
        assert set(guesses)==set(marks)==set(range(1,len(displays)+1))
        for i,(s,t,at,control) in enumerate(displays,1):
            assert t not in out
            g,f,c=marks[i];anchor(g,f,c,t)
            out[t]=dict(q=0 if control else q,s=s,at=at,d24=control,old=i,o=int(g),fo=f,guess=guesses[i],t=t)
            byold[q,i]=t
        print('sheet',q,'re-render bytes identical; shown',len(displays),'D24',len(insert),'main rows',len(items),'expanded',k*len(seq),'seeds',len(seq),min(seq),max(seq))
    seen=set()
    for ln in lines(D/'output.txt'):
        if ln.startswith('SHEET ') and 'UNBLINDED' in ln:q=int(ln.split()[1])
        if not ln.startswith('#'):continue
        h=re.fullmatch(r'#(\d+) (\d+) at (.+?): (\d) (.) guess ([\d.]+)  (.*)',ln)
        if not h:continue
        n,s,a,g,f,x,t=h.groups();i=int(n)
        assert t==byold[q,i] and t not in seen
        z=out[t];seen.add(t)
        if z['d24']:arms='plant '+('ON' if z['at']==[4] else 'OFF')+' D24 '+z['d24']
        else:arms='+'.join(map(dial,z['at']))
        assert (s,a,g,f,float(x))==(str(z['s']),arms,str(z['o']),z['fo'],z['guess']/4)
    assert len(seen)==len(out)==1139
    print('D38 item level match by displayed text',str(len(seen))+'/'+str(len(out)),'no duplicated displayed text')
    return out,allpoems

def join(rows):
    found={}; marks={}; codes={}; seeds=defaultdict(list)
    for fmt in 'SP':
        for i,ln in enumerate(lines(R/(fmt+'.txt')),1):
            n,sep,t=ln.partition(' ');bid=fmt+n
            assert n==str(i) and sep==' ' and bid not in found
            r=rows[t];assert ('S' if r['q']>1 else 'P')==fmt and 'id' not in r
            r['id']=bid;found[bid]=r;seeds[r['s']].append(i)
        for path in sorted(R.glob(fmt+'*.marks')):
            for ln in lines(path):
                n,*m=ln.split()
                for j,tok in enumerate(m,int(n)):
                    bid=fmt+str(j);r=found[bid];assert bid not in marks
                    g=tok[0];f=tok[1] if g!='2' else '-';anchor(g,f,tok[2 if g!='2' else 1:],r['t'])
                    r.update(a=int(g),fa=f);marks[bid]=tok;codes[bid]=g+f
    assert set(found)==set(marks) and len(rows)==len(found)
    key=[dict(id=bid,sheet=r['q'] or 1,old=r['old'],seed=r['s'],text=r['t'],at=r['at'],plant=not r['q']) for bid,r in found.items()]
    assert key==doc(R/'key.json')
    gaps=[b-a-1 for seq in seeds.values() for a,b in zip(seq,seq[1:])]
    assert min(gaps)>=20
    print('PASS text join independently recreates key: all',len(found),'displays/anchors,',sum(i.startswith('S') for i in found),'stanzas,',sum(i.startswith('P') for i in found),'poems; minimum same-seed intervening entries',min(gaps))
    print('seal-era corrected tokens:',[(i,marks[i]) for i in ['S179','S619','S711']])
    for i in ('S646','S21'):
        r=found[i];assert r['t'] in text(R/'brief.md') and r['t'] in text(R/'output.txt');print(i,'Opus',r['o'],r['fo'],'Astra',r['a'],r['fa'],r['t'])
    return found

@torch.no_grad()
def model(rows,allpoems):
    m=load(threads=1)
    assert torch.get_num_threads()==1 and m.embed.device.type=='cpu' and os.nice(0)>=15
    print('CPU stock model. Threads',torch.get_num_threads(),'nice',os.nice(0),'prompt ~ temperature 0.85, 80 characters. 0 off; 0.25 0.5 0.75 1 stock endpoint.')
    # One forward per observed trajectory. Causality makes every sampled prefix testable in parallel.
    # From ordinary stock p, subtract the unwanted fraction of copy mass at each emitted token.
    cnt=Counter()
    for q,s,k,p in allpoems:
        ids=m.encode(p);assert 1 not in ids and len(ids)==81 and m.decode(ids)==p
        x=torch.tensor(ids[:-1]).view(1,-1);ca={}
        probs=m.forward(x,cache=ca)[0].exp()
        if k!=4:probs.scatter_add_(1,x.expand(len(probs),-1),ca['copy'][0]*(k/4-1))
        probs[:,1]=0
        dist=probs.clamp_min(0).pow(1/.85);gen=torch.Generator().manual_seed(s)
        chosen=[int(torch.multinomial(d,1,generator=gen)) for d in dist]
        assert chosen==ids[1:],(q,s,k,chosen,ids)
        cnt[q]+=1
    print('PASS causal multinomial replay of all saved trajectories, incl D24 plants, by sheet (0 = plants)',dict(sorted(cnt.items())),sum(cnt.values()),'poems;',80*sum(cnt.values()),'steps')
    scores=doc(R/'confidence.json');errs=[];expected_ids=set()
    for bid,r in rows.items():
        if r['q']<2:continue
        t='~'+r['t'].replace('⏎','\n');tokens=m.encode(t);assert 1 not in tokens
        # Evaluate on the whole string incl. the final character. No temperature, mask, final ~ or ablation.
        lp=m.forward(torch.tensor([tokens]))[0]
        assert float((lp.exp().sum(1)-1).abs().max())<1e-12
        score=math.exp(math.fsum(float(lp[j,c]) for j,c in enumerate(tokens[1:]))/(len(tokens)-1))
        r['conf']=score;expected_ids.add(bid);errs.append(abs(scores['scores'][bid]-score))
    assert set(scores['scores'])==expected_ids and max(errs)<1e-12
    print('PASS independent stock geometric mean after ~, untempered; rows',len(errs),'max absolute score delta',max(errs))
    assert m.generate('~',80,temperature=.85,seed=20261225)==scores['ritual']==text(R/'poem.txt').removesuffix('\n')
    print('PASS saved ritual seed 20261225 verified in memory. Weights after replay:',sha(W));assert sha(W)==expected

def export_check(rows):
    tab=list(csv.DictReader(lines(R/'paired.tsv'),delimiter='\t'));assert len(tab)==len(rows)
    assert [t['id'] for t in tab]==list(rows)
    for z in tab:
        r=rows[z['id']];q=r['q'];t=r['t']
        assert (int(z['sheet']),int(z['old']),int(z['seed']),z['setting'],z['plant'],z['D24'],int(z['opus']),z['orig_fault'],int(z['astra']),z['fault'],float(z['guess']),z['text'])==(q or 1,r['old'],r['s'],'+'.join(map(dial,r['at'])),str(q==0),r['d24'],r['o'],r['fo'],r['a'],r['fa'],r['guess']/4,t)
        nd=len({t[i:i+2] for i in range(len(t)-1)})
        assert abs(float(z['cue'])-((len(t)-1-nd)/(len(t)-1)))<1e-14
        if q>=2:assert abs(float(z['conf'])-r['conf'])<1e-12
        else:assert z['conf']==z['selected']==''
    print('PASS paired.tsv: all fields except selected (checked in analyze.py). No author modules run.')

def main():
    files();a,p=sources();rows=join(a);model(rows,p);export_check(rows)
    outfile=HOME/'independent.json'
    outfile.write_text(json.dumps(list(rows.values()),ensure_ascii=False,indent=1)+'\n')
    print('independent.json',sha(outfile))
if __name__=='__main__':
    with open('evidence.txt','w',encoding='utf8',buffering=1) as f, redirect_stdout(f):main()
    print('evidence reconstruction complete')
