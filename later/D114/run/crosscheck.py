"""dpy crosscheck.py, after dpy analyze.py. See EXPLORATORY.md.
Recount mechanics via split+regex; second route to weighted point comparisons using grade files;
append interpretive checks and a compact percent table to output.txt, without changing original receipts.
"""
import sys
sys.dont_write_bytecode=True
import re, hashlib, csv, json, random, math
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean
ARMS=('stock','off','gate','random')
P=Path('output.txt'); sep='\n----- D114 descriptive appendage / independent code path -----\n'
main=P.read_text().split(sep)[0]
assert 'End integrity PASS' in main
out=[]
def say(*args): out.append(' '.join(map(str,args)))
def digest(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def cell(label,arm):
    s=next(line for line in main.splitlines() if line.startswith(label+' stock '))
    z=re.search(r'\b'+arm+r' ([+-][0-9.]+) ',s); return float(z.group(1))
def verify(label,arm,v):
    assert abs(v-cell(label,arm))<=.0000050001,(label,arm,v,cell(label,arm))

def direct(text):
    chunks=text.split('~')[1:]; choices=[]; left=[]; stanzas=[]; triple=False
    for k,s in enumerate(chunks):
        if k<len(chunks)-1 and 10<=len(s.strip(' \n'))<=30 and re.search(r'[^。，？！ \n]',s): choices.append(s.strip(' \n'))
        lines=re.findall(r'[^。，？！ \n]+',s)
        if lines: left.append(lines[0][0])
        if any(v>2 for v in Counter(t[i:i+2] for t in lines for i in range(len(t)-1)).values()): triple=True
        if k==len(chunks)-1 and s and s[-1] not in '。，？！ \n': lines=lines[:-1]
        stanzas.append(Counter(lines))
    loop={x for c in stanzas for x,v in c.items() if v>=3}
    ref={x for x,n in Counter(x for c in stanzas for x in c if len(x)>=3).items() if n>=2}
    hits=sum(x==y for x,y in zip(left,left[1:])); pairs=max(0,len(left)-1)
    return choices,loop,ref,hits,pairs,triple

def mechanics():
    totals=[Counter() for a in ARMS]; leads=[Counter() for a in ARMS]; pools={'P':{},'S':{}}
    structures=iter(csv.DictReader(open('structural.tsv'),delimiter='\t'))
    for ix,buf in enumerate(open('poems.jsonl')):
        r=json.loads(buf); s=r['seed']; chosen=[]
        for a,text in enumerate(r['text']):
            z=next(structures); assert int(z['seed'])==s and z['arm']==ARMS[a]
            eligible,loop,ref,h,p,third=direct(text)
            assert (set(z['looplines'].split()),set(z['reflines'].split()),int(z['hits']),int(z['pairs']),int(z['third']),int(z['eligible_n']))==(loop,ref,h,p,int(third),len(eligible))
            n=totals[a]; n.update(dict(loops=int(bool(loop)),refs=int(bool(ref)),hit=h,pairs=p,clean=int(bool(ref and not loop)),third=int(third),N=1))
            if loop:
                lengths=[len(x) for x in loop]; kind='mixed' if min(lengths)==1 and max(lengths)>1 else ('single' if max(lengths)==1 else 'longer')
                n[kind]+=1; leads[a].update(sorted(loop))
            if ix<1536: chosen.append(text)
            elif eligible:
                quant=random.Random(s+84100279).random()
                chosen.append(eligible[math.floor(len(eligible)*quant)])
        if len(chosen)==4: pools['P' if ix<1536 else 'S'][s]=[t.replace('\n','⏎') for t in chosen]
    assert next(structures,None) is None
    say('Percent key: loop, refrain, adjacent-stanza same opener, clean refrain, third pair. Also exploratory decomposition by tripled line length.')
    for a,name in enumerate(ARMS):
        c=totals[a]; rates=[c['loops']/c['N'],c['refs']/c['N'],c['hit']/c['pairs'],c['clean']/c['N'],c['third']/c['N']]
        for k,x in zip(('loop','refrain','anaphora','clean','third'),rates): verify('mechanical '+k,name,x)
        say(name,' '.join(f'{100*v:.2f}%' for v in rates),'loop poems',c['loops'],'single-only',c['single'],'longer-only',c['longer'],'both',c['mixed'],'any longer',c['longer']+c['mixed'],'leading repeated lines (poem counts)',leads[a].most_common(8))
    say('Loop relative reduction gate from stock',f"{100*(1-totals[2]['loops']/totals[0]['loops']):.2f}%")
    say('Recount PASS split/regex checks identical for all',sum(c['N'] for c in totals),'poems.')
    return pools

def score(c):
    v=int(c[0]); return {'mark':v,'good':int(v==2),'broken':int(v==0), **{x:int(c.endswith(x)) for x in 'rsh'}, **{x+'_loss':(2-v)*int(c.endswith(x)) for x in 'rsh'}}

def readers(pools):
    # Unique sealed files, labels absent from BRIEF/texts. Hash snapshots before joining.
    ratings={}; inputs={}; sessions=set()
    for j in range(1,9):
        d=Path('reader'+str(j)); assert {q.name for q in d.iterdir()}=={'BRIEF.md','P.txt','S.txt','P.marks','S.marks'}
        sessions.add(Path('dispatch'+str(j)+'.log').read_text().splitlines()[0]); lock=Path(f'sealed{j}.sha256').read_text()
        for f in 'PS':
            file=d/(f+'.marks'); assert digest(file)+'  '+str(file) in lock
            for i,(item,rating) in enumerate(zip((d/(f+'.txt')).read_text().splitlines(),file.read_text().splitlines(),strict=True),1):
                code,val=rating.split(); name,body=item.split(' ',1); assert code==name==f+f'{i:03}'
                ratings[j-1,name]=val; inputs[j-1,name]=body
    say('Unique reader session headers',len(sessions),'fresh folder audits',8,'input and sealed code mappings',len(ratings))
    assert len(sessions)==8
    info,key=json.loads(Path('key.json').read_text()); id_map=set()
    for form,pool in pools.items():
        counts=Counter(); from_group={}; selected=defaultdict(dict); ids=set()
        for s,(a,b,c,d) in pool.items():
            k=0 if c!=d else 1 if a!=c else 2
            counts[k]+=1; from_group[s]=k
        for r in key:
            if r['form']!=form: continue
            s=r['seed']; a=r['arm']; ii=r['reader'],r['id']; assert ii not in id_map; id_map.add(ii)
            assert (s,r['reader']) not in ids; ids.add((s,r['reader']))
            assert from_group[s]==r['stratum'] and pool[s][a]==r['display']==inputs[ii]
            selected[s][a]=score(ratings[ii])
        by=Counter(from_group[s] for s in selected); mass={s:counts[from_group[s]]/(by[from_group[s]]*len(pool)) for s in selected}
        assert abs(sum(mass.values())-1)<1e-12 and len(selected)==256
        say('masked',form,'arm-balanced read seeds',len(selected),'of',len(pool),'sampling strata pop/sample',*[f'{counts[k]}/{by[k]}' for k in range(3)])
        weighted={}; q=['mark','good','broken','r','s','h','r_loss','s_loss','h_loss']
        for x in q:
            for a,name in enumerate(ARMS):
                values={s:mean(Y[b][x] for b in range(4) if pool[s][b]==pool[s][a]) for s,Y in selected.items()}
                v=math.fsum(mass[s]*z for s,z in values.items()); weighted[a,x]=v
                verify(form+' pooled '+x,name,v)
                if x in ['mark','good','broken','r']: verify(form+' raw '+x,name,math.fsum(mass[s]*Y[a][x] for s,Y in selected.items()))
        say('Weighted marks: mean; good, broken, stuck, wording and fit as percentages; loss from r/s/h')
        for a,name in enumerate(ARMS):
            v=[weighted[a,k] for k in q]; say(form,name,f'{v[0]:.5f}',*[f'{100*z:.2f}%' for z in v[1:6]],*[f'{z:.5f}' for z in v[6:]])
        for b in [0,3,1]:
            changed=sum(row[b]!=row[2] for row in pool.values()); fraction=changed/len(pool)
            sub=[s for s in selected if pool[s][b]!=pool[s][2]]; sw=sum(mass[s] for s in sub)
            # Only the sham comparison is exactly determined by strata: the first
            # stratum includes both gate==stock and gate!=stock. Recount per group.
            observed=Counter(from_group[s] for s in sub)
            expected=sum(counts[k]*observed[k]/by[k] for k in counts)/len(pool)
            assert abs(sw-expected)<1e-10
            if b==3: assert abs(sw-fraction)<1e-10
            say(form,'changed share gate vs',ARMS[b],f'weighted sample {sw:.6f} population {fraction:.6f}')
            note='all' if b==1 else 'changed-only'
            say(form,'gate vs',ARMS[b],f'changed {changed}/{len(pool)} = {100*fraction:.2f}%, sampled {len(sub)}/{len(selected)}; {note} mark and stuck deltas',*[f'{(weighted[2,k]-weighted[b,k])/(1 if b==1 else sw):+.5f}' for k in ['mark','r']])
            say(form,'gate vs',ARMS[b],'lost-point changes by r,s,h',*[f'{weighted[2,k]-weighted[b,k]:+.5f}' for k in ['r_loss','s_loss','h_loss']])
    assert len(id_map)==len(inputs)
    say('Point match PASS: every pooled outcome, both formats, all arms; raw mark, good, broken, r. No grade substitution.')

if __name__=='__main__':
    say('Post-registration descriptive checks (see EXPLORATORY.md), not extra tests.')
    pools=mechanics(); readers(pools)
    say('Percentage point rendering of previously printed probability differences, rescaled from 5 decimals:')
    for z in main.splitlines():
        if not re.search('^  (mechanical (loop|refrain|clean|anaphora)|[PS] pooled (good|broken|r|s|h)|fixed|S missing) gate -',z): continue
        pre,rest=z.split(' - '); arr=rest.split()
        say(pre.strip(),'-',arr[0],*[f'{100*float(v):+.3f}' for v in re.findall(r'[+-]\d+\.\d+',rest)[:3]],'pp')
    say('Literals: blind scale 0–2; margins 4, 1, 2, 1, 3 percentage points; 0.080 and 0.100 marks. 95% two-sided intervals; 5000 resamples.')
    say('crosscheck.py SHA256',digest('crosscheck.py'),'PREREG.md',digest('PREREG.md'))
    say('final read-only weights SHA256',digest('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'))
    P.write_text(main+sep+'\n'.join(out)+'\n'); print('Cross-check PASS; output.txt',digest(P))
