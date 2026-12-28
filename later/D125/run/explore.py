"""D125 exploratory diagnostics registered separately after main results.
Run via dpy after analyze.py. All denominators come from saved poems.
"""
import sys
sys.dont_write_bytecode=True
from writer import th, sha, WT, WFILE, load_checked, retrieve, N, T, FIRST, CELLS, CORNERS, HERE, TEMP
from collections import Counter, defaultdict
from pathlib import Path
import gzip, json, contextlib,io,csv,copy,math

MARK='[EXPLORATORY APPENDIX]'
GROUPS=['signs','mixed','flatHan','variedHan']

def classify(block):
    n=sum('\u4e00'<=c<='\u9fff' for c in block)
    if n==0:return 'signs'
    if n<len(block):return 'mixed'
    return 'flatHan' if len(set(block))==1 else 'variedHan'

def read_totals():
    with gzip.open('by_seed.tsv.gz','rt',encoding='utf8') as f:
        data=list(csv.DictReader(f,delimiter='\t'))
    assert len(data)==N and all(int(row['seed'])==FIRST+i for i,row in enumerate(data))
    return data

def classify_all(m,pages,stats):
    groups=defaultdict(Counter);phrases=defaultdict(Counter);records={}; lengths={}
    for cell in CELLS:
        labels=[]; widths=Counter()
        for i,row in enumerate(pages[cell].tolist()):
            text=m.decode(row[1:]); old=set(); started=False; counts=Counter(); opportunities=[]
            assert len(text)==T
            for t,c in enumerate(text):
                # Candidate sets independently from strings in the prefix ending BEFORE c.
                y=text[:t];z=y+c
                ext={y[-w] for w in old}
                fresh={y[-w] for w in range(2,7) if t>=2*w-1 and y[-2*w+1:-w]==y[-w+1:]}-ext
                counts['Eo']+=int(bool(ext)); counts['So']+=int(bool(fresh))
                if ext:
                    phase=y[-min(old):]
                    opportunities.append((t,started,phase,[m.id[v] for v in sorted(ext)]))
                matches={w for w in range(2,7) if len(z)>=w+w and z[-w:]==z[-2*w:-w]}
                assert bool(matches)==(c in fresh or c in ext) and bool(matches&old)==(c in ext)
                started=bool(matches and not matches&old);old=matches
                if matches:
                    counts['total']+=1;counts['S' if started else 'E']+=1
                    block=z[-min(matches):];groups[cell][classify(block)]+=1;widths[len(block)]+=1
                    rot=min(block[r:]+block[:r] for r in range(len(block)))
                    phrases[cell][rot]+=1
            for k in ['total','S','E','So','Eo']:
                assert counts[k]==float(stats[i][cell+'.'+k]),(i,cell,k)
            labels.append(opportunities)
        records[cell]=labels; lengths[cell]=widths
    print('all literal count and opportunity identities PASS on',len(CELLS)*N,'poems')
    print('Shortest period classification; all non-Han=signs, mixed=Han and signs; some-Han rate includes constant runs.')
    print('cell total',*GROUPS,'someHanRate w2 w3 w4 w5 w6')
    for c in CELLS:
        q=groups[c]; print(c,q.total(),*(q[k] for k in GROUPS),f'{(q.total()-q["signs"])/(N*T):.6f}',*(lengths[c][w] for w in range(2,7)))
    for s in ['on','off']:
        a='keep_'+s;b='both_'+s
        net=groups[b].total()-groups[a].total();ds=groups[b]['signs']-groups[a]['signs']
        print(s,'extra endpoints',net,'signs',ds,'signs share',f'{ds/net:.6f}','extra with Han',net-ds,'change with Han',f'{(net-ds)/(N*T):+.6f}')
        print('Most added rotations (representative, keep, both, change, fraction of net change):')
        for block,n in (phrases[b]-phrases[a]).most_common(8):
            print(s,json.dumps(block,ensure_ascii=False),phrases[a][block],phrases[b][block],n,f'{n/net:.6f}')
    return records

def score(m,pages,records,stats):
    edited=copy.copy(m);edited.W=dict(m.W);edited.W['position.0']=m.W['position.0'].triu(1)
    assert (edited.W['position.0'].tril()==0).all()
    worst=0.; tabs={}
    for c in ['keep_on','both_on']:
        data=[]
        for lo in range(0,N,32):
            ids=pages[c][lo:lo+32,:-1]; values=[]
            for z in (m,edited):
                lp=z.forward(ids);lp[:,:,1]=-math.inf;values.append((lp/TEMP).softmax(-1))
            for j in range(len(ids)):
                i=lo+j; per=[0.,0.]
                for t,start,phase,targets in records[c][i]:
                    a,b=[float(p[j,t,targets].sum()) for p in values]
                    per[0]+=a;per[1]+=b;data.append((start,phase,len(targets),b-a))
                for val,h in zip(per,['keep','both']):
                    worst=max(worst,abs(val-float(stats[i][f'f.{c}.{h}.E.on'])))
        tabs[c]=data
    print('Extension sums per seed vs main analysis max_abs',f'{worst:.3g}');assert worst<1e-9
    print('Extension probability change after joint removal, ON, all opportunities vs same phase and first/later status. No p-values; matching is descriptive.')
    for desc,test in [('first',True),('later',False),('all',None)]:
        means=[]; total=[]
        for c in ['keep_on','both_on']:
            table=defaultdict(list); diffs=[]
            for start,phase,n,d in tabs[c]:
                if test is not None and test!=start:continue
                diffs.append(d)
                if n==1:table[start,phase].append(d)
            means.append(table); total.append(len(diffs))
            print(desc,c,'n',len(diffs),'unambiguous',sum(map(len,table.values())),'before matching',f'{sum(diffs)/len(diffs):+.6f}')
        x,y=means; keys=sorted(set(x)&set(y)); w={k:min(len(x[k]),len(y[k])) for k in keys}; size=sum(w.values())
        print(desc,'shared groups',len(keys),'effective matched weight per side',size,'fraction of total',*(f'{size/q:.6f}' for q in total))
        if size:
            print(desc,'matched keep_on, both_on',*(f'{sum(w[k]*sum(t[k])/len(t[k]) for k in keys)/size:+.6f}' for t in means))

@th.inference_mode()
def main():
    out=HERE/'output.txt';text=out.read_text(); buf=io.StringIO()
    assert MARK not in text and text.endswith('D125 integrity gates PASS, weights and registration unchanged.\n')
    assert sha('by_seed.tsv.gz') in text and sha('analyze.py') in text
    with contextlib.redirect_stdout(buf):
        print(MARK,'D125, same sample after primary verdict; see SUPPLEMENT.md.')
        print('explore.py SHA256',sha(__file__),'SUPPLEMENT.md SHA256',sha('SUPPLEMENT.md'),'primary section SHA256',sha(out))
        m=load_checked();pages=retrieve(m);stats=read_totals();records=classify_all(m,pages,stats)
        score(m,pages,records,stats);assert sha(WFILE)==WT
        print('D125 post hoc diagnostics complete. Weights unchanged SHA256',sha(WFILE))
    with out.open('a',encoding='utf8') as f:f.write('\n'+buf.getvalue())
    print(buf.getvalue())
if __name__=='__main__':main()
