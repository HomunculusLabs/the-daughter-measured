"""D171. Run dispatcher/dpy analyze.py here.
Generates stock sample if absent; otherwise uses the hash-checked generate.py stage.
See PREREG.md. Input eligibility numbers are independent of the interventions.
"""
import sys
sys.dont_write_bytecode=True
import csv, gzip, json, time, traceback
from pathlib import Path
from generate import load_model, gate, sha, generate, S,N,T,C,CUES,U,TEMP,HERE

def log(*args): print(*args,file=out,flush=True)

def verify_input():
    path=Path('generation.txt')
    if not path.exists():
        with path.open('w',encoding='utf8') as g:
            generate(lambda *args:print(*args,file=g,flush=True))
    transcript=path.read_text(encoding='utf8')
    log(transcript.rstrip())
    assert transcript.endswith('GEN_COMPLETE PASS\n') and 'GEN_POST generate.py sha256 '+sha('generate.py') in transcript
    for p in ['poems.jsonl.gz','eligibility.tsv.gz','poem.txt']:
        assert f'ARCHIVE {p} sha256 {sha(p)}' in transcript
    log('sampling receipt sha256',sha(path))

def header(when):
    gate(when,log)
    for f in ['analyze.py','intervene.py','report.py']: log(when,f,'sha256',sha(f))

class Data:
    def __init__(self,m):
        self.m=m
        pages=[]
        with gzip.open('poems.jsonl.gz','rt',encoding='utf8') as pf:
            for i,line in enumerate(pf):
                row=json.loads(line); assert row['seed']==S+i
                pages.append(m.encode(row['text']))
        self.pages=t.tensor(pages); assert self.pages.shape==(N,T+1) and not (self.pages==1).any()
        assert (self.pages[:,0]==m.id['~']).all()
        eligibility=[]
        with gzip.open('eligibility.tsv.gz','rt',encoding='utf8') as ef:
            read=csv.reader(ef,delimiter='\t'); assert next(read)==['seed','pos','cue','act','VZ','VJ','MZ','MJ']
            for seed,pos,cue,*data in read:
                eligibility.append([int(seed)-S,int(pos),CUES.index(cue),*map(float,data)])
        arr=t.tensor(eligibility,dtype=t.float64)
        self.pid,self.k,self.c=arr[:,:3].long().T
        self.a=arr[:,3]; self.p=arr[:,4:].reshape(-1,2,2)
        idx=(self.pages[:,:T,None]==t.tensor(m.encode(CUES))).nonzero()
        assert t.equal(idx,arr[:,:3].long()) and (self.p>0).all() and t.isfinite(arr).all()
        self.high=(self.a>C).nonzero().flatten()
        self.features=t.cat([self.p[:,:,0].log()-self.p[:,:,1].log(),self.p.sum(2).log()],1)
        self.first=[]; self.match=[]; self.triples=[]
        log('natural events',len(arr),'positive doses',len(self.high),'ties',int((self.a==C).sum()))
        for u,cue in enumerate(CUES):
            hi=self.high[self.c[self.high]==u]
            seen=set(); first=[]; unique=set()
            for j in hi.tolist():
                pid=int(self.pid[j]); pos=int(self.k[j]); unique.add(tuple(pages[pid][:pos]))
                if pid not in seen: seen.add(pid); first.append(j)
            self.first.append(first)
            n=int((self.c==u).sum()); high=int(((self.a>=C)&(self.c==u)).sum())
            assert f"('{cue}', {n}, {high})" in Path('generation.txt').read_text()
            log(f'SUPPORT {cue} all={n} high={high} positive={len(hi)} poems={len(first)} uniquePreCue={len(unique)} pass64={len(first)>=64}')
        self.make_pairs()
        self.make_triples()
    def make_pairs(self):
        cal=t.tensor([.20,.20,.70,.70],dtype=t.float64)
        log('Matching nearest nonfiring poem within cue; pre-edit log Z:J caliper 0.20, log B caliper 0.70 on V and M. First high, distinct poems.')
        with open('matches.tsv','w',encoding='utf8') as f:
            print('cue','hiIndex','loIndex','hiSeed','hiPos','loSeed','loPos','aHigh','aLow','excess','localOK','dLV','dLM','dlogBV','dlogBM',sep='\t',file=f)
            for u,cue in enumerate(CUES):
                used=t.zeros(N,dtype=t.bool); used[self.pid[(self.c==u)&(self.a>=C)]]=True
                avail=((self.c==u)&(self.a<C)&~used[self.pid]).nonzero().flatten()
                low=self.features[avail]; seeds=self.pid[avail]; selected=[]
                for i in self.first[u]:
                    if not len(avail): break
                    d=(low-self.features[i])/cal
                    dist=d.square().sum(1); dist[(d.abs()>1).any(1)|used[seeds]]=t.inf
                    ix=int(dist.argmin())
                    if not dist[ix].isfinite(): continue
                    j=int(avail[ix]); pj=int(self.pid[j]); pi=int(self.pid[i]); assert pi!=pj and not used[pj]
                    used[pj]=True; selected.append((i,j)); dz=float(self.a[i])-C
                    print(cue,i,j,S+pi,int(self.k[i]),S+pj,int(self.k[j]),float(self.a[i]),float(self.a[j]),dz,int(float(self.a[j])>=dz),*(self.features[i]-self.features[j]).tolist(),sep='\t',file=f)
                self.match.append(selected)
                log(f'MATCH {cue} candidates={len(avail)} candidatePoems={seeds.unique().numel()} paired={len(selected)}/{len(self.first[u])} minPairs=40')
                if selected:
                    a,b=t.tensor(selected).T
                    assert self.pid[t.cat((a,b))].unique().numel()==2*len(a)
                    diff=self.features[a]-self.features[b]; assert (diff.abs()<=cal).all()
                    log(f'MATCH {cue} meanAct={self.a[a].mean():.7f} vs {self.a[b].mean():.7f} meanDose={self.a[a].mean()-C:.7f} localSupport={int((self.a[b]>=self.a[a]-C).sum())} uniqueLowerPrefixes={len(set(tuple(self.pages[self.pid[i],:self.k[i]].tolist()) for i in b.tolist()))}')
                    for j,feat in enumerate(['LV','LM','logBV','logBM']):
                        log(f'BALANCE {cue} {feat} high={self.features[a,j].mean():.7f} lower={self.features[b,j].mean():.7f} signed={diff[:,j].mean():.7f} meanAbs={diff[:,j].abs().mean():.7f} maxAbs={diff[:,j].abs().max():.7f}')
        log('matches.tsv sha256',sha('matches.tsv'))
    def make_triples(self):
        # Assign to rarest source first. Do not allow the same poem in another cell.
        order=sorted(range(3),key=lambda u:len(self.first[u])); used=set(); cols=[[],[],[]]
        n=min(map(len,self.first))
        for u in order:
            for i in self.first[u]:
                if len(cols[u])>=n: break
                p=int(self.pid[i])
                if p in used: continue
                cols[u].append(i); used.add(p)
            n=len(cols[u])
        self.triples=list(zip(*(col[:n] for col in cols),strict=True))
        assert len({int(self.pid[i]) for row in self.triples for i in row})==n*3
        log(f'TRIPLES disjoint={n} source poems={n*3} rare-first={"".join(CUES[i] for i in order)} minTriples=40')
    def plan(self):
        # mode 0 own dose on 3 cues; 1 triple; 2 matched clamp; 3 local reduction.
        jobs=[(0,i,u,i,-1) for i in self.high.tolist() for u in range(3)]
        for g,tr in enumerate(self.triples):
            jobs.extend((1,i,u,j,g) for i in tr for u in range(3) for j in tr)
        for pairs in self.match:
            for i,j in pairs:
                u=int(self.c[j]); jobs.append((2,j,u,i,-1))
                if self.a[j]>=self.a[i]-C: jobs.append((3,j,u,i,-1))
        jobs=t.tensor(jobs,dtype=t.long)
        log('evaluation pairs stock or synthetic high vs reduced',len(jobs),'modes 0=own dose all endings, 1=triple, 2=lower clamp, 3=lower local',t.bincount(jobs[:,0],minlength=4).tolist())
        return jobs

def archive(d,jobs,results):
    from intervene import METRICS, MECH, ARMS, CONTROL
    names=['mode','triple','histIndex','histSeed','pos','origCue','endCue','endAct','doseIndex','doseSeed','doseCue','d','nDonors']
    names.extend(a+'_'+s for a in ARMS for s in METRICS)
    names.extend(MECH)
    names.extend(a+'_'+p+'_'+s for a in ARMS[:2] for p in ['donor','beat'] for s in CONTROL)
    path='effects.tsv.gz'
    with gzip.open(path,'wt',encoding='utf8',compresslevel=2) as f:
        print(*names,sep='\t',file=f)
        for i,(mode,h,u,j,g) in enumerate(jobs.tolist()):
            row=[mode,g,h,S+int(d.pid[h]),int(d.k[h]),CUES[int(d.c[h])],CUES[u],float(results['a'][i]),j,S+int(d.pid[j]),CUES[int(d.c[j])],float(d.a[j])-C,int(results['nd'][i])]
            row.extend(results['values'][i].flatten().tolist()); row.extend(results['mech'][i].tolist())
            row.extend(results['donor'][i].flatten().tolist() if results['nd'][i] else ['NA']*12)
            assert len(row)==len(names); print(*row,sep='\t',file=f)
    log('ARCHIVE',path,'sha256',sha(path),'rows',len(jobs),'Indices zero-based eligibility data rows. NA=no eligible donors or control not applicable.')

def main():
    global t
    start=time.monotonic()
    header('PRE'); verify_input(); m,t=load_model(log)
    from intervene import Lab
    from report import summarize
    with t.inference_mode():
        d=Data(m); jobs=d.plan(); lab=Lab(m,log)
        print('eligibility and matching complete',flush=True)
        results=lab.run(d,jobs)
        archive(d,jobs,results)
        summarize(d,jobs,results,lab,log)
    header('POST')
    log('D171 COMPLETE PASS gates, weights and preregistration unchanged. Analysis seconds %.2f'%(time.monotonic()-start))
    print('D171 output.txt complete',flush=True)

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8') as out:
        try: main()
        except Exception:
            log('STOPPED',traceback.format_exc()); raise
