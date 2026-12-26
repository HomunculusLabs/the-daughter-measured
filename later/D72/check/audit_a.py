"""Registered H1/H2, exhaustive discovery, signs, and every atlas cell."""
import sys
sys.dont_write_bytecode=True
from engine import *
import csv
from collections import Counter

def glyph(k):return {'\n':'⏎',' ':'␠'}.get(m.vocab[k],m.vocab[k])
def extrema(M,k,high):
    js=t.argsort(M[k],descending=high)[:5].tolist()
    return ' '.join(f'{glyph(j)}:{M[k,j]:+.3f}' for j in js)
def statics():
    a,c=A[0],C[0]
    log('D34 signs 。~',f'A={a[dot,dot]:+.5f} B={c[dot,tilde]:+.5f} sum={a[dot,dot]+c[dot,tilde]:+.5f}', 'ranks',int(1+(a[dot]>a[dot,dot]).sum()),int(1+(c[dot]>c[dot,tilde]).sum()),'of 384')
    log('愛 B then A: 我 你',*[f'{M[ai,k]:+.4f}' for M in (c,a) for k in (i,you)])
    log('OV 的',extrema(L,de,True),f'raw pronoun contrast {L[i,you]-L[i,i]-L[you,you]+L[you,i]:+.5f}')

def atlas(x,d):
    rows=list(csv.DictReader((REF/'atlas.tsv').open(),delimiter='\t'));assert len(rows)==V
    count=t.bincount(x[:,1:].flatten(),minlength=V); problems=[];cells=0
    for k,row in enumerate(rows):
        exp=[str(k),glyph(k),str(int(count[k]))]+[f'{u[k,k]:.6f}' for u in (A[0],C[0],L)]
        exp+=[extrema(u,k,h) for u,h in [(A[0],True),(C[0],True),(L,True),(L,False)]]
        for key,val in zip(row.keys(),exp):
            if val!=row[key]:problems.append((k,key,val,row[key]))
            cells+=1
    for key in list(rows[0])[10:]:
        col=t.bincount(x[:,1:].flatten(),weights=d[key][:,1:].flatten(),minlength=V)/count.clamp(min=1)
        for k,row in enumerate(rows):
            val=f'{col[k]:.6f}' if count[k] else 'NA'
            if val!=row[key]:problems.append((k,key,val,row[key]))
            cells+=1
    log('atlas.tsv incl header names via DictReader:',len(rows),'rows',int((count>0).sum()),'observed',int(count.sum()),'query sites',cells,'cells checked, differences',len(problems),problems[:10])

def boot(y,n,idx):
    v=y[idx].sum(-1)/n[idx].sum(-1)
    return [float(y.sum()/n.sum())]+t.quantile(v,t.tensor([.025,.975])).tolist()

def doA(x):
    statics(); log('A pages unique',len(t.unique(x,dim=0)))
    # Semantic filters and pair counts, without the original pair-indexing scheme.
    freq=Counter((a,b) for row in x.tolist() for a,b in zip(row,row[1:])); elig=allowed.tolist()
    pairs=sorted(ab for ab,n in freq.items() if n>=100 and all(elig[z] for z in ab)); lookup=t.full((V,V),-1,dtype=t.long)
    for n,ab in enumerate(pairs):lookup[ab]=n
    log('A qualifying pairs count >=100',len(pairs),'elapsed',tm()); sums=t.zeros(len(pairs),V)
    Wmean=meanwrite(x); ds=defaultdict(list)
    # Next eligible word inside current page, wrapped, not a random vocabulary draw.
    ctrl=x.clone()
    for n,row in enumerate(x):
        idx,=t.where(words[row]); ctrl[n,idx]=row[t.cat([idx[1:],idx[:1]])]
    def push(key,val):ds[key].append(val.clone())
    for base in range(0,len(x),16):
        v=x[base:base+16]; r=first(v); z=read(v,r.x0); pw=ctrl[base:base+16]; N=v.size(1); pos=position(0,N).softmax(-1).expand(len(v),-1,-1)
        for label,att in [('stock',r.a[0]),('pos',pos),('noA',(r.qb[0]+position(0,N)).softmax(-1)),('noB',(r.qa[0]+position(0,N)).softmax(-1))]:
            push(label+'.self',att.diagonal(0,1,2));push(label+'.one',F.pad(att.diagonal(-1,1,2),(1,0)))
        push('stock.mark',((~words[v])[:,None,:]*r.a[0]).sum(-1));push('baseline',z.p[:,:,dot]);push('1repeat',at(z.p,v));push('young',r.exact);push('youngprompt',r.young&(r.op==0))
        def sig(tag,y,mass):
            push(tag+'.open',mass);push(tag+'.tilde',y.p[:,:,tilde]);push(tag+'.lf',y.p[:,:,lf])
        sig('stock',z,r.open_mass)
        def measure(label,pre):
            y=read(v,pre,z)
            if label in ['all','self','prev','far','pos']:push(label+'.tvw',tw(y,z))
            push(label+'.dper',y.p[:,:,dot]-z.p[:,:,dot]);push(label+'.drep',at(y.p,v)-at(z.p,v))
            if label in ['prev','self','h1self','all']:
                push(label+'.lg',(at(y.w,v)/at(z.w,v)).log());push(label+'.ctl',(at(y.w,pw)/at(z.w,pw)).log())
            if label=='all':
                push(label+'.tv',(y.p-z.p).abs().sum(-1)/2);sig(label,y,r.open_mass)
            if label=='prev':
                ids=lookup[r.prev,v]; chosen=(ids>=0)&(r.I!=0)
                sums.index_add_(0,ids[chosen],y.f[chosen]-z.f[chosen])
        measure('prev',r.x0-r.pp[0]);measure('self',r.x0-r.ss[0]);measure('h1prev',r.x0-r.pp[1]);measure('h1self',r.x0-r.ss[1]);measure('mean',r.x0-r.pp[0]+ds['stock.one'][-1][:,:,None]*Wmean)
        off=m.embed[v]+r.write[1];measure('all',off);measure('far',off+r.pp[0]+r.ss[0]);measure('pos',off+pos@Z[0][v]);sig('global',read(v,off),r.open_mass)
        for tag in ['eraseA','eraseB','cut']:
            inp,mass=op_edit(r,tag);sig(tag,read(v,inp,z),mass)
        inp=r.x0+r.open_mass[:,:,None]*(Z[0][dot]-Z[0][tilde]);sig('Vdot',read(v,inp,z),r.open_mass)
        if base in (0,48) or (base+16)%256==0:log('A complete through',base+16,'elapsed',tm())
    # Rank every allowed triple, not just one output per pair, then confirm that the stated runners-up really are next.
    alltrip=[]
    for (a,b),tot in zip(pairs,sums):
        vals=tot/freq[(a,b)]
        alltrip.extend((abs(d),a,b,c,d) for c,d in enumerate(vals.tolist()) if elig[c] and c not in (a,b))
    alltrip.sort(reverse=True);log('A full search eligible triples',len(alltrip))
    for _,a,b,c,s in alltrip[:6]:log('A',m.decode([a,b,c]),freq[a,b],f'{s*100:+.4f} pp')
    _,a,b,c,delta=alltrip[0];winner=[a,b,c,delta]
    log('D72-v frozen A winner',m.decode(winner[:3]),winner)
    Path('winner.json').write_text(json.dumps(winner))
    d={k:t.cat(v) for k,v in ds.items()}; atlas(x,d)
    w=words[x]; prev=x.roll(1,1); one=w&((prev==dot)|(prev==tilde)); third=w&w.roll(1,1)&w.roll(2,1)
    for name,mask in [('word',w),('internal ~',(x==tilde)&(t.arange(80)>0))]:
        avg=lambda k:float(d[k][mask].mean());se,pr=avg('stock.self'),avg('stock.one')
        log(name,int(mask.sum()),'mass',se,pr,1-se-pr,'position one',avg('pos.one'),*[f'{val*100:.2f}%' for val in (se,pr,1-se-pr,avg('pos.one'))]);log('TVw',*[f'{label} {avg(label+".tvw"):.7f}' for label in ('self','prev','far','all','pos')])
    g=t.Generator().manual_seed(72025); idx=t.randint(len(x),(1000,len(x)),generator=g)
    def ci(mask,values):return boot((mask*values).sum(1),mask.double().sum(1),idx)
    log('95% CI 1000 draws seed=72025 paired cluster, retaining empty poems')
    for name,mask in [('H1',one),('。',w&(prev==dot)),('~',w&(prev==tilde)),('third+',third)]:
        log(name,int(mask.sum()),f'stock={100*d["baseline"][mask].mean():.3f}% prev={100*(d["baseline"]+d["prev.dper"])[mask].mean():.3f}% Δpp (estimate lower upper)',fmt(ci(mask,d['prev.dper']*100)))
    p,s,rep,neg=[ci(one,d[key+'.dper']*100) for key in ('prev','self','mean','h1prev')];dif=ci(one,100*(d['prev.dper']-d['self.dper']))
    h1=p[0]>=3 and dif[0]>=2 and min(p[1],dif[1],rep[1])>0
    log('H1 prev - self',fmt(dif),'self',fmt(s),'replacement',fmt(rep),'h1prev',fmt(neg),'3/2 bars',h1)
    for label in ['prev','h1self','self']:
        u,v=d[label+'.lg'],d[label+'.ctl']; lift,ctl,net=ci(w,u),ci(w,v),ci(w,u-v)
        log('H2',label,'repeat',fmt(lift),'rotated',fmt(ctl),'net',fmt(net),'raw Δpp',fmt(ci(w,100*d[label+'.drep'])))
    h2=net[0]>=.25 and net[1]>0 and lift[0]>0;log('H2 0.25 bar',h2)
    # Sensitivity to using the actual next word (not a neutral random target) as H2 control.
    log('H2 rotated==input count',int(((x==ctrl)&w).sum()),'of',int(w.sum()),'words. H2 exact-repeat raw stock %',float(d['1repeat'][w].mean()*100))
    for name,mask in [('young 。~',d['young']),('first young',d['youngprompt']),('all 。',x==dot)]:
        log(name,int(mask.sum()),'attention, P(~), P(LF), changes vs stock, % or pp')
        for label in ('stock','eraseA','eraseB','Vdot','cut','all','global'):
            a,b,c=[float(d[label+'.'+sub][mask].mean())*100 for sub in ('open','tilde','lf')]
            if label=='stock':base,brk=b,c
            log(label,f'{a:.3f} {b:.3f} {c:.3f} {b-base:+.3f} {c-brk:+.3f}')
    log('D72-v A done H1 H2',h1,h2,'elapsed',tm(),'stock end',checkweights())
    Path('scoreA.json').write_text(json.dumps([h1,h2]))
if __name__=='__main__':doA(archive('A',2048))
