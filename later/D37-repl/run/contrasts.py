"""Current-position replacements, keeping all preceding embeddings and copy IDs fixed."""
import sys
sys.dont_write_bytecode=True
from setup_d37 import *
from engine import Engine, rms
from measures import interval,is_han,write_rows,ci_low,ci_high


def site_eval(e,seq,sites,embs,baseline,identity):
    # Compute a single history bank per mini-batch; evaluate the whole panel
    # of alternative vectors against each of the same sites. sites = [poem,time].
    g=len(embs)
    ans=torch.empty(len(sites),g,dtype=F)
    worst=0.
    for start in range(0,len(sites),48):
        ix=sites[start:start+48]
        t=1+int(ix[:,1].max())
        ids=seq[ix[:,0],:t]
        bank={}
        original=e.read(ids,bank)
        ref=baseline[ix[:,0],ix[:,1]]
        orig=original[torch.arange(len(ix)),ix[:,1],e.moon]
        worst=max(worst,float((orig-ref).abs().max()))
        # Cache histories once for all hybrid/donor comparisons.
        chunk=ans[start:start+len(ix)].view(-1)
        for i in range(0,len(chunk),160):
            k=torch.arange(i,min(i+160,len(chunk)))
            rows=k//g
            chunk[i:i+len(k)]=e.changed(bank,ids,rows,ix[rows,1],embs[k%g])
        q=ans[start:start+len(ix),identity]
        worst=max(worst,float((q-ref).abs().max()))
    assert worst<1e-9 and torch.isfinite(ans).all(),worst
    return ans,worst


def ground_truth(seq,sites,embs,results):
    # Independent current-site check via a temporarily aliased ＊ (never on a
    # sampled page): this changes the copy id from 歲/年 to ＊, but neither
    # is 月, so P(月) must agree, including the pointer denominator.
    ref=stock()
    n=0; worst=0.
    for j in sorted(set([0,1,len(embs)//2,len(embs)-1])):
        ref.embed[1]=embs[j]
        for a in [0,len(sites)//2,len(sites)-1]:
            k,t=sites[a]
            x=seq[k,:t+1].clone()
            x[-1]=1
            p=ref.forward(x[None])[0,-1,ref.id['月']].exp()
            worst=max(worst,float((p-results[a,j]).abs()))
            n+=1
    assert worst<1e-9,worst
    return n,worst


def attribution(phase,m,seq,st,b,checker):
    log('\nCurrent-slot tests. All earlier tokens and copy identities stay put.')
    gen=torch.Generator().manual_seed(20261229)
    e=Engine(m)
    s,y=m.id['歲'],m.id['年']
    # Order: SS, SY, YS, YY, no current descriptor; descriptor first.
    ok=True
    for a,c in enumerate('歲年'):
        j=m.id[c]
        embs=torch.stack([e.d[s]+e.u[s],e.d[s]+e.u[y],e.d[y]+e.u[s],e.d[y]+e.u[y],e.u[j]])
        sites=(seq[:,:-1]==j).nonzero()
        if phase=='anchor':
            sites=sites[torch.randperm(len(sites),generator=gen)[:2000]]
        h=3*a
        v,err=site_eval(e,seq,sites,embs,st['intact']['moon'],h)
        checked,err2=ground_truth(seq,sites,embs,v)
        bypage=torch.zeros(SIZE,len(embs),dtype=F).index_add_(0,sites[:,0],v)
        n=sites[:,0].bincount(minlength=SIZE).double()
        rates=(b@bypage)/(b@n)[:,None]
        ss,sy,ys,yy=rates[:,:4].logit().T
        gap=ss-yy
        share=50*((ss-sy)+(ys-yy))/gap
        cut=100*(1-rates[:,4]/rates[:,h])
        log(c,'sites',len(sites),'current-slot identity max',f'{err:.2e}','stock substitution',checked,'max',f'{err2:.2e}')
        log('descriptor / learned input:',*[f'{nm} {100*r:.2f}%' for nm,r in zip(('歲/歲','歲/年','年/歲','年/年','none/'+c),rates[0])])
        log('After',c,'current-only loss',interval(cut,'.1f'),'| log odds gap',f'{gap[0]:.3f}','| learned share',interval(share,'.1f'),f'rounded {share[0]:.0f}%')
        ok &= bool(gap[0]>0 and share[0]>50 and (a or cut[0]>=40))
        if phase=='anchor':
            checker.want(c+' learned share',f'{share[0]:.0f}',('65','71')[a])
            if not a:checker.want('S5 current cut',f'{cut[0]:.1f}','57.2')
        write_rows(phase+'-swap-'+c+'.tsv',['seed','position','SS','SY','YS','YY','cut_current'],sites[:,0]+START[phase],sites[:,1],*v.T)
    return ok


def panel(m,seq,st):
    e=Engine(m)
    g=torch.Generator().manual_seed(17439998)
    s=m.id['歲']; target=e.moon
    sites=(seq[:,:-1]==s).nonzero()
    sample=sites[torch.randperm(len(sites),generator=g)[:256]]
    others=[i for i,c in enumerate(m.vocab) if is_han(c) and i!=s]
    vectors=e.d[others]
    assert (vectors.norm(dim=1)>0).all()
    panel=vectors/vectors.norm(dim=1,keepdim=True)*e.d[s].norm()
    err=(panel.norm(dim=1)-e.d[s].norm()).abs().max()
    assert err<1e-12
    embs=torch.cat((e.e[s,None],e.u[s,None],e.u[s]+panel))
    log('\nC: alternative descriptor directions, same projected length. Other Han donors',len(others),'length error',f'{err:.2e}')
    log('Sample: 17439998 RNG,',len(sample),'sites from',sample[:,0].unique().numel(),'poems. Han identity 歲 is not in donor set.')
    p=e.bare(embs)[:,target]
    scores,err=site_eval(e,seq,sample,embs,st['intact']['moon'],0)
    num,diff=ground_truth(seq,sample,embs,scores)
    log('Panel identity check max',f'{err:.3g}','stock substitution',num,'max',f'{diff:.3g}')
    q=scores.mean(0)
    names=['歲','noProjection']+[m.vocab[i] for i in others]
    vals=torch.cat([e.d[s,None],torch.zeros_like(e.d[s,None]),panel],0)
    write_rows('donors.tsv',['donor','projected_norm','sum_norm','bare','full'],names,vals.norm(dim=1),embs.norm(dim=1),p,q)
    write_rows('donor-sites.tsv',['seed','position',*names],START['fresh']+sample[:,0],sample[:,1],*scores.T)
    passed=True
    for tag,z in [('bare',p*100),('full',q*100)]:
        ds=z[2:]
        beat=int((ds<z[0]).sum())
        med=ds.quantile(.5)
        gap=z[0]-med
        log(tag,'identity',f'{z[0]:.3f}%','deleted',f'{z[1]:.3f}%','median donor',f'{med:.3f}%','advantage',f'{gap:+.3f} pp',
            'beats',f'{beat}/{len(others)}',f'({100*beat/len(others):.2f}%)','q95',f'{ds.quantile(.95):.3f}%')
        log('Leading donors:',*[f'{names[k+2]} {ds[k]:.3f}%' for k in ds.argsort(descending=True)[:8]])
        passed &= bool(beat/len(others)>=.95 and (tag!='full' or gap>=5))
    log('C finite donor panel vs 95% in both + 5 pp full:','PASS' if passed else 'FAIL')
    log('\nDiagnostic: bare 歲→月 with projection/learned input separated; output side and census always intact.')
    intact_rms=rms(e.e[s])
    for k,z in (('both',e.e[s]),('projection',e.d[s]),('learned',e.u[s]),('bias_only',torch.zeros_like(e.u[s]))):
        native=100*e.bare(z)[target]; held=100*e.bare(z,denom=intact_rms)[target]
        log(k,'RMS divisor',f'{rms(z).item():.6f}','own',f'{native:.3f}%','fixed divisor',f'{held:.3f}%','difference',f'{native-held:+.3f} pp')
    readout=e.bare(e.e)[:,target]
    at42=int((readout[others]>=.42).sum())
    ahead=int((readout[others]>readout[s]).sum())
    log('All real Han inputs:',len(others)+1,'歲 rank',f'{1+ahead}/{len(others)+1}','other inputs giving at least 42%:',f'{at42}/{len(others)}')
    log('Highest actual bare Han inputs:',*[f'{m.vocab[others[j]]} {100*readout[others[j]]:.2f}%' for j in readout[others].argsort(descending=True)[:6]])
    return passed
