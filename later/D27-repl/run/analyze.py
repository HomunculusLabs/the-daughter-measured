"""D27-repl. Run via dpy, in order: replay.py, analyze.py anchor, fresh.py, analyze.py fresh.
All old paper targets here are acceptance tests only. Computation comes from per-seed rows.
"""
import sys
sys.dont_write_bytecode=True
from support import *
from collect import collect, PERIOD_BANDS, PAIR_BANDS

DRAWS=2000
# Exact visible receipt strings in the primary D27 log (expectations, never data inputs).
TARGETS={
 'periodN':'69781 65981','loveN':'10453 11961','lateN':'6994 2205',
 'lateABCD':'11.2 31.0 21.4 31.9', 'effect':'-19.9','history':'+0.8','direct':'0.73',
 'observed_on_all_late_off_late':'23.7 11.1 32.3','directAll':'0.66','continuations':'75.5 95.3',
 'mixedN':'46553','mixed':'0.342 0.296','swapN':'1786','edits':'+29.7 -34.6 +69.6',
 'recover':'0.73 0.05','pairDirect':'0.86','pairRates':'17.96 17.67 23.13 22.53',
 'segment':'-0.10','stanza':'0.305 0.353'}

def bootstrap(s,seed):
    names=list(s)
    table=torch.stack([s[k].double() for k in names],1)
    assert table.shape[0]==M and torch.isfinite(table).all()
    draws=torch.randint(M,(DRAWS,M),generator=gen(seed))
    w=torch.zeros((DRAWS+1,M),dtype=DT)
    w[0]=1
    w[1:].scatter_add_(1,draws,torch.ones_like(draws,dtype=DT))
    assert (w.sum(1)==M).all()
    say('Poem-paired bootstrap whole seeds',DRAWS,'resamples; seed',seed,'percentile 95% marginal CIs; first column = pooled point estimate.')
    return dict(zip(names,(w@table).T))

def ci(x):
    assert torch.isfinite(x).all()
    return torch.quantile(x[1:],torch.tensor([.025,.975],dtype=DT)).tolist()

def fmt(x,spec='.4f'):
    l,r=ci(x)
    return f'{x[0]:{spec}} [{l:{spec}}, {r:{spec}}]'

def centers(*xs,f='.1f'):
    return ' '.join(format(float(x[0]),f) for x in xs)

def share(a,b,c,d): return ((b-a)+(d-c))/(2*(d-a))

def report(s,fresh):
    fields={}
    fields['periodN']=centers(s['onperiodn'],s['offperiodn'],f='.0f')
    fields['loveN']=centers(s['onloven'],s['offloven'],f='.0f')
    fields['lateN']=centers(s['onlaten'],s['offlaten'],f='.0f')
    say('prefix counts ON OFF: 。',fields['periodN'],'愛',fields['loveN'],'late 。',fields['lateN'])
    def rate(arm,band,k):
        return s[arm+band+str(k)]/s[arm+band+'n']
    def cells(band):
        return [rate(arm,band,k) for arm in ('on','off') for k in range(2)]
    def continuation(band): return 1-s[band+'matchmark']/s[band+'cand']
    say('\nH1 -- read ON/OFF after 。: A,B on ON histories; C,D on OFF histories. Raw copy share to ~ is pooled; earlier-follower share is prefix averaged.')
    say('Depth   n-on n-off  % A B C D   % observed-on observed-off   % earlier-followers-~ copy-mass-~   direct-share')
    for band in PERIOD_BANDS:
        v=cells(band)
        obs=[rate(arm,band,'obs') for arm in ('on','off')]
        mass=s[band+'mark']/s[band+'total']
        say(band,centers(s['on'+band+'n'],s['off'+band+'n'],f='.0f'),'|',centers(*(100*u for u in v),f='.3f'),'|',centers(*(100*u for u in obs),f='.3f'),'|',centers(100*(1-continuation(band)),100*mass,f='.3f'),'|',centers(share(*v),f='.4f'))
    a,b,c,d=cells('late'); loss=b-a; total=d-a
    direct=share(a,b,c,d)
    fields['lateABCD']=centers(*[100*u for u in (a,b,c,d)])
    fields['direct']=centers(direct,f='.2f')
    fields['effect']=centers(-100*loss,f='+.1f')
    fields['history']=centers(100*(d-b),f='+.1f')
    fields['directAll']=centers(share(*cells('all')),f='.2f')
    fields['observed_on_all_late_off_late']=centers(*[100*rate(arm,band,'obs') for arm,band in [('on','all'),('on','late'),('off','late')]])
    fields['continuations']=centers(100*continuation('all'),100*continuation('late'))
    say('Late A B C D (%)',fields['lateABCD'])
    for name,v in zip('ABCD',[a,b,c,d]): say('Late %',name,fmt(100*v,'.2f'))
    for tag,u in [('A-B ON effect',a-b),('C-D OFF-page effect',c-d),('D-B history with no pointer',d-b),('C-A history with pointer',c-a),('D-A total',total),('interaction (B-A)-(D-C)',loss-(d-c)),('early A-B',cells('early')[0]-cells('early')[1])]:
        say(tag,'pp',fmt(100*u,'+.2f'))
    say('Late routes ON',fmt(loss/total),'OFF',fmt((d-c)/total))
    say('Late direct',fmt(direct),'original precision',fmt(direct,'.2f'),'bar 2/3')
    say('All direct',fmt(share(*cells('all'))))
    for arm in ARMS:
        say('observed',arm,'all %',fmt(100*rate(arm,'all','obs'),'.2f'),'late %',fmt(100*rate(arm,'late','obs'),'.2f'),'first ~ in draws 1..40 %',fmt(100*s[arm+'first40']/s['one'],'.2f'))
    say('Raw pooled share of all copies to ~ %',fmt(100*s['everytilde']/s['everycopy'],'.2f'))
    say('Continuation among earlier 。 followers, all/late %',fields['continuations'])
    say('Same ON prefixes, ON minus OFF (pp) target ~ 。 你:')
    for label in ['period','love']:
        say('after',label,' | '.join(fmt(100*s['on'+label+str(k)]/s['on'+label+'n'],'+.2f') for k in range(3)))
    h1=ci(-loss)[1]<0 and total[0]>0 and direct[0]>=2/3
    say('H1',bool(h1))
    actual=s['score']/s['mixed']; pos=s['geom']/s['mixed']; contrast=actual-pos
    fields['mixedN']=centers(s['mixed'],f='.0f');fields['mixed']=centers(actual,pos,f='.3f')
    say('\nH2 -- prefixes with both kinds of candidate',fields['mixedN'])
    say('Within followers of 。: actual share of ~',fmt(actual),'distance-only',fmt(pos),'Δ',fmt(contrast,'+.4f'))
    h2=ci(contrast)[0]>0
    say('H2 stricter lower >0',h2,'original upper >=0',ci(contrast)[1]>=0)
    fields['swapN']=centers(s['sw_n'],f='.0f')
    sw=[s[k]/s['sw_n'] for k in ('tildeclose','newlineclose','newlineline','tildeline')]
    fields['edits']=centers(*[100*v for v in sw[:3]],f='+.1f')
    say('\nH3 -- paired prefix edits one per selected poem n',fields['swapN'])
    for tag,v in zip(['tilde -> close','newline -> close','newline -> line','tilde -> line','difference on line'],sw+[sw[2]-sw[3]]):
        say(tag,'ON-OFF pp',fmt(100*v,'+.2f'))
    edpass=all(ci(v)[0]>0 for v in [sw[0],-sw[1],sw[2],sw[2]-sw[3]])
    n=s['onlaten']; restores=[]
    for key in ('delete','heavy'):
        p=s[key]/n; recover=(p-a)/loss; restores.append(recover)
        say('Mask',key,'P(~) %',fmt(100*p,'.2f'),'recovered',fmt(recover),'raw gate',fmt(s[key+'budget']/n))
    fields['recover']=centers(*restores,f='.2f')
    say('Recovered difference',fmt(restores[0]-restores[1]),'deletion original precision',fmt(restores[0],'.2f'),'heavy',fmt(restores[1],'.2f'))
    delpass=restores[0][0]>=.5 and restores[0][0]>restores[1][0]
    h3=edpass and delpass
    say('swap pass',edpass,'deletion pass',bool(delpass),'H3',bool(h3))
    entry=[s[arm+'entry'+str(k)]/((K-1)*s['one']) for arm in ('on','off') for k in range(2)]
    exitp=[s[arm+'exit'+str(k)]/s[arm+'loven'] for arm in ('on','off') for k in range(2)]
    logs=[(u*v).log() for u,v in zip(entry,exitp)]
    pair_dir=share(*logs)
    fields['pairDirect']=centers(pair_dir,f='.2f')
    say('\nH4 -- entry P(愛), t 0..78; exit P(你) after an observed 愛 at t 1..79. Direct share uses sum of logs of pooled means.')
    for k,probs in [('entry',entry),('exit',exitp)]: say(k,'A B C D %',centers(*(100*p for p in probs),f='.2f'))
    say('Log pair total',fmt(logs[3]-logs[0]),'direct',fmt(pair_dir),'original precision',fmt(pair_dir,'.2f'))
    say('Log pair routes ON',fmt((logs[1]-logs[0])/(logs[3]-logs[0])),'OFF',fmt((logs[3]-logs[2])/(logs[3]-logs[0])))
    arms=['on','free','held','off']
    pairs=[1000*s[h+'hits']/(K*s['one']) for h in arms]
    perstamp=[s[h+'hits']/(s['one']+s[h+'tilde']) for h in arms]
    fields['pairRates']=centers(*pairs,f='.2f')
    fields['stanza']=centers(perstamp[0],perstamp[-1],f='.3f')
    for h,u,v in zip(arms,pairs,perstamp):
        say('observed',h,'愛你 per 1000',fmt(u,'.2f'),'per stanza incl starter',fmt(v,'.3f'),'new ~ per poem',fmt(s[h+'tilde']/s['one'],'.2f'))
    gain=pairs[3]-pairs[0]; via=((pairs[1]-pairs[0])+(pairs[3]-pairs[2]))/2
    seg=via/gain
    fields['segment']=centers(seg,f='.2f')
    say('Pair gain per 1000',fmt(gain,'+.2f'),'via ~ switch',fmt(via,'+.2f'),'share',fmt(seg,'+.4f'),'original precision',fmt(seg,'.2f'),'bar 1/3')
    say('愛你 per 1000 by distance from ~, closing slots included: ON FREE HELD OFF; OFF-ON')
    for low,high in PAIR_BANDS:
        vs=[1000*s[h+'starts'+str(low)]/s[h+'slots'+str(low)] for h in arms]
        say(f'{low}..{high}',centers(*vs,f='.2f'),fmt(vs[3]-vs[0],'+.2f'))
    h4=logs[3][0]>logs[0][0] and pair_dir[0]>=2/3 and gain[0]>0 and seg[0]<=1/3
    say('H4',bool(h4))
    tests=[bool(x) for x in [h1,h2,h3,h4]]
    assert set(fields)==set(TARGETS)
    if not fresh:
        failures=[]
        say('\nEXACT ANCHORS at original printed precision: recomputed | D27 reference')
        for k,expected in TARGETS.items():
            good=fields[k]==expected
            say(k,fields[k],'|',expected,'MATCH' if good else 'MISMATCH')
            if not good: failures.append(k)
        say('Anchor groups',f'{len(fields)-len(failures)}/{len(fields)}','H1-H4',tests)
        if failures:
            say('FAILED: exact anchor mismatches',failures)
            return 'FAILED'
        return 'ANCHOR PASS'
    say('\nCONTROL -- late ON pages: cyclically misalign the pointer predecessor score only. Prefix-weighted means; gate = raw copy probability.')
    means={k:s[k]/n for k in s if k.startswith('rot_')}
    for tag in ('stock','rotated','fixed','uniform'):
        say(tag,'P(~) %',fmt(100*means['rot_'+tag],'.2f'),'gate',fmt(means['rot_gate_'+tag]),'P(period follower | copy)',fmt(means['rot_match_'+tag]))
        if tag!='stock':
            recovery=(means['rot_'+tag]-a)/loss
            say(tag,'recovered share',fmt(recovery,'+.4f'),'P(~) change pp',fmt(100*(means['rot_'+tag]-a),'+.2f'),'majority',('excluded' if ci(recovery)[1]<.5 else 'present' if ci(recovery)[0]>.5 else 'unresolved'))
    lost=means['rot_match_stock']-means['rot_match_fixed']
    say('Sensitivity Δ actual-follower share',fmt(lost),'lower >0.30',ci(lost)[0]>.30)
    say('Rotated minus fixed P(~) pp',fmt(100*(means['rot_rotated']-means['rot_fixed']),'+.2f'))
    say('H1 H2 H3 H4',tests,'passed',f'{sum(tests)}/4')
    return 'REPLICATED' if all(tests) else ('PARTIALLY' if ci(a-b)[1]<0 else 'FAILED')

@torch.inference_mode()
def run(fresh):
    label='phase 2b fresh' if fresh else 'phase 1b anchor'
    m=start('D27-repl '+label)
    say('analyze.py',digest('analyze.py'),'collect.py',digest('collect.py'),'support.py',digest('support.py'))
    if fresh:
        assert 'FINAL ANCHOR PASS' in Path('anchor.log').read_text()
        say('rotate.py',digest('rotate.py'))
    logfile=Path('fresh.log' if fresh else 'replay.log').read_text()
    assert ('FRESH PASS' if fresh else 'REPLAY PASS') in logfile and REG in logfile
    prefix='new' if fresh else 'old'
    for arm in ARMS:
        file=f'{prefix}-{arm}.pt'
        assert f'saved {file} sha256 {digest(file)}' in logfile
    s=collect(m,prefix,fresh)
    archive(prefix+'-by-seed.pt',s)
    b=bootstrap(s,322792000 if fresh else 20261224)
    verdict=report(b,fresh)
    if fresh:
        seed=20261225
        Path('poem.txt').write_text(m.generate('~',80,temperature=TEMP,seed=seed)+'\n')
        say('Ritual poem.txt seed',seed,'sha256',digest('poem.txt'))
    assure(label+' END')
    say('FINAL',verdict)
    if verdict=='FAILED': sys.exit(2)

if __name__=='__main__':
    assert sys.argv[1:] in (['anchor'],['fresh'])
    run(sys.argv[1]=='fresh')
