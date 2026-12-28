"""D185. dpy analyze.py for registered preflight and archival analyses.
No model jobs here; call dpy preflight.py first. For authorized later collection
only: --seal then --score. No command in this program launches a reader.
"""
import sys
sys.dont_write_bytecode=True
from design import *
from capacity import certify
from ballots import read_by_text, answers, power, controls, choices, fresh,match
from collections import Counter

LOCK='4047eb667c652896df5aa58ae4f44aa34cdacf68723944a1c41c369c2cdfc1d1'
PRE='a0a47e28d7f10d27dfb7c4140ed7c8e6f7b0f78a269f216fe62f73a63c31b1fb'
SEALED={'ash':'0cbbe171857092ed27b4b030ec1e55a396c07f3ba1793444f7b27ce97905506a','birch':'55ac0eb74dcc43008bbe5f37bb0c685e48e75fb82c641ad68c6e70d47c73f365','fern':'3803c4f0360cef188607879ebbf4b923675b4ede0456cc9389dc7ec537308c5a','larch':'2e04b2cdc5cbdd612e67f39e1b66f01a56adbb88825be3e1c74b81330bc5ddc8','reed':'9dfc9093bda2ab3199b0c7f427608b7272ca79c8f5996d230760eff3a5fbe909','willow':'f7ac90a264b2f1b22b7183fd66aefaa0f798e2d17dbc7e460e094f6ff085c18e'}
ARCH={'dual.sha256':'60b55a66f9ee9dc779a1794bb213e1b991976456e5e59e0a9462b9547f2683fb','sheets.sha256':'71f762e61a68d3617aeb94b460fb5d349e090e208c6e12c1303c8b6d627c6f92','items.tsv':'1ef62802a0149a4827580287b8cb9aa4218e2c02617b5175821d40b00224cb8b','dual-items.tsv':'a4ef924d5fe2653041f2e83e486e7c81ec37b19844d6308ce79083be340e29cf','dual-controls.tsv':'a5d8ff34476e0b96de278f0a282520dcba7305a5bc9fc1cf725121c62ad5f3f6'}
lines=[]
def log(*x):
    row=' '.join(str(v) for v in x);print(row,flush=True);lines.append(row)

def lockcheck():
    assert sha(W)==WSHA and sha('PREREG.md')==PR and sha(CARD)==CSHA
    assert sha('preflight.txt')==PRE and sha('frozen.sha256')==LOCK
    fs=verify_manifest('.','frozen.sha256');panel=json.loads(Path('panel.json').read_text());freq=json.loads(Path('frequencies.json').read_text())
    files=dict(sheets(panel));assert set(files)=={p for p in fs if S in p.parents}
    assert all(f.read_text()==data for f,data in files.items());read_by_text(S,FOLDERS,panel,False)
    return panel,freq

def records():
    for f,h in ARCH.items():assert sha(OLD/f)==h,f
    for f in ['dual.sha256','sheets.sha256']:verify_manifest(OLD,OLD/f)
    for d,h in SEALED.items():
        p=OLD/(d+'.lock');assert sha(p)==h
        assert verify_manifest(OLD,p)==set((OLD/d).glob('answers*.txt'))
    raw={}
    for arm,folders in OLD_FOLDERS.items():
        path=OLD/('panel.json' if arm=='main' else 'dual.json');assert sha(path) in Path('preflight.txt').read_text()
        panel=json.loads(path.read_text());got=read_by_text(OLD,folders,panel)
        ledger=table(OLD/'items.tsv') if arm=='main' else table(OLD/'dual-items.tsv')+table(OLD/'dual-controls.tsv')
        bytext={v['text']:v for v in ledger};assert len(bytext)==len(ledger)==len(got)
        for v in got:
            r=bytext[v['text']];assert r['codes']==v['codes'] and int(r['grade'])==v['grade'] and int(r['seed'])==v['seed']
            assert v['choice']==r.get('chosen',r.get('selected'))
            if v['g']!='-':assert v['roles']==r.get('role',r.get('roles'))
            assert [v[t] for t in 'ros']==[r[k] for k in (('role_serial','obj_serial','read_serial') if arm=='main' else 'ros')]
        log('D112',arm,'sealed role/menu/readability triples rejoined and verified',f'{len(got)}/{len(ledger)}',';',controls(got)[1]);raw[arm]=[v for v in got if v['arm']==arm]
    assert len({v['seed'] for a in raw.values() for v in a})==sum(map(len,raw.values()))
    return raw

def archive(freq):
    log('=== D112 separate historical diagnostic, not new readings; prior verifier',json.loads((PARENT/'20261227-burn-D112-v/VERDICT.json').read_text())['verdict'],'===')
    raw=records();data=[]
    for k,vs in raw.items():
        for v in vs:
            for g,r in zip(v['g'],v['roles'],strict=True):
                cl,=[x for x in [v['x'],v['y']] if g in x];sfx='E' if g+'兒' in cl else 'B'
                data.append(dict(old_arm=k,seed=v['seed'],g=g,suffix=sfx,role=r,clause=cl,personal=int(bool(ADDRESS.intersection(cl))),physical=int(bool(IMAGE[g].intersection(cl))),grade=v['grade'],menu=v['choice']))
    static('old-occurrences.tsv',tsv(data))
    log('Archived calibration excludes controls:',len(raw['main']),'single,',len(raw['dual']),'dual items,',len(data),'motif occurrences.')
    for sf in ['E','B','EB']:
        for g in list(F)+['all']:
            sub=[a for a in data if a['suffix'] in sf and g in (a['g'],'all')];c=Counter(a['role'] for a in sub)
            addr=sum(a['personal'] for a in sub if a['role']=='N');im=sum(a['physical'] for a in sub if a['role']=='P')
            log('D112',sf,g,'n',len(sub),'N P A O',*(c[r] for r in 'NPAO'),'address in N',f'{addr}/{c["N"]}','physical cue in P',f'{im}/{c["P"]}','N share',f'{c["N"]}/{len(sub)}')
    log('History, role totals by glyph suffix; zero is not impossibility; both archival samples enriched.')
    for role in ['N','P']:
        feature='personal' if role=='N' else 'physical'
        log('D112 local',role,'cue hits',sum(v[feature] for v in data if v['role']==role),'of',sum(v['role']==role for v in data),'and misses',sum(1-v[feature] for v in data if v['role']==role),'cue total',sum(v[feature] for v in data))
    for typ,vs in [('mixed',[v for v in raw['dual'] if v['roles'] in ('NP','PN')]),('two images',[v for v in raw['dual'] if v['roles']=='PP'])]:
        for label,group in [('all',vs),('ready',[v for v in vs if v['ready']]),('bare first',[v for v in vs if v['idx']==1]),('bare second',[v for v in vs if v['idx']==0]),('bare less frequent',[v for v in vs if freq[v['g'][1-v['idx']]]<freq[v['g'][v['idx']]]])]:
            n=len(group);bare=sum(v['side']==1-v['idx'] for v in group);suff=sum(v['side']==v['idx'] for v in group)
            log('D112 dual',typ,label,'bare wins',f'{bare}/{n}','suffix wins',f'{suff}/{n}','bare is physical',sum(v['roles'][1-v['idx']]=='P' for v in group),choices(group,freq))
    # Exercise the exact matching routine with the real prior single-glyph readings.
    # This validation has no D185 target responses: use N and P as the two sides.
    anchor=[dict(a,suffix='*',roles={'N':'NP','P':'PN'}.get(a['roles'],'-')) for a in raw['main']]
    p=match(anchor);maxgap=max(abs(a['lp']-b['lp']) for a,b in p)
    assert len(p)==39 and sum(a['g']=='玉' for a,b in p)==23 and f'{maxgap:.5f}'=='0.05667'
    log('Matching-code positive check only on D112 single roles: pairs',len(p),'jade',sum(a['g']=='玉' for a,b in p),'max gap',f'{maxgap:.5f}')
    return {(a['suffix'],a['g'],a['role']) for a in data}

def coverage(items,hist):
    log('=== D185 preflight: structural ceilings and conditional stress tests. No new reader votes. ===')
    certificates=certify(items);static('capacity.json',textjson(certificates))
    log('Certified instance counts (matching attains deletion/odd-components bound):',len(certificates))
    cap=Counter();modes=['free','local_N','local_NP']
    for z in certificates:cap[z['g'],z['suffix'],z['mode']]+=len(z['pairs'])
    for g in PAIRS:
        for sf in 'EB':
            if all((sf,c,r) in hist for c in g for r in 'NP'):cap[g,sf,'seen']=cap[g,sf,'free']
    def total(ss,gs,m):return sum(cap[g,s,m] for g in gs for s in ss)
    log('Columns: unconditional; roles previously observed for both glyphs at that suffix (seen); address marker local to N; address local to N AND physical cue local to P. Separate assumptions, not cumulatively nested.')
    for ss in ['E','B','EB']:
        for g in list(PAIRS)+['all'] if ss!='EB' else ['all']:
            vals=[total(ss,PAIRS if g=='all' else [g],k) for k in ['free','seen','local_N','local_NP']]
            log('Ceiling',ss,g,'free seen local_N local_NP',*vals)
        n=total(ss,PAIRS,'free');j=total(ss,[g for g in PAIRS if '玉' in g],'free')
        log('Ceiling',ss,'jade pairs',j,'moon/flower pairs',n-j,'out of',n,'threshold',NMIN)
        for mode in ['seen','local_N','local_NP']:
            v=total(ss,PAIRS,mode);log(ss,mode,'minimum pairs outside assumption needed for threshold',max(0,NMIN-v))
    log('If E limited to local_N and B unconstrained: attaining',NMIN,'would need at least',max(0,NMIN-total('E',PAIRS,'local_N')),'B pairs =',2*max(0,NMIN-total('E',PAIRS,'local_N')),'bare N readings.')
    log('Each complete reversal balances both N and P across clause order and gives each glyph each role. A fixed first, frequent or rare choice scores 0 full switches, one image per pair. Suffix cannot break a tie.')
    log('No role inference from this calculation. Conditional bounds apply only under their stated, fallible cue assumptions.')

def manifest_of(files):
    return ''.join(f'{sha(p)}  {p}\n' for p in files)

def handle(panel,freq,mode):
    files=answers(S,FOLDERS);present=[p for p in files if p.exists()];allans=set(S.glob('*/answers*.txt'));assert allans==set(present)
    complete=sum(all(p in present for p in files if p.parent==S/d) for d in FOLDERS.values())
    status=('D185 fresh complete reader packets',f'{complete}/{len(FOLDERS)}','answer pages',f'{len(present)}/{len(files)}')
    n=sum(v['arm']=='test' for v in panel)
    if mode=='initial':
        assert not present
        log(*status,'sealed target role+choice+grade triples',f'0/{n}')
        log('BLOCKED: D185 has no explicit grant to launch reader agents. No new labels, menu choices, quality grades, role reversals or switch rate observed. Not 0 reversals. No substitute reader or designed pairs.')
        return
    assert set(files)==set(present) and complete==3,'all answer pages required'
    manifest=manifest_of(files)
    if mode=='--seal':
        # D185-v: format and alignment only, not a join or a score.
        read_by_text(S,FOLDERS,panel,join=False)
        assert manifest_of(files)==manifest,'raw files changed during validation'
        static('fresh.lock',manifest)
        log(*status,'Locked fresh returns',sha('fresh.lock'));return
    assert mode=='--score' and Path('fresh.lock').read_text()==manifest
    joined=read_by_text(S,FOLDERS,panel)
    assert manifest_of(files)==manifest,'raw files changed during join'
    log(*status,'sealed target role+choice+grade triples',f'{n}/{n}')
    log('Sealed fresh returns',sha('fresh.lock'))
    fresh(joined,freq,log)

def main():
    mode='initial' if len(sys.argv)==1 else sys.argv[1];assert mode in ['initial','--seal','--score']
    panel,freq=lockcheck();items=[v for v in panel if v['arm']=='test']
    if mode!='--seal':
        log(Path('preflight.txt').read_text().rstrip());log('Preflight SHA256',PRE,'all packet files checked; text permutations and menus verified.')
        hist=archive(freq);coverage(items,hist)
        log('Primary: 30 pairs minimum, >=20 pp net over all pairs, exact two-sided conditional sign p<0.05. Illustration under independent pairs, one directional decision:')
        for n in [30,60]:log('n',n,'power .50/.10',f'{power(n,.50,.10):.6f}','false positive .30/.30',f'{power(n,.30,.30):.6f}')
        for f in ['old-occurrences.tsv','capacity.json','analyze.py','capacity.py','ballots.py']:log('SHA256',f,sha(f))
    handle(panel,freq,mode);assert sha(W)==WSHA;log('Weights final',sha(W))
    if mode!='--seal':static('output.txt' if mode=='initial' else 'fresh-output.txt','\n'.join(lines)+'\n')

if __name__=='__main__':main()
