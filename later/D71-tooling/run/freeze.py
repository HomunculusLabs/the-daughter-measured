"""D71 seal/verify: stdlib-only. No inference or generation. Does not rewrite sealed artifacts."""
import sys
sys.dont_write_bytecode=True
from admit import *

def audit():
    require(sha(W)==WSHA and sha(PROTOCOL)==PSHA,'pinned source')
    deps=obj(ROOT/'inputs.json'); require(all(sha(k)==v for k,v in deps.items()),'input changed')
    pre=(ROOT/'PREREG.md').read_bytes().split(b'\n## Deviations')[0]
    require(digest(pre)=='6310e8fbd73f0030bfeb99d8fd7bc68c634877d1c0e39f2fbeb859b6b80bb99d','prereg changed')
    print('PREREG original',digest(pre),'current',sha(ROOT/'PREREG.md'))
    v=obj(ROOT/'vocab.json'); require(v==obj(WD/'config.json')['vocab'] and len(set(v))==384,'vocab')
    lex=(ROOT/'WORDS.txt').read_text().split(); require(all(2<=len(w)<=4 and set(w)<=set(v) for w in lex),'lexicon')
    lookup=tsv(ROOT/'collocations.tsv'); require(len(lookup)==376 and all(x['choices'] and x['choices'].split()==[w for w in lex if x['head'] in w] for x in lookup),'collocation coverage')
    for arm in ('S','T'):
        tg=target(arm); require(list(tg)==v and sum(tg.values())==N and tg['~']==K and tg['＊']==1864,'target')
        want=schedule(arm); require(len(want)==13 and sum(want.values())==K,'themes')
        for x in tsv(ROOT/('twin_targets.tsv' if arm=='T' else 'census_targets.tsv')):
            c=v[int(x['id'])]; require(show(c)==x['sign'] and band(c,tg[c])==(int(x['low']),int(x['high'])),'band mismatch')
        print(arm,'tiers high mid rare',sum(t>=100 for t in tg.values()),sum(20<=t<100 for t in tg.values()),sum(t<20 for t in tg.values()),'unknown band',band('＊',tg['＊']))
    plan=tsv(ROOT/'batches.tsv'); require(len(plan)==280 and len(spec_files())==len(plan),'batch index')
    ids=set(); decks=defaultdict(list); assignment=defaultdict(Counter); seeds=defaultdict(set)
    for x in plan:
        path=ROOT/x['file']; require(sha(path)==x['sha256'],'batch SHA'); batch=lines(path); require(len(batch)==60,'batch size')
        require(x['first']==batch[0]['id'] and x['last']==batch[-1]['id'],'batch bounds')
        a=x['arm']; name=x['first'].split('-')[0]; require(a==name[0],'arm label'); decks[name[:2]].extend(batch)
        if x['phase']=='initial': assignment[a][x['engine']]+=len(batch)
        for i,t in enumerate(batch,1):
            require(t['id']==f'{name}-{i:02}' and t['id'] not in ids and t['seed'] not in seeds[a],'card identity'); ids.add(t['id']); seeds[a].add(t['seed'])
            require('text' not in t and 'plot' not in t and 'name' not in t,'content in plan')
            require(t['form'] in ['letter','stanza','prose-poem'] and 12<=t['length']<=80 and 0<=t['oov_hint']<=.15*t['length'] and type(t['refrain']) is bool,'card frame')
            op=t['opportunities']; require(len(set(op))==len(op)<=3 and set(op)<=set(v) and (a!='T' or not set(op)&set('貓幸')),'opportunities')
    for a in ('S','T'):
        require(assignment[a]==Counter({'astra':3600,'opus':1800,'neon':1800}),'assignment'); print('initial',a,dict(assignment[a]))
        for b in 'ABR':
            cards=decks[a+b]; n=len(cards); require(n==(1200 if b=='R' else 3600),'deck size')
            require(sum(r['refrain'] for r in cards)==n//5 and sum(r['length'] for r in cards)==round(n*N/K),'schedule mean')
            require(Counter(r['form'] for r in cards)==Counter({'stanza':n*3//10,'letter':n//2,'prose-poem':n//5}),'forms')
            cts=Counter(r['theme'] for r in cards); require(set(cts)==set(schedule(a)),'missing theme')
            if a+b=='SA': require(cts==Counter({q['theme']:int(q['astra_cards']) for q in tsv(ROOT/'themes.tsv')}),'requested schedule')
            print(a+b,n,'cards',sum(r['refrain'] for r in cards),'refrain, lengths',min(r['length'] for r in cards),max(r['length'] for r in cards),'family',cts['Names and family'],'max optional',max(len(r['opportunities']) for r in cards))
    require(all(s[k]==t[k] for b in 'ABR' for s,t in zip(decks['S'+b],decks['T'+b]) for k in ('length','form','seed','refrain')),'twin pairing')
    require(len(list((ROOT/'cards').glob('*.jsonl')))==60,'requested files')
    print('D71-tooling',ROOT.name,'cards/batch-01.jsonl .. cards/batch-60.jsonl','60 × 60 = 3600; all unique cards',len(ids),'collocations',len(lex),'covered Han',len(lookup))
    print('no writing: 0 approved items, 0 corpus passages, 0 fine-tunes; 20% repeated-element requests; no raw anchor prompts; at most 2 repairs')
    print('protocol §3.1 3.2 3.4 3.5 / D36 D66 / D58 D68 / 3 dreams + twin / blind 10 each / 4x floor 6756 per arm / target 57,330 tokens and 1,689 passages')
    print('D69 self-digest prefix markers fca8458d vs complete file 72052617; historical self-hash not verified')
    return plan,deps

def seal():
    require(Path.cwd()==ROOT and not (ROOT/'MANIFEST.sha256').exists(),'wrong directory or sealed')
    plan,deps=audit()
    require(obj('rehearsal.json')['result']=='PASS' and 'KNOWN ANSWER PASS' in Path('rehearsal.log').read_text(),'rehearsal missing')
    require(all(sha(ROOT/k)==h for k,h in obj('archive_check.json')['hashes'].items()),'archive receipt drift')
    files=['PREREG.md','STYLE.md','WRITERS.md','OPERATIONS.md','plan.py','calibrate.py','core.py','archive.py','test_archive.py','rehearsal.py','admit.py','pack.py','gates.py','freeze.py','collocations.tsv','WORDS.txt','vocab.json','rhyme.json','census_targets.tsv','twin_targets.tsv','themes.tsv','batches.tsv','thresholds.json','inputs.json','leave_one_out.json','archive_check.json','rehearsal.json','rehearsal.log','planning.log','calibration.log']
    files+=['probe.py','rehearsal-attempt1.log','diagnostic.log']
    files+=['ref/'+p.name for p in (ROOT/'ref').iterdir()]+[x['file'] for x in plan]+list(deps)
    require(len(files)==len(set(files)),'repeated manifest item')
    manifest=''.join(f'{sha(p)}  {p}\n' for p in sorted(files))
    with Path('MANIFEST.sha256').open('x',encoding='utf8') as f: f.write(manifest)
    print('FROZEN',date_tag(),'MANIFEST.sha256',check_manifest(),'files',len(files),'external',len(deps))
    print('stock final',sha(W))

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('mode',choices=['preflight','seal','verify']); args=p.parse_args()
    if args.mode=='preflight': audit()
    elif args.mode=='seal': seal()
    else:
        h=check_manifest(); audit(); print('VERIFIED',h,'weights unchanged',sha(W),'rehearsal PASS',obj(ROOT/'rehearsal.json')['count'])
if __name__=='__main__': main()
