"""Build numeric source ledger, chronology and final audit report. No execution of source programs."""
import sys,re,json
sys.dont_write_bytecode=True
from auditlib import *
from contextlib import redirect_stdout
from io import StringIO

reference={'brief.md':'1a025fb0bd1a9bd1f5b777ca0925ddbdcabc3abaebe038be3aa29611ec9bd454',
'index_line.txt':'c03ae924cb83983f22c7f5fbf0c0480f73ee292247b7c9bb42650272c969120a',
'output.txt':'5ca19527e79b6f84bfe84ea521b26d17c018da548aa56f3b2ab9681548b5ed1b',
'fresh.txt.gz':'48a27de6123d9a57c804cacef04f1bf690e46aea5e21bc0685f5b32d131a016a'}
# Only accept occurrences within the relevant output rows. Section names D15/H2, dates etc are retained.
sections={2:[1],4:[1],8:[1],12:[1,16,33,91],14:[30,31,32,33],15:[41,44,45],16:[22,24,25,26,54,56,58,61,65,70],17:[19,21,34],21:[17,88,91,92,116,117],23:[90,117,118,119,122,124,130,136,165],25:[137],29:[1,35,36,140,150,151],31:[148],33:[152,153,154,163],34:[148,160],35:[161,162]}
index={1:[1,24,33,88,117,124,152,153,154]}
body=(rep/'brief.md').read_text(); summary=(rep/'index_line.txt').read_text()
assert body.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ') and [s for s in body.splitlines() if s.startswith('## ')]==['## Verified','## What it means','## Open questions']
assert len(summary.splitlines())==1 and 'PARTIALLY' in body and 'PARTIALLY' in summary and 'VERDICT PARTIALLY' in log
worker_lines=log.splitlines()
pat=r'[+−]?\d+(?:,\d{3})*(?:\.\d+)?%?'

def ledger(name,text,locations):
    count=0; missing=[]
    for j,s in enumerate(text.splitlines(),1):
        nums=re.findall(pat,s)
        if not nums: continue
        count+=len(nums)
        lines=locations[j]
        for k in nums:
            if not any(k in worker_lines[i-1] for i in lines): missing.append((j,k))
        print(name,'line',j,'← output lines',','.join(map(str,lines)),':',' '.join(nums))
    print(name,'tokens',count,'including identifiers; missing',len(missing),missing)
    assert not missing
    return count

def chronology():
    for name,fixed in reference.items():
        print('reviewed',name,sha(rep/name)); assert sha(rep/name)==fixed
    paths=[rep/n for n in ['PREREG.md','sampler.py','measures.py','probe.py','analyze.py','poem.txt']]+[weight,weight.parent/'config.json',home/'daughter.py',ref/'corpus.txt',ref/'corpus-fresh.txt',ref/'pinyin.tsv']
    for path in paths:
        hits=log.count(sha(path)); print(path.name,sha(path),'in worker output',hits); assert hits>0
    assert log.count(sha(weight))==2 and log.count(sha(rep/'PREREG.md'))==3
    stamp=lambda n:(rep/n).stat().st_mtime_ns
    assert stamp('PREREG.md')<min(stamp(n) for n in ['sampler.py','measures.py','probe.py','analyze.py'])
    assert max(stamp(n) for n in ['sampler.py','measures.py','probe.py','analyze.py'])<stamp('fresh.txt.gz')<stamp('output.txt')<stamp('brief.md')
    for n in ['PREREG.md','sampler.py','measures.py','probe.py','analyze.py','fresh.txt.gz','output.txt','brief.md']:
        print(n,datetime.datetime.fromtimestamp(stamp(n)/1e9).astimezone().isoformat())
    print(worker_lines[1]); assert 'ANCHOR PASS' in log and 'GATE weights and PREREG unchanged' in log and 'Traceback' not in log
    print('Chronology and run hashes consistent; no history inferred beyond the receipts.')

def prior():
    original=(ref/'output.txt').read_text().splitlines()
    for i,values in {124:'0.998 4182',127:'0.672 4276',128:'0.647 16999',195:'6091 4291',198:'757 4291',200:'3168 400',201:'0.0189 0.0176 0.0246',203:'0.0616 0.0583',205:'FAIL',270:'147,456',304:'+0.039',313:'1.008',314:'3.941',370:'12672 0.0289 0.0205 0.0241',374:'8332 -0.0006 -0.0028 0.0019',378:'831 478',386:'0.470',387:'0.475',401:'6.2% 5.8%',402:'6.6% 5.9% 5.7% 5.4%',403:'17.6% 4.1%',405:'1,245 383',412:'2.384 +1.012 +0.485'}.items():
        assert all(v in original[i-1] for v in values.split()); print('D15 output',i,'confirmed',values)

def report():
    print('Independent D15-repl-v: review D15-repl, not a second D15 decision. Audit uses recorded pages; all probes and statistics use new code.')
    gate('receipts')
    chronology(); prior()
    print('\nNUMERIC LEDGER: source code read along with these grouped references; ranges split at punctuation.')
    count=ledger('brief.md',body,sections)+ledger('index_line.txt',summary,index)
    print('all source numeric occurrences accounted for:',count)
    print('\nEVIDENCE: relevant worker output by line (quoted, not verifier measurements)')
    for i in sorted({i for group in list(sections.values())+list(index.values()) for i in group}|{27,37,46,47,62,78,87,89,146,147,149,158,159,164,166,167,168,169}): print('W'+str(i),worker_lines[i-1])
    for filename in ['seeds.txt','statistics.txt','roundoff.txt','causal.txt']:
        data=(root/filename).read_text(); assert 'post ' in data and data.count(startsha)==2
        print('\nVERIFIER',filename); print(data)
        if filename=='seeds.txt': assert data.count('poems with any mismatch 0 []')==3 and 'ritual poem seed 20261225 identical' in data
        if filename=='statistics.txt': assert data.count(' CHECK')==3 and 'fresh 400-poem H2 passes 12/24; first=True MATCH' in data
        if filename=='causal.txt': assert 'causal receipt mismatches []' in data and data.count(' CHECK')==0
        if filename=='roundoff.txt': assert 'All tag-only CHECK rows accounted' in data
    new=read_corpus('new')
    repeated=[(s,n) for s,n in Counter(new).items() if n>1]
    print('Duplicate check: repeated texts',len(repeated),'each from distinct seeds; duplicate counts',[(len(s),n) for s,n in repeated])
    assert repeated==[('~'+'一'*80,2)] and all(new[i-151225001]==repeated[0][0] for i in [151226596,151234321])
    print('The two all-一 draws give 0 complete lines, 0 pairs and 0 probe pages; these are valid stock draws, not a seed reuse. Both reproduced with stock generate().')
    print('Verifier process notes:',(root/'REVIEW_LOG.md').read_text())
    print('Source audit: D15 H1/H2 and U2 match D15-repl conventions. Original D15 shuffles use gen(100+salt); in the independent repeat, ties on actual positives are counted half. The fresh pooled H2 passes, so the replication verdict must be PARTIALLY, not REPLICATED. The block intervals test a small excess over global marginal chance; that does not establish active end rhyme. Single-position interventions hold word id and history fixed. The final vs penultimate comparison is one Han earlier, not necessarily one model token or distance matched. The exchange/plant rates validate sensitivity of this readout, not the model’s reason for choosing an ending.')
    print('No changes to the D15-repl run. Review scope: D15-repl brief + index; no new independent corpus is claimed.')
    for p in ['PREREG.md','auditlib.py','causal.py','statistics_check.py','verify_draws.py','roundoff.py','receipts.py']:
        print('verifier',p,sha(root/p))
    gate('end')

buf=StringIO()
try:
    with redirect_stdout(buf): report()
except Exception:
    print(buf.getvalue()[-2000:]); raise
(root/'output.txt').write_text(buf.getvalue())
for line in buf.getvalue().splitlines():
    if 'tokens ' in line or 'numeric occurrences' in line or 'Source audit:' in line or 'unchanged' in line: print(line)
print('audit complete',sha(root/'output.txt'))
