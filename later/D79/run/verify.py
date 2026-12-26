"""D79 receipt checks, stdlib only. No model import. Run via dpy verify.py.
Independently enumerate 聽 with plain strings, recompute signed contrasts and shares
from event records, check hashes, gates, ranks and all numbers in filed artifacts.
"""
from contextlib import redirect_stdout
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
run = Path(__file__).resolve().parent
log = (run/'output.txt').read_text(encoding='utf8')

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def need(cond, name):
    if not cond:
        raise AssertionError(name)

def close(a, b):
    return abs(a-b) < 1e-11

def mean(rows, n):
    return math.fsum(float(r[n]) for r in rows)/len(rows)

def check_corpus(which, n, start, fn):
    path = run.parent/'20261224-wave4-D26'/fn
    events = run/f'{which}-events.tsv.gz'
    need(sha(path) in log and sha(events) in log, 'hash mismatch: '+which)
    with gzip.open(path,'rt',encoding='utf8') as f:
        pages = [json.loads(line) for line in f]
    with gzip.open(events,'rt',encoding='utf8') as f:
        rows = list(csv.DictReader(f,delimiter='\t'))
    expected = [(start+i, i, t, str('聽' not in s[:t]), int(s[t+1]=='見')) for i,s in enumerate(pages) for t,c in enumerate(s[:-1]) if c=='聽']
    found = [(int(r['seed']), int(r['pid']), int(r['t']), r['first'], int(float(r['wrote']))) for r in rows]
    need(len(pages)==n and expected==found, 'events, histories, seeds or next character: '+which)
    text = log.split('=== '+which+' |')[1].split('=== warm |')[0]
    need(f'eligible 聽={len(rows)} across {len(set(row[0] for row in expected))} poems, observed 聽見={sum(row[-1] for row in expected)}' in text, 'event count')
    for row in rows:
        p = {k:float(v) for k,v in row.items() if k!='first'}
        need(all(0<=p[col]<=1 for col in ['C','D','off64','D_with_C64','C_with_D64']), 'probability')
        pairs = [('T', p['C']-p['D']),('U',p['C']-p['off64']),('R',p['D_with_C64']-p['D']),('K',p['C']-p['C_with_D64']),
                 ('H',(p['R']+p['K'])/2),('bypass',p['T']-p['H']),('a64diff',p['a64C']-p['a64D'])]
        if which=='main':
            pairs += [('T',p['phi_residual']+p['phi_attention']+p['phi_MLP']), ('K', p['K_heads_split']+p['K_direct_split']),
                      ('pre_direct',p['pre_RMS']+p['pre_projection']),('H',p['H_prev_keys']+p['H_now'])]
            pairs.extend(('H_'+nm, (p['R_'+nm]+p['K_'+nm])/2) for nm in ('51','117','trio','all','half','now'))
        need(all(close(p[k],v) for k,v in pairs),'identity: '+str(row['seed']))
    count = 0
    for k in rows[0]:
        match = re.search(rf'^{re.escape(k)} +([+-]?\d+\.\d+) \[[^\]]*\](?: +share % ([+-]?\d+\.\d+))?',text,re.M)
        if match is None:
            need(k in ('pid','seed','t','first','wrote'), 'missing column '+k)
            continue
        val = mean(rows,k)
        need(f'{val:.6f}' == match[1].lstrip('+'), 'printed mean '+k)
        if match[2] is not None:
            denom = mean(rows, 'T_half' if k.endswith('_half') else 'T')
            need(f'{100*val/denom:+.3f}'==match[2], 'printed share '+k)
        count += 1
    for stratum, truth in (('first','True'),('later','False')):
        piece = [r for r in rows if r['first']==truth]
        for k in ['C','T','U','R','K','H']:
            mt = re.search(rf'^{stratum}_{k} +([+-]?\d+\.\d+) \[',text,re.M)
            need(mt and mt[1].lstrip('+')==f'{mean(piece,k):.6f}',stratum+' '+k)
            count += 1
    print(which, 'PASS:', len(expected), 'positions, chronological coverage, identities,',count,'means and their reported shares')

def check_verdict():
    main = log.split('=== main |')[1].split('=== warm |')[0]
    def bounds(label):
        line = next(x for x in main.splitlines() if x.startswith(label+' '))
        return tuple(float(x) for x in line.split('[')[1].split(']')[0].split(', '))
    a,b = bounds('T'),bounds('U')
    dr,dk = bounds('R - 0.10 T'),bounds('K - 0.10 T')
    if a[0]>.020 and b[0]>.020 and dr[0]>0 and dk[0]>0:
        result = 'SUPPORTED'
    elif a[1]<.020 or b[1]<.020 or (a[0]>.020 and dr[1]<0 and dk[1]<0):
        result = 'REFUTED'
    else:
        result = 'PARTIALLY / UNRESOLVED'
    r,k = bounds('R'),bounds('K')
    d = 'positive relay' if r[0]>0 and k[0]>0 else 'opposition' if r[1]<0 and k[1]<0 else 'sign unresolved'
    need(f'D79 material two-step circuit: {result} | direction: {d}' in main, 'verdict')
    print('Registered decisions from printed interval endpoints PASS:', result,d)

def check_ranks():
    rows = [s.split() for s in log.splitlines() if re.match(r'^n\d+ +[+-]0\.\d+ +[+-]0\.',s)]
    need(len(rows)==128 and {r[0] for r in rows}=={f'n{i}' for i in range(128)}, 'receiver coverage')
    focal = next(r for r in rows if r[0]=='n64')
    rank = 1+sum(float(r[3])>float(focal[3]) for r in rows)
    arank = 1+sum(abs(float(r[3]))>abs(float(focal[3])) for r in rows)
    need(focal[4:6]==[f'{rank}/128',f'{arank}/128'], 'focal ranks')
    print('Receiver coverage and n64 ranks PASS')

def check_tokens():
    brief = (run/'brief.md').read_text(encoding='utf8')
    index = (run/'index_line.txt').read_text(encoding='utf8')
    need(len(index.splitlines())==1 and 'D79' in index,'one index line')
    need(brief.startswith('---\n') and 'tags: [daughter-eim1, brief, runner-astra]' in brief.split('---\n')[1], 'tags')
    for s in ['# D79','## Verified','## What it means','## Open questions']:
        need(s in brief, 'section '+s)
    def misses(s):
        tokens = re.findall(r'(?:D|n|L)\d+|[+\-]?\d+(?:\.\d+)?(?:e[+\-]?\d+)?',s)
        bad = {t for t in tokens if not re.search(r'(?<![\d])'+re.escape(t)+r'(?![\d])',log)}
        return len(tokens),bad
    proposal = (run/'followups.json').read_text(encoding='utf8')
    parsed = json.loads(proposal)
    need(isinstance(parsed,list) and 0<len(parsed)<=2 and all(set(p)=={'title','goal'} and all(isinstance(t,str) and t.strip() for t in p.values()) for p in parsed), 'followup schema')
    for fn,txt in [('brief',brief),('index',index),('followup',proposal)]:
        n,bad = misses(txt)
        need(not bad,fn+' numbers: '+str(sorted(bad)))
        print(fn, 'PASS:', n, 'numeric tokens including IDs')
    need(len(misses('n999 +0.0123456789 -999.8765432 D999')[1])==4, 'audit power control')
    print('Planted errors in test string caught: 4/4')

def main():
    for x in ('analyze.py','PREREG.md','poem.txt'):
        need(sha(run/x) in log, 'source hash: '+x)
    model = Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'
    need(log.count(sha(model))==2, 'stock hash')
    need('GATES: anchor and reader PASS' in log and 'GATE FAILED' not in log and 'CHECKS ALL PASS | D79 COMPLETE' in log, 'gates')
    print('Source, ritual and live model SHA / recorded gates PASS')
    check_corpus('main',20000,26000001,'corpus.jsonl.gz')
    check_corpus('warm',10000,26100001,'corpus-t1.jsonl.gz')
    check_verdict()
    check_ranks()
    check_tokens()
    print('D79 verification ALL PASS')

if __name__ == '__main__':
    with (run/'verify.txt').open('w', encoding='utf8') as report, redirect_stdout(report):
        main()
    print('D79 verification ALL PASS, see verify.txt')
