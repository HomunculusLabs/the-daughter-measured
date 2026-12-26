"""D89-v. Line-specific numeric citations and final receipt assembler, via dpy."""
import sys
sys.dont_write_bytecode=True
import re,os,datetime
from pathlib import Path
from screen import orig,ref,digest,weight,source

anchors={
 2:([1],'frontmatter model ID: D89 task'),
 4:([1,196,197,230],'title: primary shortlist, analyze.py:494-506'),
 8:([14,196,197,230,250,252,254,256,339,340,343], 'registered screen + recheck and length-specific diagnostic; supplement.py:44-47, recheck.py:98-104'),
 12:([196,282],'first raw, A/D, mu3, lift3, adj3, geom; analyze.py:168-206,345-377, supplement.py:65-68'),
 13:([197,281],'second raw, A/D, mu3, lift3, adj3, geom; analyze.py:168-206,345-377, supplement.py:65-68'),
 15:([11,12,13,14,15,98,99],'archive, prompts, spot checks, split, lengths, support; analyze.py:95-132,444-469'),
 17:([14,15,158,159,199,200],'order, thresholds, family, plant, shuffle; analyze.py:134-206,290-326,469-480,492,501'),
 19:([14,106,164,196,197,230,261,264,281,282,342,345],'funnel, tail criterion and order-4; analyze.py:46-49,345-377,469-480,494-498, recheck.py:104'),
 21:([327,338,339,340,341,342,343,344,345],'second cohort, correction family, both conditional tests; RECHECK.md and recheck.py:85-104'),
 25:([351,355,359,363,367],'literal preceding tokens/edge effect; recheck.py:33-44,107-113, candidate_contexts.tsv'),
 27:([372,373,374],'opportunities, sample, expected tail wins and ratios; recheck.py:46-71,115-117'),
 29:([213,214,223,224,225,227,228,229,276,315],'paired controls, common phrase, overlap/U176; analyze.py:328-343,379-420, supplement.py:60-64,70-97'),
 33:([197],'open question, substrings'),
 35:([1,198,232,371,375,376,377],'run and integrity'),
}
index={1:([1,12,14,196,197,230,250,252,254,256,338,339,340,343],'see brief L8,12,13,15,19,21')}
nums=r'\d+(?:\.\d+)?(?:e[+-]?\d+)?'
words=r'[\u3400-\u9fff。？！⏎␣，~]{2,}'

def check():
    out=orig.splitlines(); assert len(out)==377 and orig.endswith((ref/'recheck.txt').read_text())
    assert orig.rstrip().endswith('RECHECK COMPLETE; ALL GATES PASS')
    assert digest('PREREG.md')=='609d8b62af949e5be385210d08ac860e71e37f04d9034421c9f8ef5390aabf91'
    log=['D89-v original receipt audit: run 20261225-burn-D89 vs 20261225-burn-D89-v.']
    for name in ['PREREG.md','analyze.py','SUPPLEMENT.md','supplement.py','RECHECK.md','recheck.py','spans.tsv','candidate_contexts.tsv','recheck.txt','output.txt','brief.md','index_line.txt','poem.txt']:
        p=ref/name;h=digest(p); t=p.stat()
        log.append(f'{name} modified {datetime.datetime.fromtimestamp(t.st_mtime).astimezone().isoformat()} sha256={h}')
        if name not in ('recheck.txt','output.txt','brief.md','index_line.txt','poem.txt'):assert h in orig
    assert digest(weight)== '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90' and digest(weight) in orig and digest(source) in orig
    assert digest(ref/'brief.md')=='82dba04c8833d5ffab3c2b748cd69387061bf31cf15c32b212699e96dd7db9e2'
    assert digest(ref/'output.txt')=='487cff2df8d33b550b0829d508cac768228e065e694b8d3ae7653cfa57141bc9'
    assert digest(ref/'index_line.txt')=='31df1d67dd6ae2a39c97fc048504e63dc4e0b64f4f35989d70b7283eebe1e766'
    for chain in [['PREREG.md','analyze.py','spans.tsv'],['SUPPLEMENT.md','supplement.py','recheck.txt'],['spans.tsv','RECHECK.md','recheck.py','recheck.txt','brief.md']]:
        times=[(ref/n).stat().st_mtime_ns for n in chain];assert times==sorted(times)
    log.append('Recorded hashes and ordering consistent; not a third-party timestamp or proof of what was seen. Output references below are ORIGINAL file line numbers.')
    used=set()
    for fn,labels in [('brief.md',anchors),('index_line.txt',index)]:
        txt=(ref/fn).read_text()
        if fn=='brief.md':
            for req in ['tags: [daughter-eim1, brief, runner-astra]','## Verified','## What it means','## Open questions']:assert req in txt
        else:assert len(txt.splitlines())==1
        hits=0
        for i,line in enumerate(txt.splitlines(),1):
            raw=re.findall(nums,line);chars=re.findall(words,line)
            if i not in labels:
                assert not raw and not chars,(fn,i,line);continue
            refs,why=labels[i];used.update(refs)
            joined='\n'.join(out[j-1] for j in refs);exact=set(re.findall(nums,joined))
            for item in raw:assert item in exact,(fn,i,item,joined)
            for item in chars:assert item in joined,(fn,i,item,joined)
            log.append(f'{fn} L{i} -> output {refs}: {why}; numerals {raw}; Chinese {chars}')
            hits+=len(raw)
        log.append(f'{fn}: exact numerical token occurrences verified {hits}; missing 0')
    log+=['CITED ORIGINAL RECEIPTS (not independent results)']+[f'D89 L{j}: {out[j-1]}' for j in sorted(used)]
    log.append('CITATION CHECK PASS')
    return '\n'.join(log)+'\n'

if __name__=='__main__':
    result=check();print(result.split('CITED ORIGINAL')[0]);
    for log,key in [('screen.log','SCREEN PASS'),('reproduce.log','MODEL AND DIAGNOSTICS PASS'),('controls.log','CONTROLS PASS'),('ties.log','ARGMIN CHECK PASS')]:
        body=Path(log).read_text(); assert key in body and digest(log.replace('.log','.py')) in body
        result+='\nIndependent: '+log+'\n'+body
    assert (ref/'poem.txt').read_bytes()==Path('poem.txt').read_bytes()
    result+='\n'+Path('audit.md').read_text()+'\n'+'D89-v final weights sha256='+digest(weight)+'\nD89-v PREREG.md sha256='+digest('PREREG.md')+'\n'
    Path('output.txt').write_text(result)
    print('Receipts assembled',digest('output.txt'))
