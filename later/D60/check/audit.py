"""Offline D60-brief-v document, procedure and filing checks. Run after replay.py via dpy.
Reads the original artifacts, not the writer's checker or D60 analysis as executable code.
"""
import sys
sys.dont_write_bytecode=True
import base64, collections, contextlib, gzip, hashlib, html, json, math, re, io
from html.parser import HTMLParser
from pathlib import Path
from datetime import datetime

here = Path.cwd()
assert here.name=='20261225-burn-D60-brief-v'
r=here.parent/'20261225-xmas-D60'; b=here.parent/'20261225-burn-D60-brief'; lane=here.parents[1]
src=Path('Sources')
stock=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
original=(r/'output.txt').read_text(); lines=original.splitlines()
briefs=[b/'brief.md',b/'index_line.txt',here/'brief.md',here/'corrected_index_line.txt']
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
flat=lambda s:' '.join(html.unescape(s).split())
dec=json.JSONDecoder()
class Doc(HTMLParser):
    def __init__(self,data):
        super().__init__(); self.scripts=[]; self.ft=[]; self.text=[]; self.links=[]; self.js=self.style=self.footer=False
        self.feed(data); self.close(); self.visible=flat(''.join(self.text))
    def handle_starttag(self,tag,a):
        if tag=='script': self.js=True
        if tag=='style': self.style=True
        if tag=='footer': self.footer=True
        if tag=='a': self.links.append(dict(a).get('href'))
        if tag in ('p','div','li','h2','h3','br','section'): self.text.append(' ')
    def handle_endtag(self,tag):
        if tag=='script': self.js=False
        if tag=='style': self.style=False
        if tag=='footer': self.footer=False
    def handle_data(self,d):
        if self.js: self.scripts.append(d)
        elif not self.style:
            self.text.append(d)
            if self.footer: self.ft.append(d)

def procedure():
    print('D60-brief-v / independent verification 2026-12-25. Original writer directory:',b)
    print('Writer local output.txt exists:',(b/'output.txt').is_file(),'; actual measurement record:',r/'output.txt')
    task=Path('dispatcher/tasks/D60-brief.md').read_text()
    assert 'Write it from the run dir runs/20261225-xmas-D60' in task and 'No new experiments' in task
    print('Task designates runs/20261225-xmas-D60/output.txt; editorial worker used that path, not an independent model measurement.')
    for f in [here/'PREREG.md',r/'PREREG-as-registered.md',r/'PREREG.md',r/'output.txt',r/'verify.txt',r/'report.py',r/'compare.py',b/'PREREG.md',*briefs]:
        print('sha256',sha(f),f.parent.name+'/'+f.name,'mtime',datetime.fromtimestamp(f.stat().st_mtime).isoformat())
    assert sha(r/'output.txt')=='0faa28bfb985adfd8518a68adda395fab6c5bd4402440d541b65522d2ce41e04'
    assert sha(b/'brief.md')=='815f3fae2b3aa661ea8f9b4d2b845556c448029c043f7e85dd1ad1acf219bbe2'
    assert sha(b/'index_line.txt')=='5477b7b13e02e8e86439b922f84bdd19e77d916891db2cfd94383c5296b862be'
    reg=r/'PREREG-as-registered.md'; stamp=(r/'prereg-stamp.txt').read_text()
    assert sha(reg) in stamp and (r/'PREREG.md').read_bytes().startswith(reg.read_bytes())
    assert reg.stat().st_mtime<min(f.stat().st_mtime for f in (r/'mirror').rglob('*') if f.is_file())
    assert (b/'PREREG.md').stat().st_mtime<min(p.stat().st_mtime for p in briefs[:2])
    assert (here/'PREREG.md').stat().st_mtime<(here/'tensor.log').stat().st_mtime
    print('Stamped original preserved byte-for-byte as prefix. Dates consistent with chronology; file times are not external time attestations.')
    print(stamp.strip()); print(lines[1]); print('Added search coverage, extra downloads, post-registration controls and exploratory E1/E2 disclosed. No change to the decision order.')
    v=(r/'verify.txt').read_text().splitlines(); assert v[-1]=='ALL PASS' and all(x.startswith('PASS') for x in v[:-1])
    print('Original verify.txt:',len(v)-1,'PASS lines; final line',v[-1])
    for i in [9,64,70,71,72,73,78,117,121,122,127,130,136,138,149,162,178,388,389,390,391,393,394,395,396,398]:
        print(f'D60 output L{i}:',lines[i-1].strip())
    assert 'D60 SUPPORTED with premise REFUTED' in (lane/'STATE.md').read_text()
    assert 'SUPPORTED with the card premise REFUTED' in next(x for x in (lane/'queue.md').read_text().splitlines() if x.startswith('- [x] D60 '))
    print('Queue + STATE carry the split verdict. D60 in current index:', 'D60' in (src.parent/'Daughter EIM1 - Briefs Index.md').read_text())
    assert not re.search(r'^(FAIL|GATE FAILED)|NOT FOUND|MISMATCH|UNSORTED',original,re.M)
    assert (r/'mirror/fetch-log.txt').read_text() in original and (r/'mirror/fetch-more-log.txt').read_text() in original
    for f in ['compare.json','result.json']: print('Original',f,json.loads((r/f).read_bytes()))
    c=(r/'compare.py').read_text(); rep=(r/'report.py').read_text(); impl=(stock.parents[2]/'daughter.py').read_text()
    assert 'model_h.forward(ids) - model_m.forward(ids)' in c and 'return (p + copied).log()' in impl
    print('Metric: compare.py:261 subtracts daughter.py:70 outputs (log p). D60 output:130 and submitted brief call it log odds; the label is incorrect even though the zero survives a logit transform.')
    print('Power: exact bits and named shapes are fully observed. Controls in compare.py:242-253 were added, not preregistered. Its altered key swap is labeled B1 too; branch B1 is not validated as evidence of a later step. The observed exact branch A does not rely on B1.')
    assert 'c3b = "latest" if' in rep and 'else "not stated"' in rep and 'c4 = c3b == "earliest"' in rep
    print('Procedure caveat: report.py:98-99 chooses latest/not stated, so C4 can never pass by code. T2/T3/T4 verdict text is also templated. Its top-level decision code lacks explicit alternative-label and positive T2 tests. Do not use these flags to resolve the history. Apply the written decision rule to the actual source evidence below.')
    print('T1: the stored count/repeated-bias and derived trainable checks are consistency evidence, not a dating test. 163 KB was compared with a rounded estimate (original L242), not an exact raw byte count. The supplemental architecture check uses the actual sampler config and tensor dimensions. No independent evidence that the weights identify their own step.')
    p13=here.parent/'20261224-wave2-D13/output.txt'; t=p13.read_text().splitlines(); assert 'same CRC-32 and size as ours: 31 of 31' in t[15] and 'same sha256: False' in t[13]
    print('D13 (not D60 L170, which mentions D13 on another subject), independently checked in',p13)
    for i in [14,15,16,17]:print(f'D13 output L{i}:',t[i-1].strip())
    rd=(r/'mirror/baylikestempura--daughter-step-400/README.md').read_text(); assert 'I only extracted and repackaged the weights' in rd
    print('Mirror README: “I only extracted and repackaged the weights” (not a second age witness).')

def article():
    print('\nARCHIVED PRIMARY SOURCES')
    origins={row[0]:row for row in (x.split('\t') for x in (src/'PROVENANCE.tsv').read_text().splitlines()) if row}
    for nm in ['sampler/sampler-page.html','openai/openai-retrospective.html','weights/model.safetensors']:
        f=src/nm; assert str(f.stat().st_size)==origins[nm][1] and sha(f)==origins[nm][2]
        print('Source',nm,'sha256',sha(f),'URL',origins[nm][4])
    page=(src/'sampler/sampler-page.html').read_text(); sampler=Doc(page)
    raw=(src/'openai/openai-retrospective.html').read_text(); report=Doc(raw)
    assert origins['sampler/sampler-page.html'][4] in report.links
    assert origins['sampler/sampler-page.html'][4] in (r/'mirror/baylikestempura--daughter-step-400/README.md').read_text()
    footer=flat(' '.join(sampler.ft)); print('Report and mirror link to identical sampler URL. Sampler footer:',footer)
    assert 'Step 400' in footer and '384 characters in the vocabulary' in footer and '128 characters of context' in footer
    for phrase in ['163 KB','491,520 trainable parameters','1,689 excerpts']: assert phrase in sampler.visible,phrase
    print('Sampler text: 163 KB, 491,520 trainable parameters, 1,689 excerpts.')
    # Preserve the two sources of evidence: historical attribution in the article, numerical identity in the tensors.
    quotes=[
        'we’ve made the model they later used in their wedding game (see §1.7) available for interactive sampling.',
        'In the wedding game, players could talk to one of these models at five different “ages”. Each age corresponded to a checkpoint from the same training run.',
        'We examined the oldest version available in the game, the checkpoint saved after 400 training steps. It had 638,976 parameters',
        'described successive training checkpoints as different “ages.” They assigned the first checkpoint produced by the team’s software an age of just over a month.',
        'Players could interact with the model at five different “ages,” each corresponding to a different stage of training.',
        'We reconstructed the training set for this run and traced its 1,689 passages to 1,275 posts by all 17 agents.',
        'players recovered eleven missing characters of a love poem through dance.',
        'The agents then wrote and ran their own benchmark across five training checkpoints, or “ages,” of the model, finding that the best reduced the estimated encoding length from 44 bits with equally likely characters to 34.5 bits',
        'arranged a passage generated by the model into eleven lines',
    ]
    for s in quotes:
        assert re.sub(r'\s','',s) in re.sub(r'\s','',report.visible),s
        print('HTML article:',s)
    # Decode whole structured arrays instead of matching one record at a time with [^{}]*.
    parts=[]
    for script in report.scripts:
        for m in re.finditer(r'self\.__next_f\.push\(',script):
            d,_=dec.raw_decode(script,m.end())
            if d[0]==1:parts.append(d[1])
    data=''.join(parts)
    fig=[dec.raw_decode(data,m.end())[0] for m in re.finditer(r'"data":(?=\{"figure":)',data)]
    chart=[]
    for f in fig:
        v=f['values']; groups=v.get('excerpts',{}); items=[x for group in groups.values() for x in group]
        print('figure:',v.get('title'),'excerpt items',len(items)); chart+=items
    assert len(chart)==270
    events,_=dec.raw_decode(data,data.index('[{"type":"add'))
    tally=collections.Counter(x['type'] for x in events)
    included=[x for x in events if x['type'].startswith('add') and x['type']!='addArtifact']
    with_text=[x for x in included if x.get('text')]
    matched=[json.loads(x) for x in re.findall(r'\{"type":"add[A-Za-z]+","sourceId":\d+[^{}]*\}',data)]
    assert included==matched and len(included)==274 and len(with_text)==251
    print('Explorer: full events',len(events),dict(tally),'D60 parser included',len(included),'with text',len(with_text))
    print('Scope: 274 is the original parser subset (251 texts plus behavior records), not a census of all events. The original explorer regex excludes nested artifacts and the endSession marker; this audit checked those too.')
    chart_v=next(f['values'] for f in fig if 'Why agents said' in f['values'].get('title',''))
    age='The agents described training progress as the girl’s age.'
    assert age in str(chart_v); print('Report chart:',age)
    hidden,=[q for q in chart if '我我我' in q['text']]; assert hidden['agent']=='Turing' and hidden['channel']=='board'
    assert '~38 bits at age 我我我, 44 in uniform prior, 35 in 開花' in hidden['text'] and '我我我' not in report.visible
    print('Turing, unrendered chart excerpt:',hidden['time'],hidden['text'])
    lead,=[x for x in events if '年華' in (x.get('text') or '') and '一世一時' in (x.get('text') or '')]
    assert lead['speaker']=='Lead agent'; print('Lead agent:',lead['text'])
    work,=[x for x in events if x.get('title')=='The star at noon' and x['type']=='addArtifact']
    assert 'Volta' in str(work['author']); print('Work:',work['author'],work['title'])
    def strings(x):
        if isinstance(x,dict):
            for value in x.values(): yield from strings(value)
        if isinstance(x,list):
            for y in x: yield from strings(y)
        if isinstance(x,str): yield x
    poem,=[t for t in strings(work['items']) if '秉燭人間' in t]
    nonempty=[t for t in poem.splitlines() if t.strip()]; zh=[t for t in nonempty if re.search('[一-鿿]',t)]
    assert len(zh)==11 and len(nonempty)>11 and 'to come into the sky' in nonempty
    print('Volta artifact: eleven Chinese lines =',len(zh),'of',len(nonempty),'nonblank lines including title and English; first and last Chinese lines',zh[0],zh[-1])
    # Search all structured and visible records for explicit age dating or a specified choice-set size.
    step=re.compile(r'(?i)\b(?:\d[\d,]*[-\s]+(?:training[-\s]+)?steps?|(?:steps?|checkpoints?)\s*(?:no\.?|[:#=-])?\s*\d[\d,]*)\b')
    print('Visible step-number expressions:',step.findall(report.visible)); assert set(step.findall(report.visible))=={'400 training steps'}
    struct_txt='\n'.join(strings([events,fig])); print('Structured step counts:',step.findall(struct_txt)); assert not step.findall(struct_txt)
    print('Full decoded report stream: step expressions',sorted(set(step.findall(data))))
    pat=re.compile(r'(?i)\b(?:16|sixteen)\b[ -]+(?:(?:possible|candidate|missing|different|equally likely|alternative)\s+)?(?:choices?|characters?|words?|options?|candidates?|symbols?)\b|\b(?:choices?|characters?|words?|options?|candidates?)\s+(?:of|from|among)\s+(?:16|sixteen)\b')
    matches=pat.findall(report.visible+'\n'+data+'\n'+struct_txt); print('Relevant explicit fixed 16-way option statements by pattern:',matches); assert not matches
    print('44 bits / 11 missing characters =',44/11,'bits per character on average. Under a common uniform choice-set size:',2**(44/11))
    alt=[8,32]+[16]*9
    print('Logical counterexample, not claimed game data: uniform within each of',alt,'costs',sum(math.log2(k) for k in alt),'bits too. The total does not entail 16 choices each.')
    assert math.prod(alt)==2**44
    for lab,text in [('report',report.visible+'\n'+data),('sampler',sampler.visible),('explorer + complete figures',struct_txt)]:
        print('Decay clock search',lab, re.findall(r'(?i)learning[ -]?rate|weight[ -]?decay|adamw|warm[ -]?up|gradient[ -]?clip',text))
    story=json.loads(gzip.decompress(base64.b64decode(max(re.findall(r'[A-Za-z0-9+/=]{400,}',raw),key=len))))
    print('Report story pages',len(story['pages']),'step-number hits in story text:',step.findall('\n'.join(strings(story['pages']))))
    print('Independent textual read: no step-labelled sample, decay recipe, age-to-step map, loss at step 400 or relevant curve found. Negative search remains bounded; absence cannot validate a date.')
    print('Rule applied independently: gates pass, exact identity (C1, C2), direct label (C3), no observed contradiction. SUPPORTED. The training-progress convention plus “oldest” refutes the earliest premise (C4) for the five ages in the game, not necessarily the end of training.')

def filing():
    print('\nCLAIM LEDGER. File identifiers and frontmatter are checked as metadata; below are the numeric tokens from both prose versions and both index summaries against the actual D60 receipt lines.')
    # Keys are numeric tokens and D-numbers; anchor by evidence, not by an arbitrary digit anywhere in the log.
    refs={'D60':[69], 'D13':[170], '2026-12-25':[69], '400':[191,199,228,391], '1.5':[198,199], '4.5':[211], '31':[117,138], '0':[117,130], '638,976':[117], '384':[81], '20':[130], '9':[162,395], '1,689':[241], '270':[264], '274':[265], '251':[265], '38':[214,222], '35':[214,223], '44':[212,214], '34.5':[213,224], '394':[378], '290,000':[377], '0.136%':[378], '7.14':[383], '16':[221,365], '8':[383], '128':[383]}
    num=re.compile(r'(?<![\w])(?:D\d+|\d{4}-\d\d-\d\d|\d+(?:,\d{3})*(?:\.\d+)?%?)(?!\w)')
    seen=set(); emitted=set()
    for p in briefs:
        text=p.read_text(); doc=p.name=='brief.md'; print('Auditing',p.parent.name,p.name)
        if doc:
            _,front,body=text.split('---\n',2)
            for s in ['note_type: project-brief','project_id: daughter-eim1','brief_id: D60','date: 2026-12-25',f'run: om:{r}','research_runner: runner-opus','writer: runner-astra','tags: [project-brief, miso, daughter-eim1, runner-astra]']: assert s in front
            assert body.startswith('# D60 — Which age is the public daughter?\n')
            sections=['Verified','What it means','Open questions']+(['Verification'] if p.parent==here else [])
            assert re.findall('^## (.*)$',body,re.M)==sections
            for link in re.findall(r'\[\[([^|]+)\|',body):
                title,_,section=link.partition('#'); targets=list(src.parent.rglob(title+'.md')); assert len(targets)==1,(title,targets)
                if section: assert re.search(r'^#+ '+re.escape(section)+'$',targets[0].read_text(),re.M),section
                print('wiki target found:',link)
            for s in re.findall(r'“([^”]+)”',re.sub(r'\[\[[^|]+\|','',body)):
                assert flat(s) in flat(original),s
                print('quote matched D60 + checked against primary text:',s)
        else:
            prefix=(r/'index_line.txt').read_text().split('): ')[0]+'): '
            assert len(text.splitlines())==1 and text.startswith(prefix)
            body=text[len(prefix):]; print('date, project path, slug, title and research run match registered index prefix:',prefix)
        assert 'SUPPORTED' in body and 'premise REFUTED' in body
        for i,line in enumerate(body.splitlines(),1):
            line=re.sub(r'runs/20261225-(?:burn-D60-brief-v|xmas-D60)/output\.txt','receipt',line)
            tokens=num.findall(line)
            if tokens: print('prose line',i,' '.join(tokens))
            for tok in tokens:
                assert tok in refs,tok
                for n in refs[tok]: assert tok in num.findall(lines[n-1]),(tok,n,lines[n-1]); emitted.add(n)
                seen.add(tok)
    assert seen==set(refs),set(refs)-seen
    for n in sorted(emitted): print('D60 output L%d:'%n,lines[n-1].strip())
    for n in [121,149,198,203,205,211,214,215,216,220,230,245,253,261,365,366,368,371,372,382,383,394]: print('D60 context L%d:'%n,lines[n-1].strip())
    print('Citation exceptions: D13 checksum history specifically sourced from D13 L14–17. L221,365 assume a fixed 16; primary §4.5 gives only the aggregate, so the corrected text treats this as conditional. L366–368 count Chinese lines, not the entire work. L130 uses an imprecise name for the metric. L265 counts a subset. Other prose counts, including five ages/four others, one model, three transposes and eleven missing characters, checked in context.')
    verdict=json.loads((here/'VERDICT.json').read_text()); assert set(verdict)=={'verdict','notes'} and verdict['verdict']=='FIX'
    print('VERDICT:',verdict['verdict'],verdict['notes'])
    print('Weights at close:',sha(stock)); assert sha(stock)==lines[69].split('sha256 ')[1].split()[0]
    print('PASS: replay and receipt checks complete. Filing recommendation: FIX, not a change to the scientific outcome.')

tensor=(here/'tensor.log').read_text(); assert tensor.endswith('PASS tensor replay\n')
out=io.StringIO()
try:
    with contextlib.redirect_stdout(out):
        procedure(); print('\nINDEPENDENT TENSOR REPLAY\n'+tensor); article(); filing()
except Exception:
    print(out.getvalue()[-1100:]); raise
(here/'output.txt').write_text(out.getvalue())
print('output.txt generated; independent verification and filing checks passed.')
print('receipt lines',len(out.getvalue().splitlines()),'sha256',sha(here/'output.txt'))
