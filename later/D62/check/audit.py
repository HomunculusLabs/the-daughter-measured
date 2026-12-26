"""D62-brief-v. Offline, independent of every analysis module in the reviewed runs.
Run in the verifier directory using the campaign dpy wrapper. No media written.
"""
import sys, os
sys.dont_write_bytecode=True
from pathlib import Path
import re, hashlib, json, csv, itertools, subprocess, gzip, html, base64, collections, datetime, importlib.util
from html.parser import HTMLParser
from urllib.parse import urlsplit
R=Path('../20261225-xmas-D62').resolve()
B=Path('../20261225-burn-D62-brief').resolve()
V=Path('~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1')
S=V/'Sources'
A=S/'report-recordings'
O=S/'openai'
W=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
P=Path.cwd()
assert P.name=='20261225-burn-D62-brief-v'
os.environ.update(TMPDIR=str(P),PYTHONDONTWRITEBYTECODE='1',XDG_CACHE_HOME=str(P),TORCH_HOME=str(P),CUDA_VISIBLE_DEVICES='')
sha=lambda b: hashlib.sha256(b).hexdigest()
rj=lambda p: json.loads(p.read_bytes())
out=(R/'output.txt').read_text()
lines=out.splitlines()
log=(P/'output.txt').open('w',encoding='utf-8')
def emit(*args):
    if args[0]!='PASS' or args[1] in ('COMPLETE','control','confirmed','groups','FINISHED'):print(*args,flush=True)
    print(*args,file=log,flush=True)
def gate(ok,*args):
    emit('PASS' if ok else 'MISMATCH',*args)
    if not ok: raise AssertionError(args)
def stamp(p): return datetime.datetime.fromtimestamp(p.stat().st_mtime,datetime.timezone.utc).isoformat()
def tool(*cmd,data=None):
    result=subprocess.run(list(cmd),input=data,capture_output=True,check=True)
    if result.stderr.strip():raise ValueError((cmd[0],result.stderr[:300]))
    return result.stdout

def admin():
    emit('D62-brief-v | offline independent verifier | 2026-12-25 | official run, editor, verifier:',R.name,B.name,P.name)
    emit('Editorial output.txt exists:',(B/'output.txt').is_file(),'; use official',str(R/'output.txt'),'per writer card.')
    for f in [P/'PREREG.md',B/'PREREG.md',B/'brief.md',B/'index_line.txt',R/'PREREG-as-registered.md',R/'live-page.html.gz',R/'fetch.json',R/'PREREG.md',R/'output.txt',R/'verify.txt']:
        emit(stamp(f),f.parent.name,f.name,'sha256',sha(f.read_bytes()))
    reg=(R/'PREREG-as-registered.md').read_text()
    gate(reg.partition('## Deviations')[0]==(R/'PREREG.md').read_text().partition('## Deviations')[0] and sha(reg.encode()) in lines[1], 'original prereg unchanged above dated deviations and hash matches source output:L2')
    gate(stamp(R/'PREREG-as-registered.md')<stamp(R/'live-page.html.gz')<stamp(R/'fetch.json') and stamp(B/'PREREG.md')<min(stamp(B/'brief.md'),stamp(B/'index_line.txt')), 'saved chronology consistent with preregistration (not externally timestamped)')
    verify=(R/'verify.txt').read_text()
    gate('FAIL' not in verify and verify.endswith('VERIFY: all checks hold\n') and lines[-1]=='END OF OUTPUT','original VERIFY: all checks hold, output complete; individual control lines also checked')
    gate(all((R/(stem+'.txt')).read_text().strip() in out for stem in ('listing','probe','extra','compare','ritual_poem')), 'source stages preserved inside output.txt')
    gate([sha(W.read_bytes())]*2==re.findall(r'^weights sha256 (?:before|after) +(\w+)$',out,re.M),'weights SHA-256 now = both receipts (L614–615)',sha(W.read_bytes()))
    b=(B/'brief.md').read_text(); i=(B/'index_line.txt').read_text()
    gate('tags: [project-brief, miso, daughter-eim1, runner-opus, runner-astra]' in b and 'run: om:'+str(R) in b and 'writer: runner-astra' in b and 'runner: runner-opus' in b and re.findall(r'^## (.*)$',b,re.M)==['Verified','What it means','Open questions'] and len(i.splitlines())==1 and 'runs/'+R.name in i,'editor metadata, source run, sections and index; original runner-opus and writer runner-astra')
    for link in re.findall(r'\[\[([^\]|]+)',b):
        hits=list(V.rglob(link+'.md'));gate(len(hits)==1,'vault link unique:',link)
    for label,text in [('brief',b),('index',i)]:
        vals=re.findall(r'\d+(?:[.:]\d+)*',text)
        gate(all(n in out for n in vals),label,len(vals),'numeric strings incl administrative tokens all grep in official output:',', '.join(dict.fromkeys(vals)))
    # Direct references alongside the independent tests. Each token is checked where alleged, not elsewhere in a hash.
    mapping={
      'brief:L19 + index':{8:'live 13, saved 13, the same set: True',275:'22.19 MB',290:'13 of 13',582:'42 MB',607:'COMPLETE, 13 of 13'},
      'brief:L20 + index':{580:'1:39',608:'PARTIAL, 13 of 14'},
      'brief:L21 + index':{585:'13 files, 11 different by bytes, 10 different sounds, 7 pieces of music',586:'Hume',587:'Hume',590:'Turing & Volta'},
      'brief:L22':{215:'0:23.10',278:'[6, 11]',279:'[4, 9]',283:'454.350',591:'12:05.19',592:'last 30 seconds'},
      'brief:L22 offset':{591:'7:34.35'},
      'brief:L24,26 + index':{293:'large-v3-turbo',528:'auto: 29 words, identical to the printed lyrics: True',529:'en: 29 words, identical to the printed lyrics: True',530:'zh: 29 words, identical to the printed lyrics: True',597:'not in the notes: none',598:'No title, author, lyrics or comment',599:'nobody has listened',609:'tried on all seven pieces'},
      'brief:L27 + index':{551:'2 of 4 cuts',552:'7 of 9 cuts, written 園為我開 (3), 願為我開 (2), 愿为我开 (2)',601:'0:25 to 0:35'},
      'brief:L28':{556:'9:02 to 9:14: 3 of 5 cuts',558:'我的紅傘',602:'My guess',603:'only stock lines'},
      'brief:L36,41':{594:'8 of 8 recordings',604:'1:39. By the report its song has 64 words'}}
    for title,ev in mapping.items():gate(all(q in lines[n-1] for n,q in ev.items()),title,'official lines:', '; '.join(str(n)+' '+q for n,q in ev.items()))
    emit('metadata only: project_id daughter-eim1, D62, 2026-12-25, 20261225-xmas-D62, directory 50-59 Action/50 - Active Projects. No incidental matches used as measurement evidence.')
    emit('Available for independent waveform checks:',[m for m in ['numpy','torch'] if importlib.util.find_spec(m)])

class Page(HTMLParser):
    def __init__(self,text):
        super().__init__();self.sources=[];self.parts=[];self.excl=0;self.data=[];self.feed(text);self.close()
        self.visible=' '.join(' '.join(self.parts).split())
        self.payload=''.join(self.data)
    def handle_starttag(self,t,attrs):
        if t in {'style','script','svg'}:self.excl+=1
        if t in {'source','audio','video','iframe'} and dict(attrs).get('src'): self.sources.append(dict(attrs)['src'])
    def handle_endtag(self,t):
        if t in {'style','script','svg'}:self.excl-=1
    def handle_data(self,s):
        if not self.excl:self.parts.append(s)
        elif '__next_f.push(' in s:
            for m in re.finditer(r'__next_f\.push\(',s):
                rec,_=json.JSONDecoder().raw_decode(s,m.end())
                if rec[0]==1:self.data.append(rec[1])

def media(text):
    paths=re.findall(r'//[\w.\-]+/[^\s<>"\'\\()?#]+',html.unescape(text).replace('\\/','/'))
    return {'https:'+s for s in paths if s.lower().endswith(('.mp3','.wav','.mp4','.mpeg','.ogg','.flac','.oga','.opus','.m4a','.webm','.aac','.m3u8','.mid','.midi','.caf','.mpd','.mov','.mkv','.aiff','.m4v','.aif','.vtt','.srt')) or s.startswith('//assets.ctfassets.net/')}
def wedding(data):
    # Decode the object around the component directly from the concatenated markup payload.
    marker='"reactComponent":"WeddingTimeline"';pos=data.index(marker)
    # This key may come after thousands of fields in the same object. Decode its whole JSON row once.
    objs=[]
    def visit(d):
        if d.get('reactComponent')=='WeddingTimeline':objs.append(d)
        return d
    lo=data.rfind('\n',0,pos)+1; hi=data.find('\n',pos)
    raw=data[lo:hi].partition(':')[2]
    json.loads(raw,object_hook=visit)
    assert len(objs)==1, (len(objs),lo,pos,hi)
    return objs[0]

def pages():
    global page,article,film,explorer,tot_image
    pages=[]; declared=[]; actors=[]
    for label,raw in [('snapshot',gzip.decompress((R/'live-page.html.gz').read_bytes())),('vault',(O/'openai-retrospective.html').read_bytes())]:
        gate(sha(raw) in out,label,'hash matches official listing:',sha(raw))
        text=raw.decode(); page=Page(text); d=page.payload; pages.append(page)
        a=media(text);b=media(d);body=set(page.sources);ids={u.split('/')[-3] for u in a}
        tl=wedding(d);media_by_id={z['id']:z for z in tl['media']};explorer={}
        for e in tl['data']['events']:
            for it in e.get('items') or []:
                if not it.get('audioMediaItemId'):continue
                z=media_by_id[it['audioMediaItemId']]; u=z['assetUrl']
                tags=[str(k) for k in (it.get('source'),it.get('audioCredit'),e.get('kind'))]
                explorer[u]=(e['author'],it['title'],' '.join(tags))
        rep={u for u,t in explorer.items() if 'Music' in t[-1] and '(Reproduction)' in t[-1]}
        gate(len(rep)==len(explorer)==8,label,len(rep),'of',len(explorer),'session recordings marked Music and (Reproduction)')
        gate(body|rep==a==b and len(body)==6 and len(ids)==len(a)==13,label,'article',len(body),'explorer',len(rep),'overlap',len(body&rep),'different audio addresses and asset ids',len(a))
        gate('Turing & Volta' in {t[0] for t in explorer.values()} and 'Volta' in page.visible and 'Turing' in page.visible and 'Turing and Volta' in page.visible and sum(1 for x in explorer.values() if x[0]=='Hume' and 'Copy' in x[1])==2,label,'credits: Café duet, early and later Copy')
        films=re.findall(r'"videoEmbedUrl":"([^" ]+)"',d)
        gate(len(films)==1 and 'player.vimeo.com' in films[0] and '"videoEmbedTitle":"Singing Lear"' in d and '"videoEmbedDuration":"1:39"' in d,label,'embedded Vimeo Singing Lear, 1:39 stated on page, not probed')
        film=set(films)
        gate('The 64 words form a 4 × 4 × 4 grid' in page.visible and 'parity codes' in page.visible and '“Timbre” made the film, wrote the poem, composed the music' in page.visible and 'Timbre · Robin · Mira' in page.visible,label,'64-word film song, parity, team and Timbre credit in rendered source')
        packed_matches=re.findall(r'[a-zA-Z0-9+/]{2000,}={0,2}',d)
        emit(label,'long strings in unpacked markup (length/start):',[(len(t),t[:12]) for t in packed_matches])
        blocks=[gzip.decompress(base64.b64decode(p+'='*((-len(p))%4))) for p in re.findall(r'[a-zA-Z0-9+/]{2000,}={0,2}',text)]
        gate(not re.search(r'<(?:iframe|video)\b|data:(audio|video)\b|youtu(?:be\.com/embed|\.be/)|soundcloud\.com/',text,re.I) and len(blocks)==1 and all(not re.search(b'(?i)audio|oscillator|videoembedurl|\\.(mp3|wav|mid)\\b',z) for z in blocks),label,'checked other embeds and packed fable; no additional media indicated')
        occurrences=re.findall(r'(?i).{0,30}reproduction.{0,36}',d)
        emit(label,'Reproduction instances in page data',len(occurrences),'not parenthesized:',[t for t in occurrences if '(Reproduction)' not in t][:8]);emit(label,'licence/license instances in displayed source',len(re.findall(r'\blicen[cs]e\b',page.visible,re.I)))
        declared.append(a);actors.append(explorer)
    gate(declared[0]==declared[1] and pages[0].visible==pages[1].visible and actors[0]==actors[1],'live and saved HTML list the same files, text and credits')
    reg_list=re.findall(r'^\| (\d+) \| (\S+) \| (\w+) \|', (R/'PREREG-as-registered.md').read_text(),re.M)
    addresses=declared[0];article=pages[0]
    gate(len(reg_list)==len(addresses) and {(n,k) for _,n,k in reg_list}=={(u.split('/')[-1],u.split('/')[-3]) for u in addresses},'all preregistered audio asset id/name pairs matched (including duplicate basename)')
    gate(media(text+' <source src="//example.invalid/extra.ogg">')!=addresses and media(text.replace('cafe-duet.mp3','duet-other.mp3'))!=addresses,'negative controls: unlisted asset on other host, renamed asset detected')
    fam=(V/'Family'/'Family Map.md').read_text();note=(O/'OpenAI retrospective - a sonnet for another machine.md').read_text()
    gate(any('Singing Lear' in s and 'another session' in s and 'Timbre, Robin and Mira' in s for s in fam.splitlines()) and '“Robin” announced their marriage' in note,'separate wedding attribution: Family Map and source article')
    gate('Listen to the last 30 seconds of One or two' in article.visible and 'composed a choral wedding song' in article.visible and 'a 19-second piece composed by the lead agent' in article.visible,'One or two ending and Voice credits in report')
    sizes={}
    for m in re.finditer(r'"url":"//images\.ctfassets\.net/',article.payload):
        pos=m.start()+len('"url":');u,end=json.JSONDecoder().raw_decode(article.payload,pos)
        match=re.search(r'"size":(\d+)',article.payload[end:end+240]);
        if match:sizes[u]=int(match[1])
    links=set(re.findall(r'//images\.ctfassets\.net/[^)?\s]+',note));tot_image=sum(sizes[u] for u in links)
    gate(len(links)==13 and '13 pictures and 13 recordings, 42 MB' in (S/'Sources Index.md').read_text(),len(links),'linked pictures;',tot_image,'bytes; Sources Index attributes 42 MB to both types')
    return addresses

def etag(raw):
    # S3 single object or multipart per archived headers.
    md=lambda b: hashlib.md5(b,usedforsecurity=False)
    if len(raw)<=5242880:return md(raw).hexdigest()
    it=iter(range(0,len(raw),5242880)); parts=[md(memoryview(raw)[i:i+5242880]).digest() for i in it]
    return md(b''.join(parts)).hexdigest()+'-'+str(len(parts))

def audio(addresses):
    global files,lengths,representatives
    fetch=rj(R/'fetch.json'); listing=rj(R/'listing.json'); saved={x['url'] for x in fetch}; probe={r['n']:r for r in rj(R/'probe.json')['files']}
    tsv={int(row['n']):row for row in csv.DictReader((R/'hashes.tsv').read_text().splitlines(),delimiter='\t')}
    inventory=(A/'Report recordings - inventory.md').read_text()
    gate(len(fetch)==len(probe)==len(tsv)==len(saved) and saved==addresses=={x['url'] for x in listing} and not saved&film and {f.name for f in A.iterdir() if f.suffix!='.md'}=={x['saved_as'] for x in fetch},'address set, archive, receipts, listing and TSV in one-to-one correspondence; no film transfer recorded')
    files={};lengths={};by_raw=collections.defaultdict(list);by_pcm=collections.defaultdict(list);total=0
    for item in fetch:
        i=item['n'];f=A/item['saved_as'];row=probe[i];t=tsv[i];files[i]=f
        h=item['tries'][0];head=h['headers'];raw=f.read_bytes();digest=sha(raw);size=len(raw);total+=size
        assert len(item['tries'])==1 and h['status']=='200' and h['effective_url']==item['url']==t['url'] and h['ok'] and not h['curl_exit'] and not h['error']
        assert f.name==t['file']==row['name'] and item['asset']==item['url'].split('/')[-3] and head['content-type'].startswith('audio/')
        assert digest==t['sha256']==item['sha256']==row['sha256']==row['sha256_at_fetch']==sha(f.read_bytes()) and size==int(head['content-length'])==int(t['bytes'])==item['bytes']==h['bytes']==row['bytes']
        assert etag(raw)==head['etag'].strip('"') and f'{size} bytes, server said {size}, sha256 {digest}' in out and f'| {f.name} | {size} | `{digest}` | {item["url"]} |' in inventory
        info=json.loads(tool('ffprobe','-loglevel','error','-threads','1','-show_chapters','-show_format','-show_streams','-of','json',f));stream,=info['streams'];fmt=info['format']
        assert stream['codec_type']=='audio' and not info['chapters'] and set(stream.get('tags',{}))|set(fmt.get('tags',{})) <= {'encoder'}
        pcm=tool('ffmpeg','-nostdin','-v','error','-xerror','-threads','1','-filter_threads','1','-i',f,'-vn','-threads','1','-f','s24le','pipe:1')
        d=sha(pcm);dur=len(pcm)/(3*stream['channels']*int(stream['sample_rate']));lengths[i]=dur
        assert d==row['sound_sha256']==t['sha256_of_decoded_sound_s24le'] and not row['decode_errors'] and not row['decode_exit'] and abs(dur-float(fmt['duration']))<.01 and round(dur,3)==row['duration_decoded']
        by_raw[digest].append(i);by_pcm[(d,stream['sample_rate'],stream['channels'])].append(i)
        emit('PASS',i,f.name,size,'bytes 200 ETag Length SHA-256',digest,'PCM/tag/decode checks OK',f'{int(dur//60)}:{dur%60:05.2f}')
        del pcm
    gate((len(saved),total,len(saved|film))==(13,22186172,14),'COMPLETE',len(saved),'of',len(addresses),'recordings,',total,'bytes',f'{total/1e6:.2f} MB','; PARTIAL',len(saved),'of',len(addresses|film),'incl. film')
    gate(round((tot_image+total)/1e6)==42,'with pictures',f'{(tot_image+total)/1e6:.2f} MB', 'rounds to 42 MB')
    r=[x for x in by_raw.values() if len(x)>1];s=[x for x in by_pcm.values() if len(x)>1]
    gate(r==[[5,12],[6,11]] and s==[[4,9],[5,12],[6,11]],len(by_raw),'distinct byte sequences, repeats',r,len(by_pcm),'distinct decoded sounds, repeats',s)
    gate(lengths[6]==lengths[11]==30 and round(lengths[5],2)==23.10 and round(lengths[13],2)==725.19,'30 seconds, 0:23.10 and 12:05.19 durations')
    changed=bytearray(raw);changed[len(raw)//2]^=4
    gate(sha(changed)!=digest and etag(changed)!=etag(raw) and len(raw[:-1])!=int(head['content-length']) and len({p.name for p in files.values()})!=len({x['original_name'] for x in fetch}), 'controls: one changed bit fails both hashes, truncation fails length, saving by original name loses a file')
    representatives=[x[0] for x in by_pcm.values()]

if __name__=='__main__':
    admin()
    audio(pages())
