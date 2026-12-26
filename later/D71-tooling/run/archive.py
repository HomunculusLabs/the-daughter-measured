"""Collect public domain verse solely as a local exclusion list. Network not needed after freeze."""
import json, gzip, urllib.request, urllib.parse, hashlib, pathlib, subprocess, sys
P=pathlib.Path
D=P('ref'); D.mkdir(exist_ok=True)
assert not P('MANIFEST.sha256').exists()
urls=['诗经/shijing.json','楚辞/chuci.json','全唐诗/唐诗三百首.json','宋词/宋词三百首.json']+['全唐诗/poet.tang.%d.json'%i for i in range(0,58000,1000)]+['宋词/ci.song.%d.json'%i for i in range(0,22000,1000)]
base='https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/master/'
items=[]; docs=[]
for url in urls:
    try:
        req=urllib.request.Request(base+urllib.parse.quote(url),headers={'User-Agent':'Public-domain-verse-exclusion-index/1'})
        with urllib.request.urlopen(req,timeout=10) as resp: data=resp.read()
        rows=json.loads(data); batch=[]
        for x in rows:
            lines=x.get('paragraphs') or x.get('content') or x.get('para')
            if not lines: continue
            s=''.join(lines).replace('\n','').replace('\r','')
            if s: batch.append(s)
        if not batch: print('NO TEXT',url); continue
        print(url,len(batch),flush=True); items.append([url,hashlib.sha256(data).hexdigest(),len(batch)]); docs.extend(batch)
    except Exception as e: print('NOT COVERED',url,e,flush=True)
assert len(docs)>300
ref='\n'.join(docs)+'\n'
norm=subprocess.run(['opencc','-c','t2s.json'],input=ref.encode(),stdout=subprocess.PIPE,check=True).stdout
(D/'classical.txt.gz').write_bytes(gzip.compress(ref.encode(),compresslevel=4,mtime=0))
(D/'classical-s.txt.gz').write_bytes(gzip.compress(norm,compresslevel=4,mtime=0))
(D/'classical.json').write_text(json.dumps({'use':'validator only; public-domain texts in chinese-poetry/chinese-poetry; https://github.com/chinese-poetry/chinese-poetry, MIT; paragraphs concatenated within poem; raw and opencc t2s comparison','prefix':base,'url_sha256_n':items,'documents':len(docs)},ensure_ascii=False,indent=1)+'\n')
print('INVENTORY',len(items),len(docs))
