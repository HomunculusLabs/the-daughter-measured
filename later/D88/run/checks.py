"""D88 artifact/invariant checks. Run with dpy checks.py after generating tables and text."""
from pathlib import Path
import csv, json, re, hashlib
from collections import Counter

assert Path(__file__).resolve().parent == Path.cwd()
def text(name): return Path(name).read_text(encoding='utf8')
def sha(name): return hashlib.sha256(Path(name).read_bytes()).hexdigest()
def table(name): return list(csv.DictReader(text(name).splitlines(),delimiter='\t'))
def raw(s): return s.replace('⏎','\n').replace('␠',' ')

def check():
    receipt=text('output.txt')
    assert receipt.endswith('DONE | checks PASS | analyzed all registered arms\n')
    model=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
    h=sha(model)
    assert h=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90' and receipt.count(h)==2
    for name in ('analyze.py','report.py','PREREG.md','alphabet.json','edges.jsonl','samples.jsonl','poem.txt','samples.tsv','basins.tsv','openings.tsv','orbits.tsv'):
        assert sha(name) in receipt,name
    vocab=json.loads(text('alphabet.json'))
    G=table('openings.tsv'); S=table('samples.tsv')
    B={x['motif']:x for x in table('basins.tsv')}; C={x['orbit']:x for x in table('orbits.tsv')}
    E={x['state']:x['out'] for x in map(json.loads,text('edges.jsonl').splitlines())}
    assert len(vocab)==384 and len(G)==2*len(vocab) and len(S)==(8+8+4+1)*len(vocab)
    terminals={}
    # Full traversal from the displayed orbit representatives, checking all first
    # returns, disjointness, primitive words and same-phase replay from saved data.
    for name,row in C.items():
        x=first=raw(row['page65']); word=''
        for _ in range(int(row['blocks'])):
            assert x not in terminals
            terminals[x]=name
            word+=E[x]; x=(x+E[x])[-65:]
        assert x==first
        p=raw(B[row['motif']]['canonical'])
        assert len(word)%len(p)==0 and all(ch==word[i%len(p)] for i,ch in enumerate(word))
        assert p in word[:len(p)]*2
        for j in range(1,len(p)):
            if len(p)%j==0:
                assert p[:j]*(len(p)//j)!=p
    def route(x):
        for d in range(65):
            if x in terminals: return d,terminals[x]
            x=(x+E[x])[-65:]
        raise ValueError('unresolved')
    basins=Counter(); orbits=Counter(); byid={}; seen={}
    for x in G:
        key=(x['form'],int(x['id'])); assert key not in byid
        byid[key]=x
        p=raw(x['input']); assert p==('~' if key[0]=='marked' else '')+vocab[key[1]]
        seq=p+E[p]
        k,c=route(seq[-65:]); assert c==x['orbit'] and C[c]['motif']==x['motif']
        assert 129+64*k==int(x['entry_total']) and int(x['entry_total'])+64*int(C[c]['blocks'])==int(x['proof_total'])
        while len(seq)<int(x['proof_total'])+257:
            seq+=E[seq[-65:]]
        assert raw(x['first_257_incl_prompt'])==seq[:257]
        r=raw(x['rotation_at_onset']); j=int(x['skip_generated'])+len(p)
        assert r in raw(B[x['motif']]['canonical'])*2 and len(r)==int(x['period_letters'])
        assert j==len(p) or seq[j-1]!=r[-1]
        assert seq[j:]==(r*(len(seq)//len(r)+1))[:len(seq)-j]
        basins[x['motif'],key[0]]+=1; orbits[x['orbit'],key[0]]+=1
    # JSONL is replicate-major and TSV is condition-major. Join by all draw keys.
    lines=text('samples.jsonl').splitlines()
    paths={(y['form'],y['temp'],y['rep'],y['id']):y for y in map(json.loads,lines)}
    assert len(paths)==len(lines)==len(S)
    for row in S:
        i=int(row['id']); t=row['T']; f=row['form']; r=int(row['rep'])
        y=paths.pop((f,float(t),r,i))
        assert (f,t,r,i) not in seen; seen[f,t,r,i]=True
        p=byid[f,i]
        assert [y[k] for k in ['id','rep','form','temp','seed']]==[i,r,f,float(t),int(row['seed'])]
        k,c=route(y['text'][-65:]); b=C[c]['motif']
        assert k==int(row['extra_blocks_until_entry']) and c==row['freeze_orbit'] and b==row['freeze_motif']
        assert int(row['on_orbit_at_257'])==(k==0) and int(row['same_motif'])==(b==p['motif']) and int(row['same_orbit'])==(c==p['orbit'])
        assert p[f'destinations_T{float(t):.2f}'].split()[r]==b
        arm=f+'_'+f'{float(t):.2f}'
        basins[b,arm]+=1; orbits[c,arm]+=1
    for data,count in [(B,basins),(C,orbits)]:
        for ident,x in data.items():
            for label in ['raw','marked','raw_0.05','marked_0.05','raw_0.10','raw_0.85']:
                assert count[ident,label]==int(x[label]),(ident,label)
    report=['PASS original weights sha256 '+h,'PASS digests, all '+str(len(G))+' opening paths, '+str(len(S))+' samples, '+str(len(C))+' disjoint orbits, '+str(len(B))+' primitive text cycles']
    brief=text('brief.md'); line=text('index_line.txt')
    assert len(line.splitlines())==1
    for s in ['tags: [daughter-eim1, brief, runner-astra]','## Verified','## What it means','## Open questions']:
        assert s in brief
    for fn in ['brief.md','index_line.txt']:
        claims=re.findall(r'(?:\d+/)?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?%?',text(fn))
        missing=[s for s in claims if s not in receipt]
        assert not missing,(fn,missing)
        report.append('PASS '+fn+' numeric strings in output.txt: '+str(len(claims))+'/'+str(len(claims)))
    return '\n'.join(report)+'\n'

if __name__=='__main__':
    result=check()
    print(result,end='')
    Path('verify.txt').write_text(result,encoding='utf8')
