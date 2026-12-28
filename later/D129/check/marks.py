import sys
sys.dont_write_bytecode=True
from verify import load, t, Counter
m=load(threads=1)
D=m.W['descriptors'][96:115]
han=[i for i,c in enumerate(m.vocab) if '\u4e00'<=c<='\u9fff']
vals=D[:,han].max(dim=0).values.tolist()
print('maxima',Counter(vals).most_common(30))
for i in [m.id[c] for c in '我音聲疼兒而耳二']:
 print(m.vocab[i],D[:,i].tolist())
print('near 1 missing',m.decode([i for i,v in zip(han,vals) if abs(v-1)>1e-5]))
