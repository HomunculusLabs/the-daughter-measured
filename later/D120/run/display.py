from pathlib import Path
from statistics import mean,median
import re,ast
s=Path('output.txt').read_text()
a=ast.literal_eval(re.search('counts (\\[[0-9, ]+\\]) total',s)[1]); print('label total',sum(a))
rows=[dict(re.findall('([A-Za-z0-9]+)=([+-][0-9.]+)',r)) for r in s.splitlines() if re.match('tag[0-9]{2} ',r)]
for typ in rows[0]:
    z=[float(r[typ]) for r in rows]; threshold=float(re.search(r'^interior\.'+typ+r'\.sound\s+([+0-9.-]+)',s,re.M)[1]); print(typ,len(z),'threshold',threshold,'beaten',sum(x<threshold for x in z),'mean',mean(z),'median',median(z),'range',min(z),max(z))
    print(re.search(r'^interior\.'+typ+r'\.mean24\s+.*',s,re.M)[0],re.search(r'^TAG RANGE interior '+typ+' .*',s,re.M)[0])
