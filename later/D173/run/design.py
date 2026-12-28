import math
for n in [1024,1536,2048,2560,3072,4096]:
    print(n, 'approx 80% MDE 99% intervals in paired page SD', (2.576+.842)/math.sqrt(n),'steps',n*60,'same predecessor coverage if bigram .0005 and .001 per position',*[1-(1-p)**n for p in (.0005,.001)])
