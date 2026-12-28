"""Planning only: no model or sample inputs."""
import math
projection = 0.167696044 * math.log(3/2)
print('D76/unclipped', projection)
for n in (256,384,512,640,768,1024):
    print(n, 'normal 80% MDE at two-sided 5% for assumed template SD .05,.03,.015', *(2.80 * s / math.sqrt(n) for s in (.05,.03,.015)))
