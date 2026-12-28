"""Pre-sampling planning: absolute percentage-point shifts under illustrative paired variances."""
import math
for r in (2,3,4):
    for v in (.02,.05,.1):
        n=4096*r
        se=100*math.sqrt(v/n)
        print(f'r={r} n={n} assumed_paired_variance={v} iidSE_pp={se:.3f} half95={1.96*se:.3f} approx_MDE80={2.80*se:.3f} Bonf8_MDE80={3.58*se:.3f} cost_estimate={n*16*6} draws')
