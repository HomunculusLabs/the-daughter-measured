"""Budget and sensitivity planning from D93 and D19; no D143 data."""
import math
sd=(.012088+.074948)*160/1000*math.sqrt(1024)/3.92
print('Prior D93 BAN first-flower approx block sd',sd,'(D93 averaged 4 target sets x 40 late slots per thousand)')
print('D19 BASE count ratio sound/flower',63.8/59.8)
for n in [64,96,128,160,192,256]:
    print('n/frame',n,'blocks',n*8,'normal 80% MDE for SD=.17',2.802*.17/math.sqrt(8*n),'trajectories with 64 common per frame',8*n*24+8*16*64, '96 common per frame',8*n*24+8*16*96, '40x8xn', n*8*40, 'free tokens',8*n*24*80)
