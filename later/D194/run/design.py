import math
for n in (768,1024):
    print('n',n,'normal 5% two-sided 80% power')
    for name, sd in [('prior balanced pp',0.36907), ('assumed error pp',.20), ('assumed paired difference pp',.25),('assumed MAE skill pp',1.5),('assumed absolute later key gap',0.5)]:
        print(name, 'sd',sd,'SE %.6f MDE %.6f halfwidth %.6f'%(sd/math.sqrt(n),2.8*sd/math.sqrt(n),1.96*sd/math.sqrt(n)))
print('paired t',1+5+8+24+6+16+9,'q',1+5+8+24+4,'p',1+5+4,'or',1+5+4+24,'source non-X needed',5+6+24+4+16)
