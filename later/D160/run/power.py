from statistics import NormalDist
from math import sqrt
N=NormalDist();z=N.inv_cdf(.975);c=z+N.inv_cdf(.8);ref=19/240
# pilot for a crossed four-reader panel balanced on either-sign exposure
rho=2332/5702
print('Normal planning: 2-sided alpha=0.05, target 80%; z and z-sum',z,c,'old point-change magnitude',ref)
for n in (240,288,320,360,400,480):
 for p,r in ((.2,0),(.2,.4),(.5,0)):
    # n/2 seeds per either-status. pair each arm across displays. estimate changes only in rows with nonidentical displays, possible on both arms.
    unit=2*p*(1-p)*(1-r); h=n//2
    sd=sqrt(unit/h*(1+144/2332))*rho; sd1=sqrt(2*unit/h); sd2=sd1*sqrt(rho**2+(1-rho)**2)
    pow=lambda se: N.cdf(ref/se-z)+N.cdf(-ref/se-z)
    print('n=%d h=%d p=%.2f paired_r=%.2f MDI_pp known_zeros=%.3f (power at 7.92=%.4f) affected_unrestricted=%.3f weighted_unrestricted=%.3f at7.92=%.4f' % (n,h,p,r,100*c*sd,pow(sd),100*c*sd1,100*c*sd2,pow(sd2)))
