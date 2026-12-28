# Planning arithmetic only, no data or model imports.
import math
for n in (64,256,384):
    print(n,'95% halfwidth at SD 1',1.96/math.sqrt(n),'80% mde@5%',(1.96+.84)/math.sqrt(n))
print('OR',math.exp(.25),'null',3/64,'D91',91000001+255,'D53',53000001+289999)
