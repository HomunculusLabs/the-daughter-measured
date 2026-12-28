# Planning arithmetic only. No model access.
from math import sqrt
for n in (1536,2048,3072,6144,16384,24576,32768):
    print(n,'steps',80*n,'expected exceptions if old rates',n*5/12000,n*344/12000,'zero upper 95%',1-0.05**(1/n),'worst common direct SE',sqrt(0.25/n))
print('trajectory steps',80*(2*1536*2 + 2*3072 + 6144 + 16384),'total with lookahead',80*(2*1536*2 + 2*3072 + 6144 + 16384)+79*16384)
print('search step budget',1+190+190**2+2*(190+190**2)+2*32*48*76+32*48)
