import sys
sys.dont_write_bytecode=True
from analyze import icheck, weights
icheck()
print('end weights',weights())
