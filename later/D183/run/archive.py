import sys
sys.dont_write_bytecode=True
from design import *
for name,h in [('analyze.py','aeab0c1dd753831ef5ae22af80b9ea3b539bda8992b53656c87f2b5efe579689'),('output.txt','4030af2e142a49c49d9cfeb7d90b6baf08d4435636920580ca8b5e85aa74c0ac')]:
    assert sha(name)==h
    save('registered/'+name,P(name).read_text()); print(name,h)
