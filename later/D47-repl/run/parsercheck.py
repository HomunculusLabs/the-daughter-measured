import sys
sys.dont_write_bytecode=True
import torch
torch.set_num_threads(1)
import registers as r
for x in ('~  月 雨。你？ 風， 君！~花\n我你。~春','~~ ~~。 \n~我月~'):
    print(list(enumerate(x)),list(r.parse(x)))
    print(r.one(x)[0])
r.parsecheck()
