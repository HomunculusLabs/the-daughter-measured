"""Separately repeat only the study-specific floating-point gate measurements.
This is not the source of any rescored pair in replay.py or audit.py.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json, io, contextlib, importlib.util, types, hashlib
import torch as t
study=Path('../20261227-burn-D113')
script=study/'analyze.py'
assert hashlib.sha256(script.read_bytes()).hexdigest()=='5e776bd0ea23af682e078cc1abfb973b40608b42aa538a00be5f94db111accba'
spec=importlib.util.spec_from_file_location('parent_gates',script)
orig=importlib.util.module_from_spec(spec);spec.loader.exec_module(orig)
@t.inference_mode()
def run():
    m=orig.load(threads=1);engine=orig.Local(m);raw=(study/'output.txt').read_text()
    corpus=[json.loads(line)['text'] for line in (study/'holdout.jsonl').open()]
    worst=0.;ct=0
    for start in range(0,2048,64):
        tokens=engine.sample(1132727001+start,64)
        assert [m.decode(row) for row in tokens.tolist()]==corpus[start:start+64]
        if start==0:
            out=io.StringIO();meaning=(m.W['input.meaning']@m.W['descriptors']).T
            with contextlib.redirect_stdout(out):orig.local_gates(m,engine,types.SimpleNamespace(parts=t.stack([meaning,m.W['input.word'].T],dim=1)))
            assert out.getvalue() in raw;print(out.getvalue(),end='')
        ref=m.forward(tokens[:,:-1]).exp();worst=max(worst,float((ref-engine.prob).abs().max()));ct+=ref.shape[0]*ref.shape[1]
    line=f'Gate stock forward across {ct} prediction sites max abs probability error {worst:.3g}'
    print(line);assert line in raw and worst<1e-9
    print('Study code gate-only rerun, all saved texts reproduced; no saved aggregates used.')
with open('gates.log','w',buffering=1) as out,contextlib.redirect_stdout(out):run()
