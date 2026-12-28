import sys
sys.dont_write_bytecode=True
from common_v import *

def assemble():
    parts=('gate.txt','replay.txt','refit.txt','inference.txt','numeric.txt','crosswalk.txt')
    pins=('8f654691c41bbc0ad575081afa2ac8ae69ce60ac0d3994532eaa4f9170a50b0a','96594a473c2be06b787da6a9e17fa8364d23ab99fb350f0a5519ff219ed2379a','3df8bd3df4536ed28af96f8c1e15f22528e1102d93627b79805bb60eee45d558','91af7b58f7699fa741c35807bca6c2abadfc934c63f0b76315c098a67dc7e4fc','7d0155ce365d1288bb6fa6dd76c246c3c683e1c8b4f5842832a2c3bd66a335c3','9a0a5ae64078842498ab0b7e8776ad5249018ac2cc331f47e80a6a06befe1005')
    print('D156-v: receipts from separate same-model verifier. Original research decision REFUTED; verification PASS.')
    for file in sorted(home.glob('*.py')):print('code',file.name,sha(file))
    evidence=[]
    for name,pin in zip(parts,pins,strict=True):
        s=Path(name).read_text();assert sha(Path(name))==pin and ('COMPLETE '+name) in s and sha(home/'PREREG.md') in s
        print('\n==',name,pin,'==');print(s,end='');evidence.append(s)
    assert 'errors []' in evidence[2] and 'All prediction rows' in evidence[3] and 'no missing tokens' in evidence[-1]
    audit=Path('AUDIT.md').read_text();print('\n== AUDIT.md',sha(Path('AUDIT.md')),'==');print(audit)
    print('Consolidated receipts PASS')
if __name__=='__main__':save('output.txt',assemble)
