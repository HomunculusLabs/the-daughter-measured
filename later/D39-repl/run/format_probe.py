import gzip
from pathlib import Path
for label in ['intact','census']:
    f=Path('../20261224-wave5-D39')/f'corpus-{label}.txt.gz'
    b=gzip.decompress(f.read_bytes()).decode()
    print(f, 'chars',len(b),'newlines', b.count('\n'), 'samples',repr(b[:225]),repr(b[-12:]))
