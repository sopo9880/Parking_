"""Offline public bundle integrity. --write is for publication only."""
import hashlib,sys,json
from pathlib import Path
from summary import summaries,OUT
SRC=Path(__file__).resolve().parent;ROOT=SRC.parent.parent
def entries():
    return sorted([p for dr in (SRC,OUT) for p in dr.iterdir() if p.is_file() and p.name!='sha256sums.txt'],key=lambda p:p.relative_to(ROOT).as_posix())
def digest(p):
    data=p.read_bytes()
    if p.suffix not in ('.mp4','.png'):data=data.replace(b'\r\n',b'\n')
    return hashlib.sha256(data).hexdigest()
for s in ('dev','test','june'):
    assert summaries(s)==json.loads((OUT/f'{s}-summary.json').read_text())
names=entries()
manifest=''.join(f'{digest(p)}  {p.relative_to(ROOT).as_posix()}\n' for p in names)
dest=OUT/'sha256sums.txt'
if '--write' in sys.argv:dest.write_text(manifest,encoding='utf-8')
else:assert dest.read_text(encoding='utf-8')==manifest
print('Public files:',len(names)+1,'primary criteria:',summaries('test')['criteria'])
