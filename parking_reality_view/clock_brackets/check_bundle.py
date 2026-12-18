"""Integrity of public artifacts; never request remote data or private records."""
from pathlib import Path
import json,hashlib,sys
from summary import summary,OUT
SRC=Path(__file__).resolve().parent;ROOT=SRC.parent.parent
for stage in ('dev','test','june'):
    z=summary(stage);assert z==json.loads((OUT/(stage+'-summary.json')).read_text())
    post=json.loads((OUT/(stage+'-diagnostic.json')).read_text());assert post['mismatches']==0 and post['rechecked_decisions']==z['full_decisions']
paths=sorted([p for root in (SRC,OUT) for p in root.iterdir() if p.is_file() and p.name!='sha256sums.txt'],key=lambda p:p.relative_to(ROOT).as_posix())
def digest(p):
    b=p.read_bytes() if p.suffix in ('.mp4','.png') else p.read_bytes().replace(b'\r\n',b'\n')
    return hashlib.sha256(b).hexdigest()
manifest=''.join(f'{digest(p)}  {p.relative_to(ROOT).as_posix()}\n' for p in paths)
if '--write' in sys.argv:(OUT/'sha256sums.txt').write_text(manifest,encoding='utf-8')
else:assert (OUT/'sha256sums.txt').read_text(encoding='utf-8')==manifest
print(len(paths)+1,'files',summary('test')['criteria'])
