from pathlib import Path
import sys,json,os,hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'observation_map'))
from io_public import canonical,inventory,group,put,sha,LAB,SRC
sys.path.insert(0,str(HERE))
from batch_core import select
STORE=Path(os.environ.get('TB01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingTripleBatch20261218'))
OUT=ROOT/'reports/triple-batch'
def packet(i):return STORE/'pred'/f'{i:04d}.json'
def timing(i):return STORE/'time'/f'{i:04d}.json'
def seal(rows):
    h=hashlib.sha256();t=hashlib.sha256()
    for i,(_,_,ids) in enumerate(select(rows)):
        raw=packet(i).read_bytes();td=timing(i).read_bytes();b=json.loads(raw);assert [rows[j]['pixel'] for j in ids]==b['pixels'] and set(b['arms'])==set('SQBA') and all(len(v)==3 for v in b['arms'].values())
        assert all(len(j)==4 for j in json.loads(td))
        h.update(hashlib.sha256(raw).digest());t.update(hashlib.sha256(td).digest())
    return {'predictions':h.hexdigest(),'timings':t.hexdigest(),'groups':60,'images':90,'code':{f:sha((HERE/f).read_bytes()) for f in ('PROTOCOL_ko.md','batch_core.py','batch_data.py','infer.py')}}

