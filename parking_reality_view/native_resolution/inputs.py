from pathlib import Path
import sys,os,hashlib,json
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'observation_map'))
from io_public import inventory,group,sha,canonical,put,LAB,SRC
sys.path.insert(0,str(HERE))
STORE=Path(os.environ.get('NR01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingNativeResolution20261218'))
OUT=ROOT/'reports'/'native-resolution'
def selected(rows):
    dev=set(sorted(r['pixel'] for r in rows if group(r)=='cam1')[:8])
    return [(i,r) for i,r in enumerate(rows) if r['source']=='ndis' or r['source']=='cnr' and (r['pixel'] in dev or group(r)!='cam1' and int(r['pixel'][:8],16)%32==2)]
def packet(i):return STORE/'out'/f'{i:04d}.json'
def timing(i):return STORE/'time'/f'{i:04d}.json'
def make_seal(rows):
    d=hashlib.sha256()
    for i,r in selected(rows):
        b=packet(i).read_bytes();a=json.loads(b)
        if a['pixel']!=r['pixel'] or a['i']!=i or set(a['arms'])!={'N','L'}:raise ValueError('prediction keys')
        d.update(hashlib.sha256(b).digest())
    return {'predictions':d.hexdigest(),'photos':len(selected(rows)),'code':{n:sha((HERE/n).read_bytes()) for n in ('PROTOCOL_ko.md','core.py','inputs.py','infer.py')}}

