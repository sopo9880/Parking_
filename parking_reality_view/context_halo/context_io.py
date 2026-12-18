import sys,os,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'observation_map'))
from io_public import inventory,group,sha,put,canonical,LAB,SRC
sys.path.insert(0,str(HERE))
STORE=Path(os.environ.get('CH01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingContextHalo20261218'))
NR=Path(os.environ.get('NR01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingNativeResolution20261218'))
OUT=ROOT/'reports/context-halo'
def keep(r):
    x=int(r['pixel'][:8],16)
    return r['source']=='ndis' or r['source']=='cnr' and group(r)!='cam1' and x%32==3 or r['source']=='pk_camera' and x%4==0
def packet(i):return STORE/'pred'/f'{i:04}.json'
def timing(i):return STORE/'time'/f'{i:04}.json'
def seal(rows):
    d=hashlib.sha256();n=0
    for i,r in enumerate(rows):
        if not keep(r):continue
        b=packet(i).read_bytes();a=json.loads(b);assert a['pixel']==r['pixel'] and a['i']==i and set(a['arms'])=={'C','W'}
        n+=1;d.update(hashlib.sha256(b).digest())
    return {'files':n,'hash':d.hexdigest(),'predictor':{n:sha((HERE/n).read_bytes()) for n in ('PROTOCOL_ko.md','context_io.py','halo.py','infer.py')}}

