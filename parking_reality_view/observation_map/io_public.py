from pathlib import Path
import sys,os,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports'/'observation-map'
STORE=Path(os.environ.get('OM01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingObservationMap20261218'))
sys.path[:0]=[str(ROOT/'boundary_sketch'),str(ROOT/'vehicle_masks')]
from corpus import LAB,SRC,RAW,photosig,add
sys.path.insert(0,str(LAB/'deps'))
def sha(x):return hashlib.sha256(x).hexdigest()
def canonical(a):return (json.dumps(a,sort_keys=True,separators=(',',':'))+'\n').encode()
def put(p,b):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        if p.read_bytes()!=b:raise RuntimeError('changed frozen record: '+p.name)
    else:p.write_bytes(b)
def inventory():
    raw=(SRC/'public-private.json').read_bytes();assert sha(raw)==RAW['public'][1]
    rows=[r for r in json.loads(raw) if r['source'] in ('cnr','pk_camera') or r['source']=='ndis' and not r['key'].startswith('test/')]
    photosig(rows);return rows
def group(r):
    if r['source']=='cnr':return 'cam'+r['key'].split('/')[0]
    if r['source']=='ndis':return 'day' if r['key'].startswith('train/') else 'night'
    return 'ufpr05'
def stage(r):
    g=group(r)
    if g in ('day','night'):return 'eval'
    if g=='ufpr05' or int(r['pixel'][:8],16)%8!=1:return None
    return 'dev' if g=='cam1' else 'eval'
def pp(i):return STORE/f'{i:04d}.json'

