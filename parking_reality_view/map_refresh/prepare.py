from pathlib import Path
import json,hashlib,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'observation_map'))
from io_public import *
from predict import render
from core import areas
OUT2=ROOT/'reports'/'map-refresh';LOCAL=Path(os.environ.get('MR01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingMapRefresh20261218'))
def build():
 rows=inventory();h={'H':hashlib.sha256()};digest=hashlib.sha256();ns={};n=0
 for i,r in enumerate(rows):
    o=json.loads((LAB/'public'/f'{i:04d}-0.json').read_bytes());assert (o['index'],o['pixel'],o['part'])==(i,r['pixel'],0)
    add(h,o['out'],bytes.fromhex(r['pixel']))
    if r['source']!='cnr':continue
    cam,day,minute=r['key'].split('/');ar=areas(r['size']);v=np.array(render(o['out']['masks']['H'],r['size']))
    states=np.where(10*v>=3*ar,1,np.where(5*v<ar,0,2)).tolist()
    b=canonical([cam,day,int(minute),states]);put(LOCAL/f'{i}.json',b);digest.update(hashlib.sha256(b).digest());ns[cam]=ns.get(cam,0)+1;n+=1
 hh=h['H'].hexdigest();assert hh==json.loads((ROOT/'reports'/'vehicle-masks'/'public-fingerprints.json').read_bytes())['methods']['H']
 seal=dict(h=hh,sha=digest.hexdigest(),frames=n,per_camera=ns);put(OUT2/'seal.json',canonical(seal));print(seal)
if __name__=='__main__':build()

