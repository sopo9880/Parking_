from pathlib import Path
import sys,os,hashlib,json
P=Path(__file__).resolve().parent;ROOT=P.parent;sys.path.insert(0,str(ROOT/'motion_sign'))
from corpus import load_scene,observe,fingerprint,TEST
from flow import *
LAB=Path(os.environ['LOCALAPPDATA']);os.environ.setdefault('MS_STORE',str(LAB/'ParkingMotionSign20261217'));MS=Path(os.environ['MS_STORE']);STORE=Path(os.environ.get('FDP01_STORE',LAB/'ParkingFlowDirectionPrior20261218'));OUT=ROOT/'reports/flow-direction-prior'
def put(p,d):
 b=(json.dumps(d,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n').encode();p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():assert p.read_bytes()==b
 else:p.write_bytes(b)
def read(p):return json.loads(p.read_bytes())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def base(n):
 s=load_scene(n);old=read(MS/f'seal-{n:02}.json');assert old['pins']==s.files;t,xy,cols=observe(s,n,'N',evaluation=True);assert old['arms']['N']['input']==fingerprint(t,xy)
 with np.load(MS/f'read-{n:02}-N.npz',allow_pickle=False) as z:tr=z['tr'];assert old['arms']['N']['output']==fingerprint(tr,z['sign'])
 return s,t,xy,cols,tr
def path(n):return STORE/f'{n:02}.npz'
