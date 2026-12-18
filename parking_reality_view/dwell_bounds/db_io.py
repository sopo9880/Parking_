from pathlib import Path
import sys,os,json,hashlib
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent/'motion_sign'));os.environ.setdefault('MS_STORE',str(Path(os.environ['LOCALAPPDATA'])/'ParkingMotionSign20261217'))
from corpus import load_scene,TEST,AM,PM
from dwell import *
S=Path(os.environ['LOCALAPPDATA'])/'ParkingDwellBounds20261218';OUT=P.parent/'reports/dwell-bounds'
def wr(p,o):
 p.parent.mkdir(exist_ok=True,parents=True);b=(json.dumps(o,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n').encode()
 if p.exists():assert p.read_bytes()==b
 else:p.write_bytes(b)
 return hashlib.sha256(b).hexdigest()
def data(n):
 raw,static,h=load_scene(n,need_reference=True);old=json.loads((Path(os.environ['MS_STORE'])/f'seal-{n:02}.json').read_bytes());assert old['pins']==h;return raw[:,:,:2],static

