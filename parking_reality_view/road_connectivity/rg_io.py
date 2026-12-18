from pathlib import Path
import hashlib,json,os,subprocess
from PIL import Image
import numpy as np
P=Path(__file__).resolve().parent;O=P.parent/'reports/road-connectivity';D=Path(os.environ['LOCALAPPDATA'])/'ParkingRoadConnectivityRGC01';DATA=Path(os.environ.get('RGC01_DATA',D/'segnet-tutorial'));REV='bb68b64e72cb004b3ed927fee0f5624dd8097498';SREV='de01bae28967510f9ddd496c60a969357195400c';MODEL=Path(os.environ.get('RGC01_MODEL',Path.home()/'.cache/huggingface/hub/models--nvidia--segformer-b2-finetuned-ade-512-512/snapshots'/SREV));MASK=D/'frozen'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_bytes((json.dumps(x,sort_keys=True,separators=(',',':'))+'\n').encode())
def files(which):
 assert which in ('test','testannot');assert subprocess.check_output(['git','-C',str(DATA),'rev-parse','HEAD']).decode().strip()==REV
 ls=subprocess.check_output(['git','-C',str(DATA),'ls-tree','-r',REV,'--','CamVid/'+which]).decode().splitlines();res=[]
 for l in ls:
  meta,n=l.split('\t');p=DATA/n;raw=p.read_bytes();assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\x00'+raw).hexdigest()==meta.split()[2];res.append(p)
 assert len(res)==233;return res

