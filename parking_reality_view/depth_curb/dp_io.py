from pathlib import Path
import os,sys,json,subprocess,hashlib
from PIL import Image
import numpy as np
P=Path(__file__).resolve().parent;O=P.parent/'reports/depth-curb';sys.path.insert(0,str(P.parent/'road_connectivity'));from rg_io import DATA,REV,MODEL,sha,dump
DR='5426e4f0f36572d16453bbda7a8389317b1bef99';DEPTH=Path(os.environ.get('DPC01_DEPTH',Path.home()/'.cache/huggingface/hub/models--depth-anything--Depth-Anything-V2-Small-hf/snapshots'/DR));D=Path(os.environ['LOCALAPPDATA'])/'ParkingDepthCurbDPC01';MASK=D/'frozen'
def inputs(kind):
 assert kind in ('val','valannot');out=[];ls=subprocess.check_output(['git','-C',str(DATA),'ls-tree','-r',REV,'--','CamVid/'+kind]).decode().splitlines()
 for l in ls:
  a,b=l.split('\t');p=DATA/b;raw=p.read_bytes();assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\x00'+raw).hexdigest()==a.split()[2];out.append(p)
 assert len(out)==101;return out

