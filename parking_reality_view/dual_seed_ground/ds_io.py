from pathlib import Path
import sys,os,json,hashlib,subprocess
import numpy as np
from PIL import Image
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'depth_curb'));from dp_io import DATA,REV,sha,dump,D as OLD
D=Path(os.environ['LOCALAPPDATA'])/'ParkingDualSeedDSG01';O=R/'reports/dual-seed-ground'
def files(phase,labels=False):
 kind='train' if phase=='new' else 'val';kind+='annot' if labels else '';prefix='0006R0_' if phase=='new' else '0016E5_';rows=[]
 for line in subprocess.check_output(['git','-C',str(DATA),'ls-tree','-r',REV,'--','CamVid/'+kind]).decode().splitlines():
  m,s=line.split('\t');p=DATA/s
  if not p.name.startswith(prefix):continue
  raw=p.read_bytes();assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\x00'+raw).hexdigest()==m.split()[2];rows.append(p)
 assert len(rows)==101;return rows
def obs(p,phase):return (D/'inputs' if phase=='new' else OLD/'frozen')/(p.stem+'.npz')

