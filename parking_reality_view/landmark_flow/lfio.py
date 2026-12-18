from pathlib import Path
import sys,os,json,re
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'pole_ground_endpoint'));import pgio as pg
from flow import *
D=Path(os.environ['LOCALAPPDATA'])/'ParkingLandmarkFlowLFT01';O=R/'reports/landmark-flow';sha=pg.sha;dump=pg.dump
def priors():
 f=pg.D/'frozen.json';assert sha(f)=='83a768b5196490e9e83aa7c29505d6fd49e5df3e5f3fe982e6ac323ad17c311b';return json.loads(f.read_bytes())
def close(q,r):
 return q is not None and q.stem.split('_')[0]==r.stem.split('_')[0] and 0<int(re.search(r'(\d+)$',r.stem)[1])-int(re.search(r'(\d+)$',q.stem)[1])<=30

