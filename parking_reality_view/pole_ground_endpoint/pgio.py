from pathlib import Path
import sys,os,json
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'street_pole_transfer'));import spio as sp
from endpoints import *
from PIL import Image
D=Path(os.environ['LOCALAPPDATA'])/'ParkingPoleGroundEndpointPGE01';O=R/'reports/pole-ground-endpoint';sha=sp.sha;dump=sp.dump
def source():
 f=sp.D/'frozen.json';assert sha(f)=='9cb0537767a3b4b6e7ab2192c22ac46600a8f433562d015bc2aba865b0cb126f';return json.loads(f.read_bytes())

