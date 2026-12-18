from pathlib import Path
import sys,os,json,hashlib
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'road_connectivity'));import rg_io as rg
import numpy as np
from PIL import Image
from upright import *
D=Path(os.environ['LOCALAPPDATA'])/'ParkingUprightSupportUPS01';O=R/'reports/upright-support';sha=rg.sha;dump=rg.dump
def saved():
 seal=rg.D/'seal.json';assert sha(seal)=='cd269e21c451865a7068713105bdcdbf97afef977acc4e82d801b65de967853d';return json.loads(seal.read_bytes())

