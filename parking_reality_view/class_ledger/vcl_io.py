import sys,os,json,zipfile
from pathlib import Path
from io import BytesIO
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'geometry_swap'));from gs_io import YWEIGHT,PIN,IMG,LAB,sha,check,dump,image,targets
D=Path(os.environ['LOCALAPPDATA'])/'ParkingClassLedgerVCL01';O=R/'reports/class-ledger'
def buses(z,c,i):
 n=f'bounding_boxes_EPFL_cross/gt_files242_bus/visible_frame/det_frame{i}_cam{c}.txt'
 try:b=z.read(n)
 except KeyError:return []
 return np.loadtxt(BytesIO(b),ndmin=2).reshape(-1,4).tolist()

