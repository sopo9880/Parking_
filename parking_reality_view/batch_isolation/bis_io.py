from pathlib import Path
import os,sys,json,hashlib
P=Path(__file__).resolve().parent;ROOT=P.parent;sys.path.insert(0,str(ROOT/'panel_context'));import px_io as prior
from px_io import canonical,put,sha,fixed,fetch,SRC,RAW,WEIGHTS,split
from data import source
from layout import fit,grid,corner,recover
ST=Path(os.environ.get('BIS01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingBatchIsolation20261218'));OUT=ROOT/'reports/batch-isolation'
def legacy(j,rows,idx,seal):
 b=(prior.ST/(str(j)+'.json')).read_bytes();assert sha(b)==seal['packets'][j];z=json.loads(b);assert z['ids']==[rows[i]['pixel'] for i in idx];return z['panels']

