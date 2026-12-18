from pathlib import Path
import os,sys,json,hashlib
P=Path(__file__).resolve().parent;ROOT=P.parent;sys.path.insert(0,str(ROOT/'observation_map'))
from io_public import inventory,canonical,put,SRC,RAW
from data import WEIGHTS,fixed,fetch
ST=Path(os.environ.get('PXC01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingPanelContext20261218'));OUT=ROOT/'reports/panel-context'
def sha(b):return hashlib.sha256(b).hexdigest()
def split():
 rows=inventory();co=[]
 def vals(tag,which):return sorted([i for i,r in enumerate(rows) if r['source']==tag and which(r)],key=lambda i:rows[i]['pixel'])
 cnr=[vals('cnr',lambda r:r['key'].startswith(str(c)+'/')) for c in range(2,10)];uf=vals('pk_camera',lambda r:True);nd=[vals('ndis',lambda r:r['key'].startswith(z)) for z in ('train/','validation/')]
 for t in range(36):
    base=[cnr[t%8][t//8],uf[t],nd[t%2][t//2]];co.append([base[(s-t)%3] for s in range(3)])
 assert len({rows[i]['pixel'] for a in co for i in a})==108;return rows,co

