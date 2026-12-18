from pathlib import Path
import os,sys,json,hashlib
P=Path(__file__).resolve().parent;ROOT=P.parent;O=ROOT/'reports'/'error-review-replication';S=Path(os.environ.get('ERR01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingErrorReviewReplication01'));S.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/'observation_map'))
from io_public import inventory,group,canonical,sha,put,LAB
def subset():
 rows=inventory();g={}
 for i,r in enumerate(rows):g.setdefault(group(r),[]).append((sha(('ERR01:'+r['pixel']).encode()),i))
 sel={g0:[i for _,i in sorted(ll)[:24]]for g0,ll in g.items()};assert len(sel)==12 and all(len(li)==24 for li in sel.values())
 return rows,sel
def code():return {n:sha((P/n).read_bytes())for n in ('err_common.py','fit_source.py','target_gpu.py','seal_target.py','score.py','err_stats.py')}
