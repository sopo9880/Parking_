from pathlib import Path
import sys,json,hashlib
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/union-instance-recovery';sys.path.insert(0,str(R/'local_mask_overlap'))
from bench import getbins,canvas
from membership import *
def wr(p,x):p.write_bytes((json.dumps(x,allow_nan=False,separators=(',',':'),sort_keys=True)+'\n').encode())
def main():
 cv2.setNumThreads(1);ds=getbins();sets={}
 for g,ls in ds.items():
    c=Counter()
    for i,rows in enumerate(ls):
       for _,items,sz in rows:
          ms=[canvas(m,sz) for m in items];c.update(measure(ms,sz))
       if (i+1)%12==0:print(g,i+1,'/',len(ls),flush=True)
    c['packets']=len(ls);sets[g]=dict(c)
 d=dict(sets=sets,code={f:hashlib.sha256((P/f).read_bytes()).hexdigest()for f in ('membership.py','study.py')});wr(O/'measurements.json',d);wr(O/'summary.json',dict(criteria=verdict(d)));print(verdict(d),flush=True)
if __name__=='__main__':main()

