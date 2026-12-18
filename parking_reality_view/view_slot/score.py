from pathlib import Path
import os,json,hashlib
from tally import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/view-slot';S=Path(os.environ['LOCALAPPDATA'])/'ParkingViewSlot20261218'
def wr(n,q):(O/n).write_text(json.dumps(q,indent=1)+'\n','utf8',newline='\n')
def main():
 b=(S/'frozen.json').read_bytes();seal=json.loads((S/'seal.json').read_bytes());assert hashlib.sha256(b).hexdigest()==seal['raw'];rr=json.loads(b);d=dict(banks=[],thresholds=rr['thresholds'],code=seal['code'],decisions=0)
 for bank in rr['banks']:
    t={g:{m:[0,0,0] for m in METHODS} for g in STAGES}
    for g,truth,pred in bank:
        assert pred[3] in (-1,pred[1]) and (pred[3]<0 or pred[3]==pred[2]);assert pred[0] in range(3)
        for m,v in zip(METHODS,pred):t[g][m][2 if v==-1 else 0 if v==truth else 1]+=1;d['decisions']+=1
    for g in STAGES:
        sub=[(truth,v) for st,truth,v in bank if st==g]
        for j,m in enumerate(METHODS):
            vals=[v[j] for _,v in sub];ok=sum(v[j]==t0 and t0>=0 for t0,v in sub);ab=vals.count(-1);assert t[g][m]==[ok,len(vals)-ok-ab,ab]
    d['banks'].append(t)
 wr('measurements.json',d);wr('summary.json',calc(d));print(calc(d))
if __name__=='__main__':main()

