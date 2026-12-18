from pathlib import Path
import os,json,hashlib
from slq_stats import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/split-landmarks';S=Path(os.environ['LOCALAPPDATA'])/'ParkingSplitLandmarks20261218'
def cut(v,lo,margin):
 val=max(v);return v.index(val) if val>=lo and sum(x>val-margin for x in v)==1 else -1
def again(vote):
 arr=[[max(v[t] for v in e) for e in vote] for t in range(4)];l,r=[cut(v,2,1) for v in arr[2:]];return [arr[0].index(max(arr[0])),cut(arr[1],5,2),l if l==r else -1]
def main():
 b=(S/'frozen.json').read_bytes();seal=json.loads((S/'seal.json').read_bytes());assert hashlib.sha256(b).hexdigest()==seal['raw'];rr=json.loads(b);d=dict(banks=[],code=seal['code'],cohort=rr['counts'],checks=0)
 for bank in rr['banks']:
    t={g:{m:[0,0,0] for m in METHODS} for g in STAGES}
    for g,truth,pred,votes in bank:
        assert again(votes)==pred[1:];d['checks']+=1
        for m,v in zip(METHODS,pred):t[g][m][2 if v<0 else 0 if v==truth else 1]+=1
    d['banks'].append(t)
 for name,t in [('measurements',d),('summary',calc(d))]:(O/(name+'.json')).write_text(json.dumps(t,indent=1)+'\n','utf8',newline='\n')
 print(calc(d))
if __name__=='__main__':main()

