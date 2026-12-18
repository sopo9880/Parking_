from pathlib import Path
import os,json,hashlib,itertools
from cluster import metrics
from uv_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/view-discovery';S=Path(os.environ['LOCALAPPDATA'])/'ParkingViewDiscovery20261218'
def independent(a,tri):
 n=len(a);sets=[{i} for i in range(n)]
 for i,j in itertools.combinations(range(n),2):
    if not a[i][j] or tri and not any(a[i][k] and a[k][j] for k in range(n)):continue
    b=next(x for x in sets if i in x);c=next(x for x in sets if j in x)
    if b!=c:sets.remove(c);b.update(c)
 return {frozenset(v) for v in sets if len(v)>=3}
def main():
 data=(S/'private-evidence.json').read_bytes();s=json.loads((S/'private-seal.json').read_bytes());assert hashlib.sha256(data).hexdigest()==s['hash'];cases=[];checks=0
 for b in json.loads(data):
    t=b['truth'];rare=2 if b['case']=='rare' else None;ms={}
    for m,y in b['pred'].items():
        if m!='F':assert independent(b['graph'],m=='T')=={frozenset(i for i,k in enumerate(y) if k==j) for j in set(y) if j>=0}
        v=metrics(y,t,rare);p=list(itertools.combinations(range(len(t)),2));same=lambda i,j:y[i]==y[j] and y[i]>=0
        assert v['correct']==sum(same(i,j) and t[i]==t[j] for i,j in p);assert v['false']==sum(same(i,j) and t[i]!=t[j] for i,j in p);assert v['truth']==sum(t[i]==t[j] for i,j in p);checks+=len(p);ms[m]=v
    cases.append(dict(tag=b['tag'],case=b['case'],methods=ms))
 for n,a in [('measurements',dict(code=s['code'],cases=cases,checks=checks)),('summary',calc(cases))]:(O/(n+'.json')).write_text(json.dumps(a,indent=1)+'\n','utf8',newline='\n')
 print(calc(cases));print([(b['tag'],b['case'],b['methods']['T']) for b in cases])
if __name__=='__main__':main()

