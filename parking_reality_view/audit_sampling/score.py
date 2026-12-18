from source import *
from design import estimates
from fas_stats import calc
def main():
    s=json.loads((STORE/'seal.json').read_bytes());b=(STORE/'rank.json').read_bytes();assert sha(b)==s['ranking'] and all(sha((P/k).read_bytes())==v for k,v in s['code'].items());r=json.loads(b);data=source(True);by={}
    for i,(k,y) in enumerate(sorted(data.items())):
        rr=r[k];assert sorted(rr)==list(range(len(y)));m={a:estimates(y,rr,a,115951+100*i+j) for j,a in enumerate('UERTS' if k=='field' else 'UERT')};by[k]=dict(N=len(y),m=m);print('estimated',k,len(y),flush=True)
    d=dict(data=by,code=s['code'],reps=5000,audits=18);q=calc(d);put(OUT/'measurements.json',d);put(OUT/'summary.json',q);print(json.dumps(q),flush=True)
if __name__=='__main__':main()

