from sl_io import *
from sl_stats import calc
from collections import defaultdict
GT=dict(N=[0,0],P=[16,-8],F=[0,0],B=[-12,8],eq=[16,-8])
def score(tab,arm,ms):
 checks=0
 for k,v in ms.items():
    z=tab[arm][k];z['count']+=1
    if v is None:continue
    z['ans']+=1
    if arm in GT:
        e=np.asarray(v)-GT[arm];assert abs(float(e@e)-float(np.hypot(*e))**2)<1e-6;z['ok']+=int(float(e@e)<=4);checks+=1
 return checks
def main():
 s=read(STORE/'seal.json');wp=STORE/'decisions.json';assert sha(wp)==s['hash'];data=read(wp);d=dict(by={},checks=0,setup={},sample={})
 for g,r in data.items():
    z=defaultdict(lambda:{k:dict(ok=0,ans=0,count=0) for k in METHODS});d['by'][g]=z;d['setup'][g]=[r['tr'],r['same_st']];d['sample'][g]=r['te']
    for arms in r['cur'].values():
        for a,ms in arms.items():d['checks']+=score(z,a,ms)
    for p,q in r['natural']:d['checks']+=score(z,'eq',{k:None if p[k] is None or q[k] is None else (np.array(q[k])-p[k]) for k in METHODS})
 out=calc(d);put(OUT/'measurements.json',canonical(d));put(OUT/'summary.json',canonical(out));put(OUT/'method-seal.json',canonical(dict(code=s['code'])));print('done',d['checks'],out['criteria'])
if __name__=='__main__':main()

