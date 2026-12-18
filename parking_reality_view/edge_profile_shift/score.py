from ep_io import *
from ep_stats import calc
from collections import defaultdict,Counter
EXPECTED={'N':[0,0],'P':[16,-8],'H':[7,-11],'F':[0,0],'B':[-12,8],'equiv':[16,-8]}
def new():return dict(ok=0,ans=0,count=0)
def main():
 s=read(STORE/'seal.json');wp=STORE/'decisions.json';assert sha(wp)==s['hash'];data=read(wp);z={st:defaultdict(lambda:{k:new() for k in METH}) for st in ('CNR','NDIS')};ck=0;sizes=Counter()
 for rec in data:
    arms=rec['ans'];site=rec['stage'];sizes[str(rec['bytes'])]+=1;shape=rec['shape'];assert rec['bytes']==sum(v//4 for v in shape)
    vis={a:v for a,v in arms.items() if a not in ('native','added')}
    if 'native' in arms:
        vis['equiv']={k:None if arms['native'][k] is None or arms['added'][k] is None else (np.array(arms['added'][k])-arms['native'][k]) for k in METH}
    for a,ms in vis.items():
        for k,q in ms.items():
            tt=z[site][a][k];tt['count']+=1
            if q is None:continue
            q=np.asarray(q,float);assert np.isfinite(q).all();tt['ans']+=1
            if a in EXPECTED:
                d=q-EXPECTED[a];direct=np.hypot(*d);assert abs(direct*direct-float(d@d))<1e-6;ck+=1;tt['ok']+=int(direct<=2+1e-9)
 d=dict(by=z,size_counts=dict(sizes),distance_checks=ck);put(OUT/'measurements.json',canonical(d));put(OUT/'summary.json',canonical(calc(d)));put(OUT/'method-seal.json',canonical(dict(code=s['code'])));print('done',ck,sizes,calc(d)['criteria'])
if __name__=='__main__':main()

