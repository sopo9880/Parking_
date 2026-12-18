from fd_io import *
from fd_stats import calc
import math
def angle(a,b):
    if np.linalg.norm(a)<1e-10:return 180.
    x=math.degrees(math.atan2(abs(a[0]*b[1]-a[1]*b[0]),float(a@b)));q=np.degrees(np.arccos(np.clip((a@b)/(np.linalg.norm(a)*np.linalg.norm(b)),-1,1)));assert abs(x-q)<2e-5;return x
def main():
 seal=read(STORE/'seal.json');assert all(sha(P/f)==h for f,h in seal['code'].items());d={'scenes':{},'endpoint_checks':0,'angle_checks':0}
 for n in TEST:
    case=seal['records'][str(n)];assert sha(path(n))==case['hash'];s,t,xy,col,tr=base(n);qt,qp,qc=observe(s,n,'Q',evaluation=True);arr=np.full_like(s.x,np.nan);arr[qt,qc]=qp
    with np.load(path(n)) as zz:rows,ns,vv=[zz[x] for x in ('i','k','delta')]
    st={k:dict(n=0,e=0.,moving=0,h=0,turn=0,ht=0) for k in 'CAFM'};valid=sup=0
    for j,w,mth in zip(rows,ns,vv,strict=True):
        tm=t[j];v=col[j];now,then,prev=arr[tm,v],arr[tm+10,v],arr[tm-5,v]
        if not np.isfinite(then).all():continue
        assert np.all(np.isfinite(now)) and np.array_equal(mth[3],(mth[0]+mth[2])*.5);valid+=1;sup+=int(w>=2)
        if w<2:assert np.array_equal(mth[0],mth[2])
        truth=then-now;moving=np.linalg.norm(truth)>=2;turn=moving and np.isfinite(prev).all() and np.linalg.norm(now-prev)>=2 and angle(now-prev,truth)>=30
        for k,dt in zip('CAFM',mth,strict=True):
            z=st[k];off=(xy[j]+dt)-then;e=math.hypot(*off);assert abs(e-np.linalg.norm(dt-(then-xy[j])))<1e-8;d['endpoint_checks']+=1;z['n']+=1;z['e']+=e
            if moving:
                hit=int(angle(dt,truth)<=20+1e-9);z['moving']+=1;z['h']+=hit;z['turn']+=int(turn);z['ht']+=int(turn)*hit;d['angle_checks']+=1
    st.update(predictions=len(rows),no_future=len(rows)-valid,supported=sup,bank=case['bank'],observations=case['inputs']);d['scenes'][str(n)]=st;print('scored',n,st['M']['n'],st['M']['turn'],flush=True)
    del arr,s,t,xy,col,tr;import gc;gc.collect()
 z=calc(d);put(OUT/'measurements.json',d);put(OUT/'summary.json',z);put(OUT/'method-seal.json',dict(code=seal['code']));print('RESULT',z,flush=True)
if __name__=='__main__':main()
