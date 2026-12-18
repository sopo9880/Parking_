from kr_io import *
from kr_stats import calc
def off(a,b):
 if np.linalg.norm(a)<1e-10:return 180.
 x=np.degrees(np.arctan2(abs(a[0]*b[1]-a[1]*b[0]),a@b));q=np.degrees(np.arccos(np.clip((a@b)/(np.linalg.norm(a)*np.linalg.norm(b)),-1,1)));assert abs(x-q)<2e-5;return float(x)
def main():
 lock=read(STORE/'seal.json');fd=read(ROOT/'reports/flow-direction-prior/measurements.json');assert sha(STORE/'fit.npz')==lock['fit'] and all(sha(P/k)==v for k,v in lock['code'].items());d=dict(scenes={},train=lock['train'],checks=0,reference_rows=0)
 for n in TEST:
    key=str(n);assert sha(path(n))==lock['predicted'][key];s,t,x,col,tr=base(n);qt,qp,qi=observe(s,n,'Q',evaluation=True);ref=np.full_like(s.x,np.nan);ref[qt,qi]=qp
    with np.load(path(n)) as zz:rows=zz['i'];out=zz['delta']
    st={k:dict(n=0,e=0.,h=0,ht=0,moving=0,turn=0) for k in 'CARKM'};miss=0
    for j,pred in zip(rows,out,strict=True):
        tm=t[j];v=col[j];cur,fut,prev=ref[tm,v],ref[tm+10,v],ref[tm-5,v]
        if not np.isfinite(fut).all():miss+=1;continue
        d['reference_rows']+=1;truth=fut-cur;moving=np.linalg.norm(truth)>=2;turn=moving and np.isfinite(prev).all() and np.linalg.norm(cur-prev)>=2 and off(cur-prev,truth)>=30
        for k,dt in zip('CARKM',pred,strict=True):
            a=st[k];err=math.hypot(*((x[j]+dt)-fut));assert abs(err-np.linalg.norm(dt-(fut-x[j])))<1e-8;a['n']+=1;a['e']+=err;d['checks']+=1
            if moving:
                h=int(off(dt,truth)<=20+1e-9);a['moving']+=1;a['turn']+=int(turn);a['h']+=h;a['ht']+=h*int(turn)
    for k in 'CA':
        for m,a in st[k].items():assert abs(fd['scenes'][key][k][m]-a)<1e-6
    assert miss==fd['scenes'][key]['no_future'];st.update(missing=miss,queries=len(rows));d['scenes'][key]=st
    print('verified',n,st['K']['n'],flush=True);del ref,s,t,x,col,tr;import gc;gc.collect()
 r=calc(d);put(OUT/'measurements.json',d);put(OUT/'summary.json',r);put(OUT/'method-seal.json',dict(code=lock['code']));print('RESULT',r,flush=True)
if __name__=='__main__':main()
