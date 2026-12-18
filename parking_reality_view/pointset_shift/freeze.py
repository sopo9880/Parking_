from ps_io import *
def field():
 from adapter import read_existing
 pp,n=read_existing(Path(os.environ['LOCALAPPDATA'])/'ParkingMovingCount/aisle/detections.jsonl');pool={k:[0,0] for k in METH};num=0
 for bx in pp:
    t=bx[:,0].astype(int);x=(bx[:,1:3]+bx[:,3:5])/2
    for h in range(n//2+5,n,35):
        z=estimate(x[t==h-5],x[t==h]);num+=1
        for k,v in zip(METH,z):
            if np.isfinite(v).all():pool[k][0]+=1;pool[k][1]+=int(np.linalg.norm(v)>=2)
 return dict(pairs=num,panels=len(pp),pooled=pool,has_reference=False)
def main():
 STORE.mkdir(parents=True,exist_ok=True);ss={}
 for n in TEST:
    result=[]
    for h,j,a,b,ca,cb,ax,dyn,u in pairs(n):
        result.append([estimate(a,b),estimate(a,b+u),estimate(a[dyn[ca]],b[dyn[cb]])])
    data=np.array(result)
    if path(n).exists():
        with np.load(path(n)) as prev:assert np.array_equal(data,prev['pred'],equal_nan=True)
    else:np.savez_compressed(path(n),pred=data)
    ss[str(n)]=sha(path(n));print('sealed',n,len(data),flush=True)
 put(STORE/'seal.json',dict(inputs=ss,field=field(),code={v:sha(P/v) for v in ('PROTOCOL_ko.md','shift_math.py','ps_io.py','freeze.py')}))
if __name__=='__main__':main()

