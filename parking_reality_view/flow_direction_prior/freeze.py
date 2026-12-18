from fd_io import *
def main():
 STORE.mkdir(parents=True,exist_ok=True);checks={}
 for n in TEST:
    s,t,xy,_,tr=base(n);end=len(s.x)-1;b,q=historical(t,xy,tr,end);out=solve(b,q);rows=np.array([v[0] for v in out],int);k=np.array([v[1] for v in out],int);pv=np.array([v[2] for v in out],float).reshape(-1,4,2)
    assert all(r[0]+10<end//2 for r in b) and all(t[i]>=end//2 and t[i]+10<=end for i in rows)
    args=dict(i=rows,k=k,delta=pv)
    if path(n).exists():
        with np.load(path(n)) as zz:assert all(np.array_equal(v,zz[h]) for h,v in args.items())
    else:np.savez_compressed(path(n),**args)
    checks[n]=dict(inputs=len(t),bank=len(b),queries=len(q),hash=sha(path(n)));print('forecast sealed',n,len(b),len(q),flush=True)
    del s,t,xy,tr;import gc;gc.collect()
 put(STORE/'seal.json',dict(records=checks,code={f:sha(P/f) for f in ('PROTOCOL_ko.md','fd_io.py','flow.py','freeze.py')}))
if __name__=='__main__':main()
