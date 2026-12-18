from kr_io import *
def main():
 xs=[];ys=[];ws=[];train={}
 for n in DEV:
    t,x,tr=devbase(n);r=list(stream(t,x,tr));a,b=np.array([l[1] for l in r]),np.array([l[-1] for l in r]);aa,bb=mirror(a,b);xs.extend([a,aa]);ys.extend([b,bb]);ws.extend([np.full(len(a),.5/len(a))]*2);train[str(n)]=len(a);print('train',n,len(a),flush=True)
 w=model(np.concatenate(xs),np.concatenate(ys),np.concatenate(ws));STORE.mkdir(parents=True,exist_ok=True);fp=STORE/'fit.npz'
 if fp.exists():
    with np.load(fp) as zz:assert all(np.allclose(v,zz[k],rtol=1e-10,atol=1e-10) for k,v in w.items())
 else:np.savez(fp,**w)
 with np.load(fp) as zz:w={k:zz[k] for k in zz}
 seal=read(FD/'seal.json');checks={}
 for n in TEST:
    s,t,xy,_,tr=base(n);assert sha(oldpath(n))==seal['records'][str(n)]['hash']
    with np.load(oldpath(n)) as v:rows=v['i'];old=v['delta'][:,:2]
    want=set(map(int,rows));pred={}
    for i,f,c,a,rot,sp,_ in stream(t,xy,tr,want):
        u=predict(f,a,rot,sp,w);pred[i]=np.stack([c,a,u['R'],u['K'],.5*(a+u['K'])])
    assert set(pred)==want;arr=np.stack([pred[int(i)] for i in rows]);assert np.array_equal(arr[:,:2],old)
    if path(n).exists():
        with np.load(path(n)) as olda:assert np.array_equal(arr,olda['delta']) and np.array_equal(rows,olda['i'])
    else:np.savez_compressed(path(n),i=rows,delta=arr)
    checks[str(n)]=sha(path(n));print('sealed',n,len(rows),flush=True)
    del s,t,xy,tr;import gc;gc.collect()
 put(STORE/'seal.json',dict(train=train,predicted=checks,fit=sha(fp),code={v:sha(P/v) for v in ('PROTOCOL_ko.md','kr_math.py','kr_io.py','freeze.py')}))
if __name__=='__main__':main()
