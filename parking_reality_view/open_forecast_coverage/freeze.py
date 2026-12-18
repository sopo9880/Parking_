from of_io import *
def run(s,n,k,w):
 t,x,_,tr=obs(s,n,k);end=len(s.x)-1;ordr=np.argsort(tr,kind='stable');rr=np.split(ordr,np.flatnonzero(np.diff(tr[ordr]))+1);rows=[];flags=[];delta=[]
 for indices in rr:
    ts=t[indices];possible=np.flatnonzero((ts>=end//2)&(ts+10<=end)&(ts%10==0))
    for j in possible:
        start=np.searchsorted(ts,ts[j]-10);ix=indices[start:j+1];tt=t[ix];strict,flex=gates(tt)
        if not flex:continue
        vals=x[ix]
        # Exact or interpolated one-second point (no future data).
        dt=ts[j]-5;l=np.searchsorted(tt,dt)
        if l==0 or tt[l]==dt:back=vals[l]
        else:back=vals[l-1]+(vals[l]-vals[l-1])*(dt-tt[l-1])/(tt[l]-tt[l-1])
        if np.linalg.norm(vals[-1]-back)<2-1e-10:continue
        a=proxy(tt,vals)
        if a is None:continue
        f,acc,rot,sp=a;u=predict(f,acc,rot,sp,w)['K'];J=future_operator(tuple(map(int,tt-tt[-1])))@(vals-vals[-1])
        rows.append(int(ix[-1]));flags.append(int(strict));delta.append([u,J,(u+J)/2])
 rows=np.array(rows,int);flags=np.array(flags,np.uint8);d=np.array(delta,float).reshape(-1,3,2)
 if k=='N':
    with np.load(krpath(n)) as a:old=a['i'];base=a['delta'][:,3];i=np.argsort(old);j=np.argsort(rows[flags==1]);assert np.array_equal(old[i],rows[flags==1][j]) and np.allclose(base[i],d[flags==1,0][j],atol=1e-9,rtol=1e-10)
 args=dict(i=rows,k=flags,delta=d)
 if path(n,k).exists():
    with np.load(path(n,k)) as a:assert all(np.array_equal(v,a[name]) for name,v in args.items())
 else:np.savez_compressed(path(n,k),**args)
 return dict(hash=sha(path(n,k)),rows=len(rows),strict=int(flags.sum()))
def main():
 STORE.mkdir(parents=True,exist_ok=True);kr=read(KRF/'seal.json');assert kr['fit']==sha(KRF/'fit.npz')
 with np.load(KRF/'fit.npz') as a:w={k:a[k] for k in a}
 out={}
 for n in TEST:
    s=load_scene(n);assert s.files==read(MS/f'seal-{n:02}.json')['pins'];out[str(n)]={k:run(s,n,k,w) for k in ('N','S')};print('sealed',n,*[(k,v['rows'],v['strict']) for k,v in out[str(n)].items()],flush=True);del s;import gc;gc.collect()
 put(STORE/'seal.json',dict(results=out,code={v:sha(P/v) for v in ('PROTOCOL_ko.md','open_math.py','of_io.py','freeze.py')}))
if __name__=='__main__':main()
