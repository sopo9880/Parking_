from jm_io import *
def onsite():
 from adapter import read_existing
 from motion import associate
 pp,n=read_existing(Path(os.environ['LOCALAPPDATA'])/'ParkingMovingCount/aisle/detections.jsonl');counts={k:0 for k in 'UFICQ'}
 for b in pp:
    t=b[:,0].astype(np.int32);c=(b[:,1:3]+b[:,3:5])/2;ix=np.lexsort((c[:,1],c[:,0],t));t=t[ix];c=c[ix];rr,out,noise=choose(t,c,associate(t,c),n-1)
    for k in counts:counts[k]+=int(out[k].sum())
 return dict(panels=3,ticks_per_panel=n,pooled_reports=counts,ground_truth_available=False)
def main():
 STORE.mkdir(parents=True,exist_ok=True);src=read(OLD/'seal.json');z={}
 for n in TEST:
    s=load_scene(n);z[str(n)]={}
    for k in ('N','S'):
        t,x,_,tr=obs(s,n,k);row,methods,sr=choose(t,x,tr,len(s.x)-1);assert sha(oldpath(n,k))==src['results'][str(n)][k]['hash']
        with np.load(oldpath(n,k)) as wp:old=wp['i']
        assert set(map(int,row))==set(map(int,old));ix=np.argsort(row);mapidx=ix[np.searchsorted(row[ix],old)];assert np.array_equal(row[mapidx],old)
        args={m:v[mapidx] for m,v in methods.items()}
        if path(n,k).exists():
            with np.load(path(n,k)) as prev:assert all(np.array_equal(v,prev[m]) for m,v in args.items())
        else:np.savez_compressed(path(n,k),**args)
        z[str(n)][k]=dict(hash=sha(path(n,k)),estimate=list(sr))
    print('sealed',n,flush=True);del s;import gc;gc.collect()
 site=onsite();put(STORE/'seal.json',dict(inputs=z,field=site,code={v:sha(P/v) for v in ('PROTOCOL_ko.md','noise_math.py','jm_io.py','freeze.py')}))
if __name__=='__main__':main()
