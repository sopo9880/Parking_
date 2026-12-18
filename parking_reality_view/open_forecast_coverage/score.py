from of_io import *
from of_stats import calc
def main():
 lock=read(STORE/'seal.json');d=dict(scenes={},coverage_checks=0,endpoint_checks=0)
 for n in TEST:
    s=load_scene(n);end=len(s.x)-1;qt,qp,qi=observe(s,n,'Q',evaluation=True);ref=np.full_like(s.x,np.nan);ref[qt,qi]=qp;times=np.arange(((end//2+9)//10)*10,end-9,10)
    valid=np.isfinite(ref[times-5,:,0])&np.isfinite(ref[times,:,0])&np.isfinite(ref[times+10,:,0]);move=valid&(np.linalg.norm(ref[times]-ref[times-5],axis=2)>=2);slow=valid&~move;cases={}
    for k in ('N','S'):
        assert sha(path(n,k))==lock['results'][str(n)][k]['hash'];t,x,col,tr=obs(s,n,k);on=(t>=times[0])&(t<=times[-1])&(t%10==0);ti=((t[on]-times[0])//10).astype(int);obs_mask=np.zeros_like(valid);obs_mask[ti,col[on]]=1
        with np.load(path(n,k)) as z:ix=z['i'];strict=z['k'].astype(bool);dt=z['delta']
        m=dict(moving=int(move.sum()),slow=int(slow.sum()),seen_moving=int((obs_mask&move).sum()),current_seen=int((obs_mask&valid).sum()),present_but_unscored=int((np.isfinite(ref[times,:,0])&~valid).sum()))
        sf=np.ones(len(ix),bool)
        for method,mask,j in [('K',strict,0),('U',sf,0),('J',sf,1),('M',sf,2)]:
            rr=ix[mask];hh=t[rr];cc=col[rr];it=(hh-times[0])//10;v=valid[it,cc];mv=move[it,cc];sl=slow[it,cc]
            pred=x[rr]+dt[mask,j];err=np.linalg.norm(pred-ref[hh+10,cc],axis=1);err2=np.hypot(*(dt[mask,j]-(ref[hh+10,cc]-x[rr])).T);assert np.allclose(err[v],err2[v],atol=1e-9);good=(err<=5+1e-9)&mv
            assert np.all(v== (mv|sl)) and len(set(zip(hh,cc)))==len(rr)
            vdict=dict(raw=len(rr),unknown=int((~v).sum()),reports=int(v.sum()),hits=int(good.sum()),slow=int(sl.sum()),moving_proposed=int(mv.sum()),over5=int((mv&~good).sum()),seen_not_proposed=m['seen_moving']-int(mv.sum()))
            assert vdict['hits']+vdict['over5']+vdict['seen_not_proposed']+m['moving']-m['seen_moving']==m['moving'];m[method]=vdict;d['endpoint_checks']+=vdict['reports'];d['coverage_checks']+=1
        cases[k]=m
    assert cases['N']['moving']==cases['S']['moving'] and cases['N']['slow']==cases['S']['slow'];d['scenes'][str(n)]=cases;print('scored',n,cases['S']['U']['reports'],flush=True);del s,ref;import gc;gc.collect()
 r=calc(d);put(OUT/'measurements.json',d);put(OUT/'summary.json',r);put(OUT/'method-seal.json',dict(code=lock['code']));print('RESULT',r,flush=True)
if __name__=='__main__':main()
