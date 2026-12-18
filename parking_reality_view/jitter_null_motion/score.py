from jm_io import *
from jm_stats import calc
def main():
 st=read(STORE/'seal.json');old=read(ROOT/'reports/open-forecast-coverage/measurements.json');d=dict(scenes={},field=st['field'],checks=0,budgets=0)
 for n in TEST:
    s=load_scene(n);qt,qp,qc=observe(s,n,'Q',evaluation=True);ref=np.full_like(s.x,np.nan);ref[qt,qc]=qp;by={}
    for k in 'NS':
        oo=old['scenes'][str(n)][k];t,x,cols,_=obs(s,n,k)
        with np.load(oldpath(n,k)) as f:row=f['i'];pred=f['delta'][:,0]
        assert sha(path(n,k))==st['inputs'][str(n)][k]['hash']
        with np.load(path(n,k)) as f:ma={m:f[m] for m in f}
        now=t[row];cc=cols[row];a=ref[now-5,cc];b=ref[now,cc];c=ref[now+10,cc];val=np.isfinite(a[:,0])&np.isfinite(b[:,0])&np.isfinite(c[:,0]);mov=np.linalg.norm(b-a,axis=1)>=2
        err=np.linalg.norm(x[row]+pred-c,axis=1);good=mov&(err<=5+1e-9);z=dict(moving=oo['moving'],slow=oo['slow'],noise=st['inputs'][str(n)][k]['estimate'])
        for h in np.unique(now):j=now==h;assert int(ma['C'][j].sum())==int(ma['Q'][j].sum());d['budgets']+=1
        for m in 'UFICQ':
            g=ma[m];v=val&g;e=np.hypot(*(pred[v]-(c[v]-x[row[v]])).T);assert np.allclose(e,err[v],atol=1e-9);d['checks']+=int(v.sum());z[m]=dict(raw=int(g.sum()),reports=int(v.sum()),hits=int((v&good).sum()),false_slow=int((v&~mov).sum()),over5=int((v&mov&~good).sum()))
        u=z['U'];assert u['reports']==oo['U']['reports'] and u['hits']==oo['U']['hits'] and u['false_slow']==oo['U']['slow'];by[k]=z
    d['scenes'][str(n)]=by;print('validated',n,flush=True);del s,ref;import gc;gc.collect()
 r=calc(d);put(OUT/'measurements.json',d);put(OUT/'summary.json',r);put(OUT/'method-seal.json',dict(code=st['code']));print(r,d['field'],d['checks'],d['budgets'],flush=True)
if __name__=='__main__':main()
