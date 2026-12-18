from observe import STORE,OUT,EV,hdr,pkt,digest,groups,sha,canonical,put,data_for,classify
from math_bay import matches,label,zone_mask
from stats import calc
import numpy as np,json
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
def main():
    _,_,sg=groups();seal=json.loads((STORE/'seal.json').read_bytes());assert seal['inference']==digest()
    fit=json.loads((STORE/'fit.json').read_bytes());d=dict(groups={},training={g:{k:v[k] for k in ('images','counts')} for g,v in fit['train'].items()},development_images=fit['development_images'],cuts=fit['cut'],differences=0,state_checks=0,graph_checks=0);archives={}
    for g in EV:
        src=json.loads(hdr(g).read_bytes());sh=src['shape'];pp=np.asarray(src['out']['MH'],float).reshape(-1,2);rs=sg[g];labs,archives[g]=data_for(g,rs,'spots')
        mats={k:np.zeros((3,3),int) for k in ('B','H','M','F','A')};mc={k:0 for k in mats};n=hit=nt=npred=out=0;abst={k:0 for k in mats}
        for j,r in enumerate(rs):
            z=json.loads(pkt(g,j).read_bytes());assert z['pixel']==r[0] and z['source']==sha(hdr(g).read_bytes())
            zz=z['scores'];cut=fit['cut']
            for i,(hs,ms,fs) in enumerate(zip(zz['H'],zz['M'],zz['F'])):
                assert abs((hs+ms)*.5-fs)<1e-9
                h,m=int(hs>=cut['H']),int(ms>=cut['M']);check=dict(H=h,M=m,F=int(fs>=cut['F']),B=1,A=h if h==m else -1)
                for k,v in check.items():d['state_checks']+=1;d['differences']+=int(v!=z['out'][k][i])
            if r[2] not in labs:continue
            sp=labs[r[2]];gt=label(sp,sh);y=gt[:,3].astype(int);inside=zone_mask(pp,sp[0],sh);p=pp[inside];pairs=matches(p,gt);gp={i:j for i,j in pairs};gh={j:i for i,j in pairs}
            comp=np.linalg.norm(p[:,None]-gt[None,:,:2],axis=2)<=(gt[:,2]+1e-10)
            check=int((maximum_bipartite_matching(csr_matrix(comp),perm_type='column')>=0).sum()) if len(p) and len(gt) else 0
            assert check==len(pairs);d['graph_checks']+=1
            for k in mats:
                v=np.asarray(z['out'][k],int)[inside];v=np.where(v==-1,2,v);mat=np.zeros((3,3),int)
                for i,val in enumerate(v):mat[y[gp[i]] if i in gp else 2,val]+=1
                for jj,tr in enumerate(y):
                    if jj not in gh:mat[tr,2]+=1
                # Second path constructs categories by truth first, then unpaired predictions.
                alt=np.zeros((3,3),int)
                for jj,tr in enumerate(y):alt[tr,v[gh[jj]] if jj in gh else 2]+=1
                for i,val in enumerate(v):
                    if i not in gp:alt[2,val]+=1
                assert np.array_equal(alt,mat);mats[k]+=mat;mc[k]+=sum(v[i]==y[j] for i,j in pairs);abst[k]+=int(sum(v==2))
            n+=1;hit+=len(pairs);nt+=len(y);npred+=len(p);out+=len(pp)-len(p)
        d['groups'][g]=dict(selected=len(rs),scored=n,matched=hit,truth=nt,pred=npred,outside=out,matrix={k:m.tolist() for k,m in mats.items()},matched_correct={k:int(v) for k,v in mc.items()},abstains=abst);print('scored',g,n,flush=True)
    assert d['differences']==0;put(OUT/'measurements.json',canonical(d));s=calc(d);put(OUT/'summary.json',canonical(s));put(OUT/'seal.json',canonical(dict(seal,archives=archives)))
    for k,a in s['methods'].items():print(k,a,flush=True)
    print(s['criteria'],s['wins'],flush=True)
if __name__=='__main__':main()

