from observe import STORE,OUT,EV,hdr,path,digest,split,sha,canonical,put
from predict import data_for
from math_bay import label,zone_mask,matches as match_centers
from stats import summarize
from warp import *
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
import json
def trace(m,pts):
    z=togrid(m,pts);inp=((pts+.5)*5-.5).reshape(1,-1,2).astype(np.float64)
    if len(pts):np.testing.assert_allclose(z,(cv2.transform(inp,m)[0]+.5)/5-.5,rtol=1e-8,atol=1e-8)
    return z
def inside(p):return ((p>=[-.5,-.5])&(p<[127.5,71.5])).all(axis=1)
def main():
    tag=json.loads((STORE/'seal.json').read_bytes());assert tag['pred']==digest()
    _,_,gs=split();modes=('raw','shift','broken');methods=('I','D','G','W','WF')
    d=dict(cameras={},assign_checks=0,warp_checks=0,edges=0);arch={}
    for g in EV:
        source=json.loads(hdr(g).read_bytes());pts=np.array(source['out']['MH'],float).reshape(-1,2);rs=gs[g][16:32];labs,arch[g]=data_for(g,rs,'spots');gtable={}
        for mode in modes:
            gtable[mode]={k:dict(offered=0,approved=0,scored=0,truth=0,pred=0,tp=0,gain=0,loss=0) for k in methods}
        for j,r in enumerate(rs):
            z=json.loads(path(g,j).read_bytes());assert z['pixel']==r[0] and z['source']==sha(hdr(g).read_bytes());sh=z['shape']
            for mode,dic in z['transforms'].items():
                mapped={k:None if arr is None else np.asarray(arr) for k,arr in dic.items()}
                for k,t in mapped.items():gtable[mode][k]['offered']+=1;gtable[mode][k]['approved']+=int(t is not None)
                if mode=='broken' or r[2] not in labs:continue
                sp=labs[r[2]];q=label(sp,sh);plant=E if mode=='raw' else planted(j);truth=q.copy();truth[:,:2]=trace(plant,truth[:,:2]);truth=truth[inside(truth[:,:2])]
                jsets={}
                for k in methods:
                    t=mapped[k];v=trace(t,pts) if t is not None else np.empty((0,2))
                    v=v[inside(v)&zone_mask(togrid(invert(plant),v),sp[0],sh)]
                    pairs=match_centers(v,truth);match={b for a,b in pairs};jsets[k]=match
                    mat=np.hypot(np.add.outer(v[:,0],-truth[:,0]),np.add.outer(v[:,1],-truth[:,1]))<=truth[:,2]+1e-10
                    independent=int((maximum_bipartite_matching(csr_matrix(mat),perm_type='column')>=0).sum()) if len(v) and len(truth) else 0
                    assert len(match)==independent and all(mat[a,b] for a,b in pairs)
                    sc=gtable[mode][k];sc['scored']+=1;sc['truth']+=len(truth);sc['pred']+=len(v);sc['tp']+=len(pairs);d['assign_checks']+=1;d['edges']+=len(pairs);d['warp_checks']+=int(t is not None)
                for k in methods:
                    sc=gtable[mode][k];sc['gain']+=len(jsets[k]-jsets['I']);sc['loss']+=len(jsets['I']-jsets[k])
        d['cameras'][g]=gtable;print('scored',g,flush=True)
    put(OUT/'measurements.json',canonical(d));summary=summarize(d);put(OUT/'summary.json',canonical(summary));put(OUT/'seal.json',canonical(dict(tag,archives=arch)))
    print(json.dumps(summary,indent=0),flush=True)
if __name__=='__main__':main()

