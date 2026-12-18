from collect import STORE,OUT,EV,packet,digest,source,sha,canonical,put,data_for,old_boxes,grid
from math_bay import label,zone_mask,matches
from vgt_stats import calc
from collections import defaultdict
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
import json,numpy as np
def graph(mat):
    return int((maximum_bipartite_matching(csr_matrix(mat),perm_type='column')>=0).sum()) if all(mat.shape) else 0
def main():
    seal=json.loads((STORE/'seal.json').read_bytes());assert digest()==seal['predictions'];_,_,sg=source();arch={}
    out=dict(groups={},mismatches=0,budget_checks=0,history_graphs=0,truth_graphs=0,state_checks=0)
    for g,(setup,bank,late) in sg.items():
        z=json.loads(packet(g).read_bytes());assert [[r[0] for day,r in ss] for ss in (setup,bank,late)]==z['stages']
        p=np.asarray(z['p'],float).reshape(-1,2);sh=z['shape'];days_occ=defaultdict(set);days_free=defaultdict(set)
        for (date,r),row in zip(bank,z['bank'],strict=True):
            assert date==row['day'] and r[0]==row['pixel'];b=grid(old_boxes(r).reshape(-1,2),sh).reshape(-1,4)
            c=(b[:,:2]+b[:,2:])/2;d=np.hypot(np.subtract.outer(p[:,0],c[:,0]),np.subtract.outer(p[:,1],c[:,1]))
            lim=np.minimum(4,.35*np.sqrt(np.maximum(0,b[:,2]-b[:,0])*np.maximum(0,b[:,3]-b[:,1])))
            ok=d<=lim[None]+1e-10;ids=set()
            for i,j in row['aa']:assert ok[i,j];ids.add(i)
            assert graph(ok)==len(row['aa'])==len(ids)==len({j for _,j in row['aa']});out['history_graphs']+=1
            for i,val in enumerate(row['m']):
                if i in ids and val>=.5:days_occ[i].add(date)
                if val<.2:days_free[i].add(date)
        labs,arch[g]=data_for(g,[r for day,r in late],'spots');modes=('B','T','V','U','Q');counts={k:dict(full=0,reports=0,empty=0,occupied=0,phantom=0) for k in modes}
        gg=dict(stages=[len(ss) for ss in (setup,bank,late)],distinct_days=[len(set(day for day,r in ss)) for ss in (setup,bank,late)],scored=0,empty_truth=0,occupied_truth=0,layout_size=len(p),matched_candidate=0)
        for (date,r),row in zip(late,z['late'],strict=True):
            assert r[0]==row['pixel'];m=row['m'];sort=sorted([i for i,x in enumerate(m) if x<.5],key=lambda i:(m[i],i));bb=set(sort)
            want={'B':bb,'T':{i for i in bb if days_occ[i]},'V':{i for i in bb if len(days_occ[i])>=2},'U':{i for i in bb if len(days_occ[i])>=2 and any(s not in days_occ[i] for s in days_free[i])}}
            want['Q']=set(sort[:len(want['U'])]);assert all(want[k]==set(row['marks'][k]) for k in modes);out['state_checks']+=len(p)*len(modes)
            assert len(want['U'])==len(want['Q']);out['budget_checks']+=1
            if r[2] not in labs:continue
            gt=label(labs[r[2]],sh);ins=np.flatnonzero(zone_mask(p,labs[r[2]][0],sh));pp=p[ins];pairs=matches(pp,gt)
            mat=np.hypot(np.subtract.outer(pp[:,0],gt[:,0]),np.subtract.outer(pp[:,1],gt[:,1]))<=gt[:,2]+1e-10
            assert graph(mat)==len(pairs) and all(mat[i,j] for i,j in pairs);out['truth_graphs']+=1
            link={int(ins[i]):int(gt[j,3]) for i,j in pairs};gg['matched_candidate']+=len(link);gg['scored']+=1;gg['empty_truth']+=int((gt[:,3]==0).sum());gg['occupied_truth']+=int((gt[:,3]==1).sum())
            for k in modes:
                keep=want[k].intersection(map(int,ins));c=counts[k];c['full']+=len(want[k]);c['reports']+=len(keep)
                for i in keep:c[('empty','occupied','phantom')[link.get(i,2)]]+=1
        gg['methods']=counts;out['groups'][g]=gg;print('scored',g,flush=True)
    put(OUT/'measurements.json',canonical(out));res=calc(out);put(OUT/'summary.json',canonical(res));put(OUT/'seal.json',canonical(dict(seal,archives=arch)))
    print(json.dumps(res),flush=True)
if __name__=='__main__':main()

