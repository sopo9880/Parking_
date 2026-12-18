from ll_io import *
from ll_stats import calc,M
from collections import Counter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
sys.path.insert(0,str(ROOT/'vehicle_masks'));from registry import get_refs,NDIS_DIGEST
from geometry import boxes_xyxy,allowed,bb,match
import numpy as np
def main():
 rows,gp=cohort();seal=json.loads((STORE/'seal.json').read_bytes());assert all(sha((P/n).read_bytes())==h for n,h in seal['code'].items());refs=get_refs(rows);by={};checks=0
 for g,ii in gp.items():
    met={a:Counter() for a in M};route=0
    for j,i in enumerate(ii):
        r=rows[i];blob=(STORE/g/(str(i)+'.json')).read_bytes();assert sha(blob)==seal['records'][g][j];z=json.loads(blob);assert z['pixel']==r['pixel'];ref=refs[(r['source'],r['key'])];zone=ref['zone'];gt=boxes_xyxy(ref['items']);gt=gt[allowed(gt,zone,False)];size=(gt[:,2]-gt[:,0])*(gt[:,3]-gt[:,1]);small={i for i,v in enumerate(size) if v<1024};baseline={};route+=int(z['gate']);boxes=z['outputs'].copy();boxes['D']=boxes['S' if z['gate'] else 'O']
        for arm in M:
            x=np.array(boxes[arm],float).reshape(-1,4);x=x[allowed(x,zone,False)];matrix=bb(x,gt);t=met[arm];t.update(n=1,pred=len(x),gt=len(gt),small=len(small),abs_err=abs(len(x)-len(gt)))
            for a in (.5,.75):
                cut=str(int(a*100));hits=set(match(matrix,a).values());opt=int(np.count_nonzero(maximum_bipartite_matching(csr_matrix(matrix>=a),perm_type='column')>=0)) if matrix.size else 0;assert len(hits)==opt;checks+=1
                if arm=='O':baseline[cut]=hits
                t.update({'hits'+cut:len(hits),'smallhits'+cut:len(hits&small),'gain'+cut:len(hits-baseline[cut]),'loss'+cut:len(baseline[cut]-hits)})
    by[g]=dict(m={a:dict(met[a]) for a in M},route_s=route);print(g,'gated',route,'of',len(ii),flush=True)
 d=dict(groups=by,checks=checks,engine=seal['engine'],code=seal['code'],calls=sum(map(len,gp.values()))*4,annotations=NDIS_DIGEST);q=calc(d);put(OUT/'measurements.json',canonical(d));put(OUT/'summary.json',canonical(q));print(json.dumps(q),flush=True)
if __name__=='__main__':main()

