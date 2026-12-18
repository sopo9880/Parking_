from px_io import *
from px_stats import M,calc
from collections import Counter
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
sys.path.insert(0,str(ROOT/'vehicle_masks'));from registry import get_refs
from geometry import boxes_xyxy,bb,allowed,match
def checked(a,b,cut):
    z=bb(a,b);m=match(z,cut);opt=int(np.count_nonzero(maximum_bipartite_matching(csr_matrix(z>=cut),perm_type='column')>=0)) if z.size else 0;assert len(m)==opt;return m
def main():
 rows,gp=split();s=json.loads((ST/'seal.json').read_bytes());assert all(sha((P/n).read_bytes())==h for n,h in s['code'].items());refs=get_refs(rows);by={};calls=0
 for j,idx in enumerate(gp):
    b=(ST/(str(j)+'.json')).read_bytes();assert sha(b)==s['packets'][j];z=json.loads(b);assert z['ids']==[rows[i]['pixel'] for i in idx];calls+=z['calls']
    for i,packet in zip(idx,z['panels']):
        r=rows[i];g=r['source'];v=by.setdefault(g,dict(ctx=Counter({k:0 for k in 'used missing paired sameM sameA onlyM onlyA changed_num'.split()}),m={a:Counter() for a in M}));c=v['ctx'];ref=refs.get((g,r['key']))
        if ref is None:c['missing']+=1;continue
        c['used']+=1;zone=ref['zone'];gt=boxes_xyxy(ref['items']);gt=gt[allowed(gt,zone,False)];bs={};hit={}
        for m in M:
            b0=np.array(packet[m],float).reshape(-1,4);bs[m]=b0[allowed(b0,zone,False)];a=checked(bs[m],gt,.5);b0=checked(bs[m],gt,.75);hit[m]=set(a.values());v['m'][m].update(gt=len(gt),pred=len(bs[m]),hits50=len(a),hits75=len(b0),err=abs(len(bs[m])-len(gt)))
        c['sameM']+=len(hit['M']&hit['A']);c['sameA']+=len(hit['A']&hit['M']);c['paired']+=len(checked(bs['M'],bs['A'],.75));c['onlyM']+=len(hit['M']-hit['A']);c['onlyA']+=len(hit['A']-hit['M']);c['changed_num']+=int(len(bs['M'])!=len(bs['A']))
 d=dict(data=by,calls=calls,unique=108,code=s['code'],engine=s['engine']);q=calc(d);put(OUT/'measurements.json',canonical(d));put(OUT/'summary.json',canonical(q));print(json.dumps(q),flush=True)
if __name__=='__main__':main()

