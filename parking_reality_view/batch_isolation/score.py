from bis_io import *
from bis_match import matches,stability,np
from bis_stats import A,calc
from collections import Counter
sys.path.insert(0,str(ROOT/'vehicle_masks'));from registry import get_refs
from geometry import allowed,boxes_xyxy
def main():
 rows,gp=split();s=json.loads((ST/'seal.json').read_bytes());ps=(prior.ST/'seal.json').read_bytes();assert s['prior']==sha(ps) and all(sha((P/n).read_bytes())==h for n,h in s['code'].items());prior_s=json.loads(ps);refs=get_refs(rows);by={}
 for j,ii in enumerate(gp):
    old=legacy(j,rows,ii,prior_s);raw=(ST/(str(j)+'.json')).read_bytes();assert sha(raw)==s['packets'][j];z=json.loads(raw);assert z['ids']==[rows[i]['pixel'] for i in ii]
    for slot,i in enumerate(ii):
       r=rows[i];ref=refs[(r['source'],r['key'])];zone=ref['zone'];gt=boxes_xyxy(ref['items']);gt=gt[allowed(gt,zone,False)]
       def sel(a):
           x=np.array(a,float).reshape(-1,4);return x[allowed(x,zone,False)]
       b={a:[sel(v) for v in z['out'][a][slot]] for a in 'BH'};b['M']=[sel(old[slot][a]) for a in 'MA'];b['O']=[sel(old[slot]['O'])];b['S']=[sel(old[slot]['S'])]
       tab=by.setdefault(r['source'],dict(m={a:Counter() for a in A},stab={a:Counter() for a in 'MBH'}))
       for a in A:
           v=b[a][0];m=set(matches(v,gt,.5).values());tab['m'][a].update(gt=len(gt),pred=len(v),t50=len(m),t75=len(matches(v,gt,.75)),n=1)
           if a in 'MBH':
               vv=b[a][1];h=set(matches(vv,gt,.5).values());tab['stab'][a].update(stability(v,vv));tab['stab'][a].update(only_first=len(m-h),only_other=len(h-m))
 t={}
 from math import floor,ceil
 for k,seq in s['bench'].items():
    assert len(seq)==36;a=sorted(seq);t[k]=dict(n=len(a))
    for n,pr in [('p50',.5),('p95',.95)]:
        v=(len(a)-1)*pr;lo,hi=floor(v),ceil(v);x=a[lo]+(a[hi]-a[lo])*(v-lo);assert abs(float(np.quantile(a,pr))-x)<1e-8;t[k][n]=x;t[k][n+'_neighbors']=[a[lo],a[hi]]
 d=dict(public=by,site=s['site'],bench=t,engine=s['engine'],code=s['code'],shape_checks=True);q=calc(d);put(OUT/'measurements.json',canonical(d));put(OUT/'summary.json',canonical(q));print(json.dumps(dict(public=q['public']['all'],site=q['site'],bench=t,criteria=q['criteria'])),flush=True)
if __name__=='__main__':main()

