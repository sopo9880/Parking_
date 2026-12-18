from observe import *
from collections import defaultdict,Counter
from bridge import arch
from registry import meta_doc
from geometry import boxes_xyxy,allowed
from mirror import match
from mrc_stats import calc,A
def main():
 s=json.loads((ST/'seal.json').read_bytes());assert s['prior']==PRIOR and all(sha((P/n).read_bytes())==h for n,h in s['code'].items());out={};sh=Counter();checks=0
 for ds in SETS:
    info=meta_doc(arch(ds));ims={r['id']:r for r in info['images']};ann=defaultdict(list)
    for a in info['annotations']:ann[a['image_id']].append(a)
    m={a:Counter()for a in A};diag=Counter()
    for j,h in enumerate(s['records'][ds]):
        raw=(ST/ds/(str(j)+'.json')).read_bytes();assert sha(raw)==h;r=json.loads(raw);k=r['key'];zone=ims[k]['annotationsRectangle'];gt=boxes_xyxy(ann[k]);gt=gt[allowed(gt,zone,False)];gx=[tuple(v) for v in r['shape']];assert [max(v) for v in gx]==[960,1344];sh[str(gx)]+=1
        def select(x):
            x=np.asarray(x,float).reshape(-1,4);return x[allowed(x,zone,False)]
        z={a:select(r['box'][a]) for a in A};hh={}
        for a,b in z.items():
            hh[a]=set(match(b,gt,.50).values());m[a].update(n=1,gt=len(gt),pred=len(b),t50=len(hh[a]),t75=len(match(b,gt,.75)));checks+=2
        diag.update(count_changed=int(len(z['O'])!=len(z['F'])),same75=len(match(z['O'],z['F'],.75)),recovered=len(hh['U']-hh['O']),lost=len(hh['O']-hh['U']),f_only=len(hh['F']-hh['O']),o_only=len(hh['O']-hh['F']));checks+=1
    out[ds]=dict(m=m,diag=diag)
 from math import floor,ceil
 t={}
 for k,vals in s['times'].items():
    v=sorted(vals);assert len(v)==24;t[k]={}
    for f,name in [(.5,'p50'),(.95,'p95')]:
        a=23*f;j=floor(a);l=ceil(a);t[k][name]=float(np.quantile(v,f));t[k][name+'_neighbors']=[v[j],v[l]];assert abs(t[k][name]-(v[j]+(v[l]-v[j])*(a-j)))<1e-8
 d=dict(buckets=out,shapes=sh,code=s['code'],prior=PRIOR,checks=checks,times=t,engine=s['engine']);q=calc(d);put(OUT/'measurements.json',d);put(OUT/'summary.json',q);print('costs',t,sh,'gates',q['criteria'],'checks',checks)
 for k,z in q['groups'].items():
    m=z['m'];print(k,m['O']['gt'],[(a,round(v['f50']*100,2),round(v['f75']*100,2),v['t50'],v['pred']-v['t50'])for a,v in m.items()],z['extra_tp'],z['extra_fp'],round(100*z['extra_precision'],2),z['diag'])
if __name__=='__main__':main()
