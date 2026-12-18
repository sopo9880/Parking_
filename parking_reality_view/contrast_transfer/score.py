from predict import ST,OUT,P,ROOT,sha,put
from photometry import np,bands
from bridge import arch,SETS
from registry import meta_doc
from geometry import boxes_xyxy,allowed
from collections import defaultdict,Counter
from ctr_stats import A,calc
import json,sys
sys.path.insert(0,str(ROOT/'batch_isolation'))
from bis_match import matches
def main():
 s=json.loads((ST/'seal.json').read_bytes());assert all(sha((P/n).read_bytes())==h for n,h in s['code'].items());out=[];seen=set();checks=0
 for ds in SETS:
    rr=[]
    for j,h in enumerate(s['packets'][ds]):
        raw=(ST/ds/(str(j)+'.json')).read_bytes();assert sha(raw)==h;v=json.loads(raw);assert v['pixel'] not in seen;seen.add(v['pixel']);rr.append(v)
    rank=bands([v['b'] for v in rr]);info=meta_doc(arch(ds));image={r['id']:r for r in info['images']};ann=defaultdict(list)
    for a in info['annotations']:ann[a['image_id']].append(a)
    dates={v:i for i,v in enumerate(sorted(set(tuple(x['date']) for x in rr)))};table={}
    for i,v in enumerate(rr):
        k=v['key'];assert image[k]['date']==v['date'];zone=image[k]['annotationsRectangle'];gt=boxes_xyxy(ann[k]);gt=gt[allowed(gt,zone,False)];grp=dates[tuple(v['date'])];b=rank[i];z=table.setdefault((grp,b),dict(ds=ds,group=grp,band=b,n=0,m={a:Counter() for a in A},change=Counter()));z['n']+=1;ss={}
        for a in A:
            x=np.asarray(v['box'][a],float).reshape(-1,4);x=x[allowed(x,zone,False)];h=set(matches(x,gt,.50).values());hh=set(matches(x,gt,.75).values());checks+=2;ss[a]=h;z['m'][a].update(gt=len(gt),pred=len(x),t50=len(h),t75=len(hh))
        z['change'].update(recover=len(ss['C']-ss['O']),lost=len(ss['O']-ss['C']))
    out.extend(table.values())
 d=dict(rows=out,unique=len(seen),checks=checks,engine=s['engine'],code=s['code']);q=calc(d);put(OUT/'measurements.json',d);put(OUT/'summary.json',q);print('groups,checks,ci,bars',len(out),checks,q['ci'],q['criteria'])
 for k in q['groups']:
    z=q['groups'][k]['all'];m=z['m'];print(k,z['n'],m['O']['gt'],[(a,round(m[a]['f50']*100,3),round(m[a]['f75']*100,3),m[a]['t50'],m[a]['pred']-m[a]['t50']) for a in A],z['change']);print('strata',[(b,round(100*(t['m']['C']['f50']-t['m']['O']['f50']),3)) for b,t in q['groups'][k].items()])
if __name__=='__main__':main()
