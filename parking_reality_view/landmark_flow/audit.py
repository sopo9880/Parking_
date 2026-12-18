from lfio import *
from collections import Counter
from statistics import median
import math,importlib.util
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.sparse import csr_matrix
ad=importlib.util.spec_from_file_location('pgeaudit',R/'pole_ground_endpoint/audit.py');pa=importlib.util.module_from_spec(ad);ad.loader.exec_module(pa)
def propose2(src,raw,g,p,m):
 out={k:[] for k in 'FPZ'}
 def add(k,x,y):
  if not (3<=x<g.shape[1]-3 and 0<=y<g.shape[0]-6):return
  if pa.val((x,y),g)<21:return
  if any((x-a)**2+(y-b)**2<=36 for a,b in [*raw,*out[k]]):return
  out[k].append([x,y])
 for x,y in src:
  add('P',x,y);q=m[((p[:,0]-x)**2+(p[:,1]-y)**2)<=625].tolist()
  if len(q)<3:continue
  vx,vy=(median(z) for z in zip(*q));subset=[(a,b) for a,b in q if (a-vx)**2+(b-vy)**2<=9]
  if len(subset)<max(3,math.ceil(len(q)/2)):continue
  dx,dy=(median(z) for z in zip(*subset));add('F',round(x+dx),round(y+dy));add('Z',x,y)
 return out
def match(a,b):
 if not a or not b:return {}
 ds=np.array([[math.hypot(x-u,y-v) for u,v in b] for x,y in a]);ok=ds<=6;rr,cc=linear_sum_assignment(np.where(ok,ds,100000.));rr={i:j for i,j in zip(rr,cc) if ok[i,j]};assert len(rr)==sum(maximum_bipartite_matching(csr_matrix(ok),perm_type='column')>=0);return rr
def main():
 cv2.setNumThreads(1);z=json.loads((D/'frozen.json').read_bytes());old=priors();rep=json.loads((O/'results.json').read_bytes());c=Counter()
 for site,ss in z.items():
  maps=pg.sp.source_man(site);orig={x.name:x for x in pg.sp.imgs(site)};arms={k:Counter() for k in 'FGZP'};hits=Counter();ref=Counter();gtm={x.name:x for x in pg.sp.imgs(site,True)};chosen=[n for n in ss if ss[n]['prior']][::60][:3]
  if len(chosen)<3:chosen=sorted([n for n in ss if ss[n]['prior']]);chosen=[chosen[0],chosen[len(chosen)//2],chosen[-1]]
  for nm,row in ss.items():
   prior=row['prior'];now=old[site][nm];added=row['new']
   if prior:
    s=old[site][prior];src=[s['pts'][i] for i in s['arms']['G']];ff=np.load(D/site/(Path(nm).stem+'.npz'));p,m=ff['p'],ff['m'];ground=np.isin(pg.sp.ade(site,nm,maps),[3,6,11]);assert propose2(src,now['pts'],ground,p,m)==added;c.update(dict(pairs=1,tracked_feature_pairs=len(p),checked_source_ends=len(src)))
    if nm in chosen:
     images=[cv2.cvtColor(np.array(pg.Image.open(orig[k]).convert('RGB')),cv2.COLOR_RGB2GRAY) for k in (prior,nm)];pp,mm=tracked(*images);assert np.array_equal(pp,p) and np.array_equal(mm,m);c['replayed_pairs']+=1
   else:assert not any(added.values())
   gt=np.array(pg.Image.open(gtm[nm]));targets=pa.ends(gt==2);cats=['pos' if pa.val(t,np.isin(gt,[3,4]))>=21 else 'unknown' if pa.val(t,gt==11)>=21 else 'neg' for t in targets];ref.update(cats);a=[now['pts'][i] for i in now['arms']['G']];mt=match(a,targets);arms['G'].update(cats[mt[i]] if i in mt else 'unmatched' for i in range(len(a)));left=[j for j in range(len(targets)) if j not in set(mt.values())]
   for k,pts in added.items():
    pair=match(pts,[targets[j] for j in left]);labels=[cats[left[pair[i]]] if i in pair else 'unmatched' for i in range(len(pts))];arms[k].update(labels);hits[k]+=('pos' in labels);c['new_points_all_controls']+=len(pts)
   c['frames']+=1
  r=rep['sites'][site];assert arms=={k:Counter(v) for k,v in r['methods'].items()} and ref==Counter(r['reference']) and hits==Counter(r['hit_frames'])
 out=dict(c,mismatches=0);dump(O/'audit.json',out);print(out)
if __name__=='__main__':main()
