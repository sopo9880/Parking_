from pgio import *
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from collections import Counter
def ends(mask):
 h,w=mask.shape;labels,n=ndimage.label(mask,np.ones((3,3),np.uint8));ans=[]
 for i,bb in enumerate(ndimage.find_objects(labels),1):
  if bb is None:continue
  u=labels[bb]==i;y,x=np.where(u);Y,X=u.shape
  if len(y)<12 or Y<8 or Y<X:continue
  yy=bb[0].stop-1;xx=bb[1].start+int(np.median(x[y>=Y-2]))
  if yy+6<=h-1 and 3<=xx<=w-4:ans.append([xx,yy])
 return sorted(ans,key=lambda q:(q[1],q[0]))
def val(p,m,mirror=False):
 x,y=p;w=m.shape[1];x=(w-1-x) if mirror else x;return sum(int(m[r,c]) for r in range(y+1,y+7) for c in range(x-3,x+4))
def main():
 sol=json.loads((D/'frozen.json').read_bytes());rep=json.loads((O/'results.json').read_bytes());src=source();npred=nref=nf=0;matched=0
 for ds in sol:
  aa=sp.source_man(ds);ct={k:Counter() for k in 'AGYM'};tot=Counter()
  for gt in sp.imgs(ds,True):
   nm=gt.name;x=D/'frozen.json';file=sp.D/ds/nm;assert sha(file)==src[ds][nm];pp=ends(np.array(Image.open(file))>=2);g=np.array(Image.open(gt));qq=ends(g==2);assert pp==sol[ds][nm]['pts'];eg=np.isin(sp.ade(ds,nm,aa),[3,6,11]);ev=[val(p,eg) for p in pp];v=['pos' if val(p,np.isin(g,[3,4]))>=21 else 'unknown' if val(p,g==11)>=21 else 'neg' for p in qq];tot.update(v);im=list(range(len(pp)));gw=[i for i in im if ev[i]>=21];N=len(gw);arms=dict(A=im,G=gw,Y=sorted(sorted(im,key=lambda i:(-pp[i][1],pp[i][0],i))[:N]),M=sorted(sorted(im,key=lambda i:(-val(pp[i],eg,True),i))[:N]));assert arms==sol[ds][nm]['arms']
   m={}
   if len(pp) and len(qq):
    dist=np.asarray([[((u-v0)**2+(y-v1)**2)**.5 for v0,v1 in qq] for u,y in pp]);ok=dist<=6;card=int((maximum_bipartite_matching(csr_matrix(ok),perm_type='column')>=0).sum());rr,cc=linear_sum_assignment(np.where(ok,dist,1.e5));m={r:c for r,c in zip(rr,cc) if ok[r,c]};assert len(m)==card
   for k,indices in arms.items():ct[k].update(v[m[i]] if i in m else 'unmatched' for i in indices)
   matched+=len(m);nf+=1;npred+=len(pp);nref+=len(qq)
  assert tot==Counter(rep['sites'][ds]['ref'])
  for k,cc in ct.items():assert cc==Counter(rep['sites'][ds]['methods'][k])
 d=dict(frames=nf,raw_endpoints=npred,reference_endpoints=nref,spatial_matches=matched,mismatches=0);dump(O/'audit.json',d);print(d)
if __name__=='__main__':main()
