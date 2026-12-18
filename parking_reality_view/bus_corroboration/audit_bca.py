from bca_io import *
import numpy as np, math
from collections import Counter
def samebox(a,b):
 a=np.asarray(a);b=np.asarray(b);wh=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]));i=float(np.prod(wh));s=float(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2]));return s-i>0 and 3*i>=s
def main():
 r=json.loads((O/'results.json').read_bytes());ref=json.loads((D/'frozen.json').read_bytes());h=0;obs={}
 with zipfile.ZipFile(LAB) as z:
  for c in range(6):
   b=readsource(c);pack=[]
   for j,t in enumerate(b[121:]):
    nn=[]
    for a in t:
     votes={idx for idx,s in enumerate(b[:121]) if any(samebox(a,k) for k in s)};nn.append(len(votes)*4<121);h+=1
    assert nn==ref[c][j];nm=f'bounding_boxes_EPFL_cross/gt_files242_bus/visible_frame/det_frame{122+j}_cam{c}.txt';gg=[list(map(float,v.split())) for v in z.read(nm).splitlines()] if nm in z.NameToInfo else [];n=[v for v,ok in zip(t,nn) if ok];pack.append((bool(gg),bool(t),bool(n),any(samebox(a,g) for a in t for g in gg),any(samebox(a,g) for a in n for g in gg)))
   obs[c]=pack
 count=0;nullcount=0;dropn=0
 def card(tt,pred,loc=None):
  sc=Counter()
  for i,(t,v) in enumerate(zip(tt,pred)):
   sc[('tp' if t else 'fp') if v else ('fn' if t else 'tn')]+=1
   if v and loc is not None:sc['local2plus' if loc[i]>=2 else 'local1' if loc[i] else 'local0']+=1
  return sc
 for trip in (0,1):
  rows=[obs[3*trip+i] for i in range(3)];gt=[any(k[0] for k in v) for v in zip(*rows)]
  for q,b,m,l in [('A',1,1,3),('B',1,2,3),('C',2,1,4),('D',2,2,4)]:
   c=card(gt,[sum(k[b] for k in v)>=m for v in zip(*rows)],[sum(k[l] for k in v) for v in zip(*rows)]);assert c==Counter(r['by_trio'][str(trip)][q]);count+=len(gt)
  ct=Counter()
  for k in range(1,121):
   ss=[int(rows[0][i][2])+int(rows[1][(i-k)%121][2])+int(rows[2][(i+k)%121][2]) for i in range(121)];ct[card(gt,[v>=2 for v in ss])['tp']]+=1;nullcount+=121
  assert ct==Counter({int(k):v for k,v in r['nulls'][trip]['histogram'].items()})
  for i in range(3):
   s=[sum(row[j][2] for m,row in enumerate(rows) if m!=i) for j in range(121)]
   for n,key in [(1,'one'),(2,'both')]:
    assert card(gt,[v>=n for v in s])==Counter(r['disconnected'][str(3*trip+i)][key]);dropn+=121
 out=dict(mismatches=0,individual_repeat_decisions=h,real_group_alerts=count,shift_control_alerts=nullcount,disconnect_alerts=dropn);dump(O/'audit.json',out);print(out)
if __name__=='__main__':main()

