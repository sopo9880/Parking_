from common import *
from collections import Counter,defaultdict
from anchor_data import data_for
sys.path.insert(0,str(R/'bay_heatmap'));from math_bay import grid as baygrid,zone_mask,label,matches
def independent_grid(aa):
 pp=[]
 for a,b,c,d in aa:
  row=[]
  for y in [-.16,-.08,0.,.08,.16]:
   for x in [-.16,-.08,0.,.08,.16]:
    row.append([min(1279,max(0,int(np.floor(((a+c)/2+(c-a)*x)*1280)))),min(719,max(0,int(np.floor(((b+d)/2+(d-b)*y)*720))))])
  pp.append(row)
 return np.array(pp)
def ray(p,labels):
 shape=p.shape[:-1];px,py=p.reshape(-1,2).T;out=np.zeros(len(px),bool)
 for a in labels:
  for poly in a['segmentation']:
   v=np.asarray(poly,np.float32).astype(float).reshape(-1,2);x,y=v.T;idx=np.flatnonzero(~out&(px>=min(x))&(px<=max(x))&(py>=min(y))&(py<=max(y)))
   if not len(idx):continue
   ax=px[idx,None];ay=py[idx,None];nx=np.roll(x,-1);ny=np.roll(y,-1);dx=nx-x;dy=ny-y;cross=(ax-x)*dy-(ay-y)*dx
   on=((cross==0)&(ax>=np.minimum(x,nx))&(ax<=np.maximum(x,nx))&(ay>=np.minimum(y,ny))&(ay<=np.maximum(y,ny))).any(1)
   w=np.logical_xor.reduce(((y>ay)!=(ny>ay)) & (np.where(dy>0,cross<0,cross>0)),axis=1)
   out[idx]=on|w
 return out.reshape(shape)
def bits(points,z,mirror=False,rect=False):
 x,y=points.transpose(2,0,1)
 if mirror:x=1279-x
 v=np.zeros(x.shape,bool)
 if rect:
  for l,t,r,b in z['boxes']:v|=(l<=x)&(r>x)&(t<=y)&(b>y)
 else:
  for m in z['H']:
   l,t,w,h=m[:4];sel=(l<=x)&(l+w>x)&(t<=y)&(t+h>y)
   if np.any(sel):v[sel]|=unpack(m)[y[sel]-t,x[sel]-l].astype(bool)
 return v
def vote(arr):return arr[:,12]&(arr.sum(1)>=13)
def main():
 s=json.loads((O/'results.json').read_bytes());f=D/'frozen.json';assert sha(f)==s['seal'];v=json.loads(f.read_bytes());old,_,ep=inputs();nf=ng=na=nrows=0
 for site,g in old.items():
  raw=np.array(g['anchors']);allpt=independent_grid(raw);cn=baygrid((raw[:,:2]+raw[:,2:])*[640,360],(720,1280));ref=[(None,0,str(r['uid']),1) for r in g['rows']];ca,_=data_for(site,ref,'cars');sp,_=data_for(site,ref,'spots');cube=defaultdict(Counter)
  for rr,sv in zip(g['rows'],v[site],strict=True):
   ids=sv['J'];pt=allpt[ids];key=str(rr['uid']);q=record(rr['index'])['result'];a=bits(pt,q);mm=bits(pt,q,True);bb=bits(pt,q,rect=True);hs=set(np.asarray(ids)[vote(a)]);assert hs==set(sv['H'])
   for k,bl in [('X',bb),('M',mm)]:
    assert set(sv[k])==set(sorted(ids,key=lambda j:(-int(bl[ids.index(j),12]),-sum(bl[ids.index(j)].astype(int)),j))[:len(hs)])
   z,anns=ca.get(key,(None,[]));truth=vote(ray(pt,anns));zone,ss=sp[key];loc=np.flatnonzero(zone_mask(cn,zone,(720,1280)));tar=label((zone,ss),(720,1280));mp={int(loc[i]):int(tar[j,3]) for i,j in matches(cn[loc],tar)};area=set(loc);nf+=1;ng+=len(ids)*25;na+=len(ids)*3;nrows+=len(ids)
   for j,i in enumerate(ids):
    x,y=pt[j].T;ok=key in ca and (z is None or min(x)>=z[0] and max(x)<=z[0]+z[2] and min(y)>=z[1] and max(y)<=z[1]+z[3]);t='unknown' if not ok else 'projected' if truth[j] else 'clear';fate='outside' if i not in area else 'unmatched' if i not in mp else 'occupied' if mp[i] else 'vacant';c=cube[fate];c[t]+=1
    for arm in 'HXM':
     if i in sv[arm]:c[arm+'_'+t]+=1
  for k,c in s['sites'][site]['rows'].items():assert Counter(c)==cube[k],(site,k,Counter(c),cube[k])
 out=dict(frames=nf,regions=nrows,reference_gridpoints=ng,operating_arm_decisions=na,mismatches=0);dump(O/'audit.json',out);print(out)
if __name__=='__main__':main()
