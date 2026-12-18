from up_io import *
from scipy import ndimage as ndi
from collections import Counter,defaultdict
def independent(r):
 b=r==87;labs,n=ndi.label(b,np.ones((3,3),np.uint8));v=np.zeros(b.shape,bool);c=v.copy()
 for h,sl in enumerate(ndi.find_objects(labs),1):
  if sl is None:continue
  u=labs[sl]==h;H=u.shape[0];ys,xs=np.where(u);rows={y:xs[ys==y].tolist() for y in set(ys.tolist())};vv=[];run=[]
  for i in range(H+1):
   q=rows.get(i,[]);w=max(q)-min(q)+1 if q else 0
   if H>=9 and 0<w<=max(3,(12*H)//100):run.append(i);continue
   if len(run)>=max(4,(H+4)//5):vv.extend(run)
   run=[]
  p=v[sl];cnt=0
  for y in vv:p[y,rows[y]]=True;cnt+=len(rows[y])
  for y,x in sorted(zip(ys.tolist(),xs.tolist()),key=lambda t:(-t[0],t[1]))[:cnt]:c[sl][y,x]=True
 return v,c,n
def main():
 f=D/'frozen.json';res=json.loads((O/'results.json').read_bytes());assert sha(f)==res['seal'];d=json.loads(f.read_bytes());N=comp=count=pc=0;bins=np.zeros(12,int);co=defaultdict(Counter);cat={42,93};tr={k:[0,0,0] for k in 'PUVC'}
 for gt in rg.files('testannot'):
  name=gt.name;raw=np.asarray(Image.open(rg.MASK/name));v,c,n=independent(raw);q=np.asarray(Image.open(D/name));assert sha(D/name)==d[name] and np.array_equal(v,q%2==1) and np.array_equal(c,q>=2);y=np.asarray(Image.open(gt));nd=(raw==42)|(raw==93);arms={'P':nd,'U':nd|(raw==87),'V':nd|v,'C':nd|c}
  for k,pr in arms.items():
   hist=np.bincount(y.flatten()*2+pr.flatten(),minlength=24).reshape(12,2);tr[k][0]+=int(hist[2,1]);tr[k][1]+=int(hist[:11,1].sum()-hist[2,1]);tr[k][2]+=int(hist[2,0])
  bins+=np.bincount(y[v],minlength=12);comp+=n;pc+=int(v.sum());count+=raw.size;N+=1
 for k,b in tr.items():assert dict(zip(('tp','fp','fn'),b))==res['counts']['all'][k]
 assert bins.tolist()==res['new_reference']['all'];out=dict(frames=N,pixels=count,components=comp,added=pc,mismatches=0);dump(O/'audit.json',out);print(out)
if __name__=='__main__':main()
