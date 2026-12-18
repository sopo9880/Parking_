from pathlib import Path
import os,sys,json,hashlib
from axis import *
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/axial-heading-memory';ST=Path(os.environ['LOCALAPPDATA'])/'ParkingAxialHeadingMemory01';os.environ.setdefault('MS_STORE',str(Path(os.environ['LOCALAPPDATA'])/'ParkingMotionSign20261217'));sys.path.insert(0,str(R/'motion_sign'))
from corpus import load_scene,TEST,AM
def sh(b):return hashlib.sha256(b).hexdigest()
def save(p,d):p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes((json.dumps(d,sort_keys=True,allow_nan=False,indent=1)+'\n').encode())
def code():return {n:sh((P/n).read_bytes())for n in ('axis.py','run.py','protocol.md')}
def dataset(i):
 raw,_,pins=load_scene(i,True);assert pins==json.loads((Path(os.environ['MS_STORE'])/f'seal-{i:02}.json').read_bytes())['pins']
 return raw[::int(12),:,:] # 0.48s, two-step displacement is 0.96s
def store(i,k):return ST/f'{i}-{k}.npz'
def preds(i):
 d=dataset(i);out={}
 for mode in ('base','stress'):
  mat=np.full((*d.shape[:2],3),np.nan)
  for j in range(d.shape[1]):
   for ix in chunks(np.isfinite(d[:,j,:3]).all(axis=1)):
    x,a=observations(d[ix,j,:2],d[ix,j,2]%pi,1836000+i*40000+j*23+int(ix[0]),mode=='stress')
    t=decide(x,a);q=reference(x,a);assert np.array_equal(np.isfinite(q),np.isfinite(t));ok=np.isfinite(t);assert np.all(np.cos(t[ok]-q[ok])>1-1e-9)
    mat[ix,j]=t
  file=store(i,mode);ST.mkdir(exist_ok=True);np.savez_compressed(file,p=mat);out[mode]=sh(file.read_bytes())
 return out
def freeze():
 data={str(i):preds(i) for i in TEST};save(O/'seal.json',dict(code=code(),outputs=data,clips=12))
def score():
 seal=json.loads((O/'seal.json').read_bytes());assert seal['code']==code();rows=[]
 for i in TEST:
  d=dataset(i);x,theta=d[:,:,:2],d[:,:,2];mask=np.isfinite(d[:,:,:3]).all(axis=2);delta=np.full_like(x,np.nan);delta[2:]=x[2:]-x[:-2];norm=np.linalg.norm(delta,axis=2);dot=delta[:,:,0]*np.cos(theta)+delta[:,:,1]*np.sin(theta);fwd=mask&(norm>=.4)&(dot>=.6*norm);rev=mask&(norm>=.4)&(dot<=-.6*norm);still=mask&(norm<.15);firstrev=np.zeros_like(mask)
  for j in range(mask.shape[1]):
   for ix in chunks(mask[:,j]):
    v=ix[(rev|fwd)[ix,j]]
    if len(v) and rev[v[0],j]:firstrev[ix,j]=True
  z=dict(period='AM' if i in AM else 'PM')
  for m in ('base','stress'):
   file=store(i,m);assert sh(file.read_bytes())==seal['outputs'][str(i)][m];pred=np.load(file,allow_pickle=False)['p'];zz={}
   for k,sel in [('all',mask),('forward',fwd),('reverse',rev),('still',still),('other',mask&~(fwd|rev|still)),('first_reverse',firstrev)]:
    w={}
    for a,j in zip('TIM',range(3)):
     p=pred[:,:,j];ok=sel&np.isfinite(p);hit=int(np.sum(np.cos((p-theta)[ok])>=np.cos(pi/6)));flip=int(np.sum(np.cos((p-theta)[ok])<0));check=np.abs((p[ok]-theta[ok]+pi)%(2*pi)-pi);assert int(np.sum(check<=pi/6))==hit and int(np.sum(check>pi/2))==flip
     w[a]=dict(total=int(sel.sum()),ans=int(ok.sum()),hit=hit,wrong_half=flip)
    zz[k]=w
   z[m]=zz
  rows.append(z)
 save(O/'measurements.json',rows);q=summary(rows);save(O/'summary.json',q);print(q['gates']);print(q['pool']['base'])
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()
