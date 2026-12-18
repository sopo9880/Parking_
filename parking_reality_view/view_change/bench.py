from pathlib import Path
import sys,json,hashlib,os,math,time
from collections import defaultdict
import numpy as np,cv2
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'observation_map'))
from io_public import LAB,SRC,RAW,inventory,canonical,put,sha
from data import unpack,fetch
from estimate import features,matches,solve,points,at
OUT=ROOT/'reports'/'view-change';STORE=Path(os.environ.get('VC01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingViewChange20261218'))
def image(f,r):
 im,=list(fetch(f,r));h,w=im.shape[:2];v=cv2.resize(im,(640,round(h*640/w)),interpolation=cv2.INTER_AREA)
 return cv2.cvtColor(v,cv2.COLOR_BGR2GRAY)
def refmask(i,r,shape):
 p=LAB/'public'/f'{i:04d}-0.json';obj=json.loads(p.read_bytes());assert (obj['index'],obj['pixel'],obj['part'])==(i,r['pixel'],0)
 w,h=r['size'];canvas=np.zeros((h,w),np.uint8)
 for it in obj['out']['masks']['H']:
    x,y,dx,dy,_=it
    if dx:canvas[y:y+dy,x:x+dx]|=unpack(it)
 return cv2.resize(canvas,shape[::-1],interpolation=cv2.INTER_NEAREST)
def known(shape,key):
 h,w=shape
 if key=='fixed':return np.array([[1.,0,0],[0,1,0]])
 if key=='shift':return np.array([[1.,0,12],[0,1,-8]])
 m=cv2.getRotationMatrix2D((w/2,h/2),2.,1.025);m[:,2]+=[-9,4];return m
def warp(im,m):
 return cv2.warpAffine(im,m,im.shape[::-1],flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101)
def make(im,mask,kind):
 if kind=='flat':return np.full_like(im,128)
 h,w=im.shape
 if kind=='mosaic':
    # 16 independently relocated tiles. No single global SIM(2) explains this permutation.
    order=[6,1,15,3,0,10,12,9,5,2,14,8,11,7,4,13];out=np.zeros_like(im)
    ys=np.arange(5)*h//4;xs=np.arange(5)*w//4
    for j,k in enumerate(order):
        a,b=divmod(j,4);c,d=divmod(k,4);tile=im[ys[c]:ys[c+1],xs[d]:xs[d+1]];out[ys[a]:ys[a+1],xs[b]:xs[b+1]]=cv2.resize(tile,(xs[b+1]-xs[b],ys[a+1]-ys[a]))
    return out
 m=known(im.shape,kind)
 if kind=='foreground':
    # Inpaint the old silhouettes, then put translated foreground back before background warp.
    mark=cv2.dilate(mask,np.ones((5,5),np.uint8));bg=cv2.inpaint(im,mark,3,cv2.INPAINT_TELEA);dm=np.array([[1.,0,20],[0,1,7]]);v=warp(im,dm);sel=cv2.warpAffine(mark,dm,(w,h),flags=cv2.INTER_NEAREST).astype(bool);bg[sel]=v[sel];im=bg
 t=warp(im,m)
 return np.clip(t.astype(np.float32)*.82+16,0,255).astype(np.uint8)
def calc(ref,target,rfeats,drop):
 methods={};ms={};a={}
 for method in ('O','S'):
    t=time.perf_counter();f=features(target,method);pos=matches(rfeats[method],f,method=='O');ms[method]=int(1000*(time.perf_counter()-t));a[method]=pos
 for k in ('O','S','G','B'):
    src='O' if k=='O' else 'S';m=solve(*a[src],ref.shape,k in 'GB',drop if k=='B' else None);methods[k]=None if m is None else m.tolist()
 return methods,ms
def sample(rows):
 clips=defaultdict(list)
 for i,r in enumerate(rows):
    if r['source']=='cnr':
        cam,day,t=r['key'].split('/');clips[cam,day].append((int(t),i))
 for (cam,day),items in sorted(clips.items()):
    items.sort();yield ('dev' if cam=='1' else 'CNR'),'cam'+cam,items[len(items)//4][1],items[-1][1]
 for tag,cut in [('day','train/'),('night','validation/')]:
    ids=sorted((r['pixel'],i) for i,r in enumerate(rows) if r['source']=='ndis' and r['key'].startswith(cut))[:20]
    for _,i in ids:yield 'NDIS',tag,i,None
def run():
 rows=inventory();path=SRC/'public-private.bin';assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==RAW['public'][0]
 hashes={g:hashlib.sha256() for g in ('dev','CNR','NDIS')};n=defaultdict(int)
 with path.open('rb') as f:
    for stage,group,i,j in sample(rows):
        r=rows[i];im=image(f,r);mask=refmask(i,r,im.shape);drop=cv2.dilate(mask,np.ones((11,11),np.uint8))
        rf={k:features(im,k) for k in ('O','S')};res={}
        for key in ('fixed','shift','rotate','foreground','flat','mosaic'):
            res[key]=calc(im,make(im,mask,key),rf,drop)[0]
        if j is not None:
            target=image(f,rows[j]);res['native']=calc(im,target,rf,drop)[0];res['native_plus']=calc(im,warp(target,known(im.shape,'rotate')),rf,drop)[0]
        b=canonical(dict(stage=stage,group=group,shape=im.shape,ref=r['pixel'],target=None if j is None else rows[j]['pixel'],pred=res));put(STORE/f'{i}.json',b);hashes[stage].update(hashlib.sha256(b).digest());n[stage]+=1
        if sum(n.values())%20==0:print('sealed',dict(n),flush=True)
 put(OUT/'seal.json',canonical(dict(n=n,sha={k:h.hexdigest() for k,h in hashes.items()},opencv=cv2.__version__)));print(n,flush=True)
if __name__=='__main__':run()

