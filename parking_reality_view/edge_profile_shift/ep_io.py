from pathlib import Path
import json,sys,os,hashlib
P=Path(__file__).resolve().parent;ROOT=P.parent;sys.path.insert(0,str(ROOT/'view_change'))
from bench import inventory,SRC,RAW,image,refmask,sample,make,canonical,put,warp
from edge_math import *
STORE=Path(os.environ.get('EPS01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingEdgeProfileShift20261218'));OUT=ROOT/'reports/edge-profile-shift'
def read(p):return json.loads(p.read_bytes())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def shift(im,v):return warp(im,np.array([[1.,0.,v[0]],[0.,1.,v[1]]]))
def foreground(im,mask):
 m=cv2.dilate(mask,np.ones((5,5),np.uint8));bg=cv2.inpaint(im,m,3,cv2.INPAINT_TELEA);M=np.array([[1.,0.,16],[0.,1.,-8]]);w,h=im.shape[::-1];target=cv2.warpAffine(m,M,(w,h),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0;v=shift(im,[16,-8]);bg[target]=v[target];return bg
def tone(im):return np.clip(np.asarray(im,np.float32)*.82+16,0,255).astype(np.uint8)

