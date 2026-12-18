import cv2,numpy as np
def altered(im,side):
 h,w=im.shape[:2];mid=w//2;out=im.copy();q=slice(0,mid) if side==0 else slice(mid,w);out[:,q]=cv2.GaussianBlur(im,(0,0),4*w/640)[:,q];dark=np.rint(im.astype(np.float32)*.55).astype(np.uint8);return {'N':im,'B':out,'T':dark}
def features(im):
 h,w=im.shape[:2];s=cv2.resize(im,(640,round(h*640/w)),interpolation=cv2.INTER_AREA);s=cv2.cvtColor(s,cv2.COLOR_BGR2GRAY).astype(np.float32);h,w=s.shape
 def calc(a):
    l=np.abs(cv2.Laplacian(a,cv2.CV_32F,ksize=1))[4:-4,4:-4].mean();x=np.abs(cv2.Sobel(a,cv2.CV_32F,1,0,ksize=3))[4:-4,4:-4].mean();y=np.abs(cv2.Sobel(a,cv2.CV_32F,0,1,ksize=3))[4:-4,4:-4].mean();return [float(l),float(l/(x+y+1))]
 return np.array([calc(s)]+[calc(s[i*h//2:(i+1)*h//2,j*w//2:(j+1)*w//2]) for i in range(2) for j in range(2)])
def alarms(x,ref):
 x=np.asarray(x);ref=np.asarray(ref);a=x<.55*ref;return {'A':a[1:,0].astype(int).tolist(),'R':a[1:,1].astype(int).tolist(),'W':[int(a[0,1])]*4}
def quad(box,w,h):
 a=np.array(box).reshape(-1,4);xy=(a[:,:2]+a[:,2:])/2;return 2*(xy[:,1]>=h//2).astype(int)+(xy[:,0]>=w//2).astype(int)

