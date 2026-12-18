import cv2,numpy as np

def prep(im):
 if im is None or im.ndim not in (2,3):raise ValueError('need two readable images')
 h,w=im.shape[:2];
 if min(h,w)<24:raise ValueError('image too small')
 x=cv2.resize(im,(640,round(h*640/w)),interpolation=cv2.INTER_AREA);return cv2.cvtColor(x,cv2.COLOR_BGR2GRAY) if x.ndim==3 else x

def pairs(x,side,seed):
 h,w=x.shape;blur=cv2.GaussianBlur(x,(0,0),4);b=x.copy();sl=slice(w//2,None) if side else slice(0,w//2);b[:,sl]=blur[:,sl];rng=np.random.default_rng(seed);n1=rng.normal(0,8,x.shape);n2=rng.normal(0,8,x.shape);rnd=lambda a,n:np.clip(np.rint(a.astype(float)+n),0,255).astype(np.uint8);j=cv2.copyMakeBorder(b,0,0,1,0,cv2.BORDER_REFLECT101)[:,:w];a=rnd(b,n1);return dict(N=(rnd(x,n1),rnd(x,n2)),I=(a,rnd(b,n2)),F=(a,a),J=(a,rnd(j,n2)),O=(b,b))
def grid(a):
 h,w=a.shape;return [a[i*h//2:(i+1)*h//2,j*w//2:(j+1)*w//2] for i in range(2) for j in range(2)]
def terms(x):
 a=x.astype(float);q=np.s_[5:-5,5:-5];return [cv2.Laplacian(a,cv2.CV_64F,ksize=1)[q],cv2.Sobel(a,cv2.CV_64F,1,0,ksize=3)[q],cv2.Sobel(a,cv2.CV_64F,0,1,ksize=3)[q]]
def ref(x):
 a=x.astype(float);h,w=a.shape;q=lambda i,j:a[5+i:h-5+i,5+j:w-5+j];return (q(-1,0)+q(1,0)+q(0,-1)+q(0,1)-4*q(0,0),q(-1,1)+2*q(0,1)+q(1,1)-q(-1,-1)-2*q(0,-1)-q(1,-1),q(1,-1)+2*q(1,0)+q(1,1)-q(-1,-1)-2*q(-1,0)-q(-1,1))
def coefficient(a,b):
 v=np.array([float(np.mean(f*g)) for f,g in zip(a,b)]);return np.sqrt((max(0.,v[0])+1)/(max(0.,v[1]+v[2])+1)),v[0]<=0
def alerts(q):
 a=np.array(q).reshape(2,2);return (a<.65*a[:,::-1]).reshape(4)
def predict(a,b,audit=False):
 if a.shape!=b.shape:raise ValueError('equal image shape required')
 out={k:[] for k in 'SAC'};neg=[]
 for x,y in zip(grid(a),grid(b)):
    t=terms(x);s=terms(y);m=[(v+w)/2 for v,w in zip(t,s)];out['S'].append(coefficient(t,t)[0]);out['A'].append(coefficient(m,m)[0]);v,n=coefficient(t,s);out['C'].append(v);neg.append(bool(n));
    if audit:
        for z,q in [(x,t),(y,s)]:assert all(np.allclose(u,w,atol=1e-9,rtol=0) for u,w in zip(ref(z),q))
        n0=np.array([np.mean((i+j)**2-(i-j)**2)/4 for i,j in zip(ref(x),ref(y))]);v0=np.sqrt((max(0.,n0[0])+1)/(max(0.,n0[1:].sum())+1));assert abs(v0-v)<1e-10
 return {k:alerts(v) for k,v in out.items()},neg

