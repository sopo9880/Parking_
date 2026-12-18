import numpy as np,cv2
METHODS='UTSA'
def grid(shape):
 h,w=shape;xs=np.linspace(48,w-49,12).round().astype(int);ys=np.linspace(48,h-49,8).round().astype(int);return np.array([(x,y) for y in ys for x in xs])
def layout(images):
 g=grid(images[0].shape);patches=np.array([[im[y-12:y+13,x-12:x+13].ravel() for x,y in g] for im in images],np.float32)
 contrast=np.median(patches.std(2),axis=0);v=patches-patches.mean(2,keepdims=True);v/=np.maximum(.00001,np.linalg.norm(v,axis=2,keepdims=True))
 sim=np.einsum('igp,jgp->ijg',v,v,optimize=True);s=np.median(sim[np.triu_indices(len(images),1)],axis=0)*np.minimum(1,contrast/20)
 ids=np.arange(96).reshape(8,12);sel={'A':list(range(96)),**{k:[] for k in 'UTS'}}
 for yy in range(4):
    for xx in range(4):
        a=ids[yy*2:yy*2+2,xx*3:xx*3+3].ravel();dist=((g[a]-g[a].mean(0))**2).sum(1);sel['U'].append(int(a[np.argmin(dist)]));sel['T'].append(int(a[np.argmax(contrast[a])]));sel['S'].append(int(a[np.argmax(s[a])]))
 return sel
def proposals(a,b):
 g=grid(a.shape);ds=[]
 for x,y in g:
    patch=a[y-12:y+13,x-12:x+13];area=b[y-44:y+45,x-44:x+45]
    if np.std(patch)<1e-7 or np.std(area)<1e-7:ds.append(None);continue
    cc=cv2.matchTemplate(area,patch,cv2.TM_CCOEFF_NORMED);v,u=np.unravel_index(cc.argmax(),cc.shape);pk=cc[v,u];cc[max(0,v-2):v+3,max(0,u-2):u+3]=-2
    ds.append((int(u)-32,int(v)-32) if pk>=.65 and pk-float(cc.max())>=.04 else None)
 return ds
def combine(g,ds,sel):
 ids=[i for i in sel if ds[i] is not None]
 if len(ids)<4:return None
 off=np.array([ds[i] for i in ids]);dist=((off[:,None]-off[None])**2).sum(2);ins=dist<=4;j=max(range(len(ids)),key=lambda i:(int(ins[i].sum()),-int(dist[i,ins[i]].sum()),-i));take=ins[j]
 if take.sum()<4 or np.any(np.ptp(g[np.array(ids)[take]],axis=0)<20):return None
 return np.median(off[take],axis=0).tolist()
def run(a,b,sel):
 g=grid(a.shape);d=proposals(a,b);return {k:combine(g,d,v) for k,v in sel.items()}

