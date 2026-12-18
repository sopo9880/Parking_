import numpy as np,cv2
def idx_grid():return [np.arange(96).reshape(8,12)[y:y+2,x:x+3].ravel() for y in range(0,8,2) for x in range(0,12,3)]
def cover(mask,g):
 ii=cv2.integral(np.asarray(mask!=0,np.uint8),sdepth=cv2.CV_32S);x,y=g.T;l,r=x-12,x+13;t,b=y-12,y+13
 return ii[b,r]-ii[t,r]-ii[b,l]+ii[t,l]
def stability(images,g):
 a=np.array([[im[y-12:y+13,x-12:x+13].ravel() for x,y in g] for im in images],np.float32);sd=np.median(a.std(2),axis=0);a-=a.mean(2,keepdims=True);a/=np.maximum(.00001,np.linalg.norm(a,axis=2,keepdims=True));v=np.einsum('igp,jgp->ijg',a,a,optimize=True);return np.median(v[np.triu_indices(len(a),1)],axis=0)*np.minimum(1,sd/20)
def choose(st,prior,now):
 freq=(prior>=63).mean(0);area=prior.mean(0);out={k:[] for k in 'SVCHR'}
 for ix in idx_grid():
    fields={'S':[-st],'V':[freq,area,-st],'C':[now>=63,now,-st],'H':[now>=63,freq,area,now,-st]}
    for k,fs in fields.items():
        ind=np.lexsort(tuple([ix]+[v[ix] for v in fs[::-1]]));out[k].append(int(ix[ind[0]]))
    h=out['H'][-1];out['R'].append(h if now[h]<63 and freq[h]<=.25 else -1)
 return out
def eligible(g,zone,wh,shape):
 if zone is None:return np.ones(len(g),bool)
 x,y,w,h=zone;scale=np.array(wh)/np.array(shape[::-1]);lo=(g-12)*scale;hi=(g+13)*scale
 return np.all(lo>=[x,y],1)&np.all(hi<=[x+w,y+h],1)

