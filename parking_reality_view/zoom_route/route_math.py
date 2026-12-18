import numpy as np
def geom(x,y,h,w):
    l=int(round(x*w));t=int(round(y*h));r=min(w,l+w//2);b=min(h,t+h//2);dx=int(round(w/12));dy=int(round(h/12))
    return (l,t,r,b),(max(0,l-dx),max(0,t-dy),min(w,r+dx),min(h,b+dy))
def weights(x,y):
    a=np.arange(16)/16;b=np.arange(9)/9;h=np.maximum(0,np.minimum(a+1/16,x+.5)-np.maximum(a,x))*16;v=np.maximum(0,np.minimum(b+1/9,y+.5)-np.maximum(b,y))*9;return v[:,None]*h[None]
def routes(hb,m,shape,j):
    h,w=shape;hb=np.asarray(hb,float).reshape(-1,4);c=(hb[:,:2]+hb[:,2:])/2/[w,h];c=np.clip(c,0,1-1e-9);a=(np.maximum(0,hb[:,2:]-hb[:,:2])/[w,h]).prod(1)
    xy=((c*[16,9]).astype(int));hist=np.zeros((9,16));np.add.at(hist,(xy[:,1],xy[:,0]),1);res=np.maximum(0,np.array(m)-hist);quad=[(x,y) for y in [0,.5] for x in [0,.5]];win=[(x/8,y/8) for y in range(5) for x in range(5)]
    def choose(ls,fn):return max(ls,key=fn)
    def sm(q):return float((weights(*q)*res).sum())
    def tiny(q):
        inside=np.all((c>=q)&(c<np.array(q)+.5),axis=1);return float(np.sum(1/np.sqrt(np.maximum(.001,a[inside]))))
    return dict(B=quad[j%4],Y=choose(quad,tiny),D=choose(quad,sm),W=choose(win,sm))

