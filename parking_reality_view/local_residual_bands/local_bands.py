import math,numpy as np
METHODS=('D','P','L','N','K')
def xval(c,a,z):return np.array([math.log1p(c),(a-c)/math.sqrt(c+1),(z-c)/math.sqrt(c+1)])
def bounds(c,low,high):
    lo=max(0,math.ceil(c+math.sqrt(c+1)*low-1e-10));hi=max(0,math.floor(c+math.sqrt(c+1)*high+1e-10))
    if lo<=hi:return [lo,hi,0]
    mid=max(0,math.floor(c+math.sqrt(c+1)*(low+high)/2+.5));return [mid,mid,1]
def ranks(n):
    return (n+1)//60-1,(59*(n+1)+59)//60-1
class Model:
    def __init__(self,rows,q):
        self.q=q;self.g=np.array([g for g,*_ in rows]);v=np.stack([xval(c,a,z) for g,c,a,z,y in rows]);self.std=np.maximum(.2,v.std(0));self.x=v/self.std;self.r=np.array([(y-c)/math.sqrt(c+1) for g,c,a,z,y in rows]);self.idx=np.arange(len(rows))
    def neighbors(self,c,a,z):
        v=xval(c,a,z)/self.std;d=(self.x-v)**2;l=np.argsort(d[:,0],kind='stable');n=np.argsort(d.sum(1),kind='stable')
        return {'P':self.idx,'L':l[:90],'N':n[:90],'K':np.concatenate([n[self.g[n]==g][:18] for g in sorted(set(self.g))])}
    def bands(self,c,a,z):
        rr=self.q*(math.sqrt(c+1)+abs(a-c));out={'D':[max(0,math.ceil(c-rr-1e-10)),math.floor(c+rr+1e-10),0]}
        for k,i in self.neighbors(c,a,z).items():
            o=np.sort(self.r[i]);l,h=ranks(len(i));assert 0<=l<=h<len(o);out[k]=bounds(c,o[l],o[h])
        return out

