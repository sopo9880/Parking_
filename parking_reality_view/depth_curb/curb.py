import numpy as np
def features(shape):
 h,w=shape;y,x=np.indices(shape);return np.stack([x.ravel()/w,y.ravel()/h,np.ones(h*w)],1)
def fit(z,first,margin):
 h,w=z.shape;y,x=np.indices(z.shape);a=features(z.shape);idx=(y/h>=.35)&(x%4==0)&(y%4==0)&(first==6)&(margin>=np.log(9));X=a[idx.ravel()];lo,hi=np.quantile(z,[.05,.95])
 if X.shape[0]<60 or hi<=lo or np.linalg.matrix_rank(X)<3:return None
 dn=(z.astype(float).ravel()-lo)/(hi-lo);v=dn[idx.ravel()];ww=np.ones(len(v))
 for j in range(4):
  sw=np.sqrt(ww);beta=np.linalg.lstsq(X*sw[:,None],v*sw,rcond=None)[0];err=abs(X@beta-v);ww=np.minimum(1,.065/np.maximum(err,1e-15))
 return ((abs(a@beta-dn)<=.065).reshape(z.shape),beta)
def freeze(first,second,margin,depth):
 yy=np.arange(first.shape[0])[:,None]/first.shape[0];cand=(((first==6)&(second==11))|((first==11)&(second==6)))&(margin<=np.log(3))&(yy>=.3);pos=np.flatnonzero(cand);semantic=(first.ravel()[pos]==6);geo=fit(depth,first,margin);fl=fit(depth[:,::-1],first,margin);out={};s=semantic.astype('int8')
 out['S']=s.copy()
 def read(f):
  return np.full(len(pos),-1,'int8') if f is None else f[0].ravel()[pos].astype('int8')
 pr=read(geo);fr=read(fl);out['P']=pr;out['K']=np.where(pr==s,s,-1);out['F']=np.where(fr==s,s,-1);nr=np.count_nonzero(out['K']!=-1);order=np.lexsort((pos,-margin.ravel()[pos]));e=np.full(len(pos),-1,'int8');e[order[:nr]]=s[order[:nr]];out['E']=e;return pos,out,geo is not None
def summary(pred,gt):
 # 1 road; 0 pavement; -1 explicit unknown. All other labeled classes count as incorrect.
 valid=gt!=11;ans=(pred>=0)&valid;rr=gt==3;pp=gt==4
 return dict(raw_issued=int(np.sum(pred>=0)),issued=int(ans.sum()),correct=int(np.sum(ans&(((pred==1)&rr)|((pred==0)&pp)))),road_correct=int(np.sum(ans&(pred==1)&rr)),pavement_as_road=int(np.sum(ans&(pred==1)&pp)),true_pavement_answered=int(np.sum(ans&pp)),true_road_answered=int(np.sum(ans&rr)))

