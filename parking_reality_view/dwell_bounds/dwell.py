import numpy as np
HZ=25;V=.25
CONDS=[(d,off) for d in (25,125,250) for off in (0,d//2)]
def chunks(mask):
 v=np.pad(np.asarray(mask,bool).astype(np.int8),1);w=np.diff(v);return list(zip(np.flatnonzero(w==1).tolist(),(np.flatnonzero(w==-1)-1).tolist()))
def state(x):
 valid=np.isfinite(x).all(1);sp=np.linalg.norm(np.diff(x,axis=0),axis=1)*HZ;out=np.full(len(x),-1,np.int8);ok=valid[1:]&valid[:-1];out[1:][ok]=(sp[ok]<=V).astype('i1');return out
def propose(times,x,label):
 times=np.asarray(times,int);assert len(times)==len(x)==len(label);out=[];censor=0
 for i,j in chunks(label==1):
    if i==0 or j+1==len(times) or label[i-1]!=0 or label[j+1]!=0:censor+=1;continue
    steps=np.linalg.norm(np.diff(x[i:j+1],axis=0),axis=1);caps=V*np.diff(times[i:j+1])/HZ+.001;bad=bool(np.any(steps>caps));t=times[[i-1,i,j,j+1]].tolist();out.append(t+[bad]);
 return out,censor
def truth(s):
 ix=np.full(len(s),-1,int);events={};cens=0
 for a,b in chunks(s==1):
    ix[a:b+1]=a;complete=a>0 and b+1<len(s) and s[a-1]==0 and s[b+1]==0;events[a]=(b-a+1,bool(complete));cens+=not complete
 return ix,events,cens

