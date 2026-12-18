from collections import Counter
import numpy as np
DEV={'cam1','cam2','cam4','cam6'}
ARMS='CDPHM'
def grid(a,b,shape):
 h,w=shape;l,t=np.maximum(a[:2],b[:2]);r,v=np.minimum(a[2:],b[2:]);l,t=max(0,int(np.ceil(l-.5))),max(0,int(np.ceil(t-.5)));r,v=min(w,int(np.ceil(r-.5))),min(h,int(np.ceil(v-.5)));l+=(l%2);t+=(t%2)
 if l>=r or t>=v:return np.empty(0,int),np.empty(0,int)
 x,y=np.meshgrid(np.arange(l,r,2),np.arange(t,v,2));return x.ravel(),y.ravel()
def asp(a):return int(np.searchsorted([.85,1.3,2.],(a[2]-a[0])/max(1e-12,a[3]-a[1]),side='right'))
def uv(a,x,y):
 w,h=np.maximum(a[2:]-a[:2],1e-12);return (x+.5-a[0])/w,(y+.5-a[1])/h
def vals(p,x,y):
 inside=(x>=p.x)&(y>=p.y)&(x<p.r)&(y<p.b);z=np.zeros(len(x),bool);z[inside]=p.p[y[inside]-p.y,x[inside]-p.x]!=0;return z
def decide(a,b,x,y,one,two,prior):
 u,v=uv(a,x,y);k,j=uv(b,x,y);cc=((k-.5)**2+(j-.5)**2<(u-.5)**2+(v-.5)**2).astype(np.uint8)
 def like(box,u,v):return prior[asp(box),np.clip((v*16).astype(int),0,15),np.clip((u*16).astype(int),0,15)]
 pa,pb=like(a,u,v),like(b,k,j);pp=np.where(pa==pb,cc,pb>pa).astype(np.uint8);dd=np.where(a[3]==b[3],cc,b[3]>a[3]).astype(np.uint8);mm=np.where(one==two,2,two).astype(np.uint8);hh=np.where(mm==2,pp,mm).astype(np.uint8);return np.vstack([cc,dd,pp,hh,mm])
def encode(ref,a):
 c,d,p,h,m=a;return (((((np.asarray(ref,dtype=np.int32)*2+c)*2+d)*2+p)*2+h)*3+m)
def decode(n):
 m=n%3;n//=3;h=n%2;n//=2;p=n%2;n//=2;d=n%2;n//=2;c=n%2;n//=2;return n,(c,d,p,h,m)
def totals(hist):
 q=Counter();z={a:Counter()for a in ARMS}
 for index,num in enumerate(hist):
  if not num:continue
  r,arms=decode(index);w=int(num);q['samples']+=w;q[['owner_a','owner_b','neither','both','third_conflict'][r]]+=w
  for k,x in zip(ARMS,arms):
   s=z[k]
   if r<2:s['eligible']+=w;s['answered']+=w*(x<2);s['correct']+=w*(x==r)
   if r==2:s['neither']+=w;s['neither_assigned']+=w*(x<2)
 return dict(domain=dict(q),arms={k:dict(v)for k,v in z.items()})
def summarize(t):
 h=np.sum([w['hist']for w in t.values()],axis=0);z=totals(h);v=z['arms'];m=v['M'];c=v['C'];p=v['P'];e=c['eligible'];hc=v['H']['correct'];g=[100*(p['correct']-c['correct'])>2*e,5*(e-hc)<=4*(e-c['correct']),sum(totals(w['hist'])['arms']['H'].get('correct',0)>totals(w['hist'])['arms']['P'].get('correct',0)for w in t.values())>=6,10*m['correct']>=9*m['answered']and m['answered']>0,100*m['answered']>=35*e,10*m['neither_assigned']<=m['neither']and m['neither']>0];z['gates']=g;z['flow']=dict(sum((Counter(w['flow'])for w in t.values()),Counter()));return z

