import numpy as np
def neighbor(hist,idx,u,side):
 h=hist[-6:];delta=h[0]-h[0,idx];along=delta@u;cross=delta@np.array([-u[1],u[0]]);d=side*along
 eligible=np.where((d>=2)&(d<=14)&(np.abs(cross)<=2.5))[0]
 if not len(eligible):return False,False
 j=min(eligible,key=lambda j:(d[j],j))
 if not np.isfinite(h[:,j]).all():return False,False
 return bool((h[-1,j]-h[0,j])@u>=.4),True
def cases(x,pool):
 locked={};out=[]
 for t in range(60,len(x),5):
    h=x[t-60:t+1];now=h[-1,:pool]
    for j,p in list(locked.items()):
       if np.isfinite(now[j]).all() and np.linalg.norm(now[j]-p)>=1.:del locked[j]
    # Every input to the rule ends at t; no end-of-track filter here.
    allow=np.isfinite(h[:,:pool]).all(axis=(0,2));slow=np.all(np.sum((h[-11:,:pool]-now)**2,axis=2)<=.45**2,axis=0)
    for jj in np.where(allow&slow)[0]:
       j=int(jj)
       if j in locked:continue
       past=h[:-10,j];ds=((past-now[j])**2).sum(axis=1);i=int(ds.argmax())
       if ds[i]<1.5**2:continue
       u=(now[j]-past[i])/np.sqrt(ds[i]);s=bool((now[j]-h[-6,j])@u>=.12)
       l,av=neighbor(h,j,u,1);r,rv=neighbor(h,j,u,-1);out.append(dict(t=t,j=j,u=u.tolist(),s=int(s),l=int(l),r=int(r),front=int(av),rear=int(rv)));locked[j]=now[j].copy()
 return out
def truth(x,c):
 t,j=c['t'],c['j'];f=x[t:t+16,j]
 if len(f)!=16 or not np.isfinite(f).all():return None
 delta=f[-1]-f[0];u=np.array(c['u']);v=float(delta@u);assert abs(v-sum(float(delta[k])*float(u[k])for k in (0,1)))<1e-9;return int(v>=1.)
def key(c,a):
 return {'C':'0','S':str(c['s']),'L':str(c['l']),'R':str(c['r']),'J':str(c['s'])+str(c['l']),'K':str(c['s'])+str(c['r'])}[a]
ARMS='CSLRJK'
def train(items):
 from collections import Counter
 tab={a:{}for a in ARMS}
 for c,y in items:
    for a in ARMS:
       v=tab[a].setdefault(key(c,a),[0,0]);v[0]+=1;v[1]+=y
 p={a:{k:(v[1]+.5)/(v[0]+1) for k,v in qq.items()}for a,qq in tab.items()};return tab,p
def predict(c,p):
 return {a:p[a].get(key(c,a),p['C']['0'])for a in ARMS}
