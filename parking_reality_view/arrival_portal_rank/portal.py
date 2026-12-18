from collections import Counter,defaultdict
from itertools import combinations
import numpy as np
ARMS='NTPL'
def clusters(x,n=3):
 x=np.asarray(x,float).reshape(-1,2)
 if len(x)==0:return np.zeros((1,2))
 v=np.unique(x,axis=0);c=[v[0]]
 for k in range(1,min(n,len(v))):c.append(v[np.argmax(np.min(((v[:,None]-np.array(c))**2).sum(2),axis=1))])
 c=np.array(c)
 for _ in range(14):
    a=((x[:,None]-c)**2).sum(2).argmin(1);d=np.array([x[a==k].mean(0)if any(a==k)else u for k,u in enumerate(c)])
    if np.allclose(c,d):break
    c=d
 return np.array(sorted(c.tolist()))
def classify(q,c):return int(np.argmin(np.sum((c-q)**2,axis=1)))
def make(raw):
 gr=defaultdict(list)
 for cam,key,t,x,y,w,h in raw:
    if w>0 and h>0:gr[int(cam),int(key)].append((int(t),float((x+.5*w)/3840),float((y+h)/2160)))
 buf=[]
 for (cam,key),v in gr.items():
    v.sort();cuts=[0]+[i for i in range(1,len(v))if v[i][0]-v[i-1][0]>15]+[len(v)]
    for l,h in zip(cuts[:-1],cuts[1:]):
       s,e=v[l],v[h-1]
       if e[0]-s[0]>=6:buf.append((cam,s,e,key))
 buf.sort(key=lambda b:b[:3]);assert len({b[:3]for b in buf})==len(buf)
 rec=[];ids={}
 for i,(c,s,e,g)in enumerate(buf):rec.append((i,c,(s[0]-1)/15,(e[0]-1)/15,s[1:],e[1:]));ids[i]=g
 return rec,ids
def events(rec,tri,lo,hi,cent=None):
 ab=[]
 for ix in (0,1):
    raw=[(i,c,r[2+ix],np.asarray(r[4+ix]))for r in rec for i,c in [r[:2]]if c in tri and lo+1<=r[2+ix]<hi-1];ab.append(raw)
 if cent is None:cent={(ix,c):clusters([xy for i,j,t,xy in ab[ix]if j==c])for ix in (0,1)for c in tri}
 return [[(i,c,t,classify(xy,cent[ix,c]))for i,c,t,xy in sorted(ar,key=lambda v:(v[2],v[0]))]for ix,ar in enumerate(ab)],cent
def candidate(entry,outs):
 i,c,t,g=entry;return [(j,t-x,(b,c,min(5,int(np.ceil((t-x)/15))-1)),(gb,g))for j,b,x,gb in outs if b!=c and 0<t-x<=90]
def hist(ins,outs,lo,hi,shift=0,ids=None):
 b=[(j,c,lo+(x-lo+shift)%(hi-lo),q)for j,c,x,q in outs];counts=Counter();positive=Counter()
 for ent in ins:
    if ent[2]<lo+91:continue
    cells=candidate(ent,b)
    if ids is not None:
       dmin=min((d for j,d,k,g in cells if ids[j]==ids[ent[0]]),default=-1)
    for j,d,k,g in cells:
       counts[k]+=1;counts[k+g]+=1
       if ids is not None and ids[j]==ids[ent[0]]and d==dmin:positive[k]+=1;positive[k+g]+=1
 return counts,positive
def train(ins,outs,lo,hi,ids):
 a,pp=hist(ins,outs,lo,hi,ids=ids);null=[hist(ins,outs,lo,hi,s)[0]for s in (31,61,91,121,151)];keys=set(a).union(*null);base={k:(a[k]+8)/(np.median([v[k]for v in null])+8)for k in keys if len(k)==3};sup={k:(pp[k]+1)/(a[k]+50)for k in keys if len(k)==3};port={k:(a[k]+8*base[k[:3]])/(np.median([v[k]for v in null])+8)for k in keys if len(k)==5};ref={k:(pp[k]+12*sup[k[:3]])/(a[k]+12)for k in keys if len(k)==5};return base,port,sup,ref
def ranked(z,M):
 base,port,sup,ref=M;ans={}
 for a in ARMS:
    def val(row):
       j,d,k,g=row;sc={'N':0,'T':base.get(k,1.),'P':port.get(k+g,base.get(k,1.)),'L':ref.get(k+g,sup.get(k,.02))}[a];return(-sc,d,j)
    ans[a]=[j for j,d,k,g in sorted(z,key=val)]
 return ans
def summary(rows):
 total={}
 for a in ARMS:
    q={k:sum(r[a][k]for r in rows.values())for k in rows['123'][a]if k!='rankhist'};h=Counter()
    for r in rows.values():h.update(r[a]['rankhist'])
    vals=sorted(int(v)for v,n in h.items()for _ in range(n));q['median_rank']=float(np.median(vals))if vals else None;q['rec1']=q['top1']/max(1,q['pos']);q['rec5']=q['top5']/max(1,q['pos']);q['precision1']=q['top1']/max(1,q['pred']);total[a]=q
 p,t,l=(total[a]for a in 'PTL');flags=[p['rec1']>=t['rec1']+.05,p['rec5']>=t['rec5']+.10,sum(r['P']['top5']>r['T']['top5']for r in rows.values())>=3,p['median_rank']is not None and p['median_rank']<=5,p['precision1']>=.5,p['top5']>=.8*l['top5']];return dict(total=total,criteria=flags)
