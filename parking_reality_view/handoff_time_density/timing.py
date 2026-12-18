from collections import Counter,defaultdict
from itertools import combinations
import numpy as np
ARMS='NEUH';CAMS=(1,2,3,4)
def fragments(raw):
 groups=defaultdict(list)
 for cam,key,t,x,y,w,h in raw:
    if w>0 and h>0:groups[(int(cam),int(key))].append((int(t),float(x+w/2),float(y+h)))
 # geometry resolves same-frame ordering locally, not shared source IDs
 tmp=[]
 for (cam,key),vals in groups.items():
    vals.sort();pieces=[];seg=[]
    for v in vals:
       if seg and v[0]-seg[-1][0]>15:pieces.append(seg);seg=[]
       seg.append(v)
    if seg:pieces.append(seg)
    for z in pieces:
       if z[-1][0]-z[0][0]>=6:tmp.append((cam,z[0],z[-1],key))
 tmp.sort(key=lambda q:q[:3]);assert len({z[:3]for z in tmp})==len(tmp)
 rec=[];gold={}
 for token,(cam,a,b,key) in enumerate(tmp):rec.append((token,cam,(a[0]-1)/15,(b[0]-1)/15));gold[token]=key
 return rec,gold
def events(rec,tri,lo,hi):
 a=[(tok,cam,s)for tok,cam,s,e in rec if cam in tri and lo+1<=s<hi-1]
 b=[(tok,cam,e)for tok,cam,s,e in rec if cam in tri and lo+1<=e<hi-1]
 return sorted(a,key=lambda z:(z[2],z[0])),sorted(b,key=lambda z:(z[2],z[0]))
def binno(lag):return min(5,int(np.ceil(lag/2))-1)
def hist(ins,outs,lo,hi,shift=0):
 n=Counter();oo=[(j,b,lo+(x-lo+shift)%(hi-lo))for j,b,x in outs]
 for i,a,t in ins:
    if t-lo<13:continue
    for j,b,x in oo:
       d=t-x
       if a!=b and 0<d<=12:n[b,a,binno(d)]+=1
 return n
def fit(ins,outs,lo,hi):
 act=hist(ins,outs,lo,hi);null=[hist(ins,outs,lo,hi,k)for k in (31,61,91,121,151)]
 return {k:(n+1)/(float(np.median([h[k]for h in null]))+1)for k,n in act.items()if n>=5}
def candidates(entry,outs):
 i,a,t=entry;return [(j,b,t-x)for j,b,x in outs if a!=b and 0<t-x<=12]
def infer(ins,outs,model,lo):
 used={a:set()for a in ARMS};out=[]
 for entry in ins:
    i,a,t=entry
    if t-lo<13:continue
    base=candidates(entry,outs);res={}
    for arm in ARMS:
       ops=[q for q in base if q[0]not in used[arm]];pick=None
       if ops and arm in 'NH':
          op=min(ops,key=lambda q:(q[2],q[0]))
          if arm=='N'or sum(q[1]==op[1]for q in ops)==1:pick=op[0]
       elif ops:
          z=sorted([(model[b,a,binno(d)],d,j)for j,b,d in ops if (b,a,binno(d))in model],key=lambda k:(-k[0],k[1],k[2]))
          if z and(arm=='E'or z[0][0]>=1.5 and(len(z)<2 or z[0][0]>=1.25*z[1][0])):pick=z[0][2]
       if pick is not None:used[arm].add(pick)
       res[arm]=pick
    out.append((i,[v[0]for v in base],res))
 return out
def metrics(d):
 n=d['tp'];return dict(precision=n/max(d['pred'],1),recall=n/max(d['pos'],1),f1=2*n/max(d['pred']+d['pos'],1))
def sumup(rows):
 group={k:{a:dict(z,**metrics(z))for a,z in v.items()}for k,v in rows.items()};total={a:{k:sum(v[a][k]for v in rows.values())for k in rows['123'][a]}for a in ARMS};total={a:dict(z,**metrics(z))for a,z in total.items()};n,e,u,h=[total[a]for a in ARMS];flags=[e['f1']>=n['f1']+.05,sum(g['E']['f1']>=g['N']['f1']for g in group.values())>=3,u['precision']>=.9,u['recall']>=.5,u['f1']>=h['f1']+.05,e['tp']>=1.10*n['tp']];return dict(groups=group,total=total,criteria=flags)
