from collections import defaultdict
def overlaps(a,b):
 x,y,w,h=a;X,Y,W,H=b;inter=max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y));return inter>=.15*(w*h+W*H-inter)
def novel(old,now):
 match={}
 def aug(i,seen):
  for j,p in enumerate(old):
   if j in seen or not overlaps(p,now[i]):continue
   seen.add(j)
   if j not in match or aug(match[j],seen):match[j]=i;return True
  return False
 return len(now)-sum(aug(i,set()) for i in range(len(now)))
def learn(obs):
 buckets=defaultdict(list);globalb=defaultdict(list)
 for c in (1,2,3,4):
  for d in range(1,7):
   for t in range(d,270):
    old,now=obs.get((c,t-d),[]),obs.get((c,t),[]);v=(len(now),novel(old,now));buckets[c,d,min(2,len(old))].append(v);globalb[c,d].append(v)
 stats={}
 for (c,d),v in globalb.items():
  for k in (0,1,2):
   a=buckets[c,d,k];stats[c,d,k]=tuple((sum(x[j] for x in a)+5*sum(x[j] for x in v)/len(v))/(len(a)+5) for j in (0,1))
 return stats
def schedule(tri,stats,see,arm,start=330,stop=600):
 last={};log=[]
 for t in range(start,stop):
  if len(last)<len(tri):c=next(k for k in tri if k not in last)
  elif arm=='Q':c=tri[(t-start)%3]
  else:
   def key(k):
    d=t-last[k][0];j=tri[(tri.index(k)+1)%3] if arm=='D' else k
    return (d>=6,d if d>=6 else stats[j,d,min(2,last[k][1])][0 if arm=='V' else 1],d,-k)
   c=max(tri,key=key)
  last[c]=(t,len(see(c,t)));log.append(c)
 return log
