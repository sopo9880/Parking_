from study import *
from math import floor
def scalar(a,b,X,Y,p,q,t):
 def proj(v):
  u=(X+.5-v[0])/(v[2]-v[0]);z=(Y+.5-v[1])/(v[3]-v[1]);return (u-.5)**2+(z-.5)**2,t[sum((v[2]-v[0])/(v[3]-v[1])>=s for s in [.85,1.3,2.]),max(0,min(15,floor(z*16))),max(0,min(15,floor(u*16)))]
 def at(v):return int(v.y<=Y<v.b and v.x<=X<v.r and v.p[Y-v.y,X-v.x]!=0)
 ca,sa=proj(a);cb,sb=proj(b);c=int(cb<ca);d=c if a[3]==b[3]else int(b[3]>a[3]);pr=c if sa==sb else int(sb>sa);x,y=at(p),at(q);m=2 if x==y else y;return [c,d,pr,pr if m==2 else m,m]
def main():
 rows=inventory();se=rd(S/'records.json');prior=np.load(S/'prior.npy');checks=pairs=0
 for i0 in se:
  i=int(i0);r=rows[i];b,m,h=packet(i,r)
  for j,k,x,y,a in decisions(r,b,m,prior):
   pairs+=1
   for idx in sorted({0,len(x)//2,len(x)-1}):
    X,Y=int(x[idx]),int(y[idx]);assert X%2==Y%2==0;assert all(v[0]<=X+.5<v[2] and v[1]<=Y+.5<v[3]for v in (b[j],b[k]));assert scalar(b[j],b[k],X,Y,m[j],m[k],prior)==a[:,idx].tolist();checks+=1
 assert pairs==rd(O/'seal.json')['candidate_pairs'];wr(O/'independent_checks.json',dict(pairs=pairs,samples=checks,decisions=checks*5,mismatches=0));print(pairs,checks,flush=True)
if __name__=='__main__':main()

