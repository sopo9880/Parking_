from study import *
def walk(t,a):
 while 'p'not in t:t=t['l']if float(a[t['f']])<=t['cut']else t['r']
 return t['p']
def root(t,v):
 p=walk(t,v);q=walk(t,list(v[5:])+list(v[:5]));a,b,c=p[0]+q[1],p[1]+q[0],p[2]+q[2];return 0 if a>b and a>c else 1 if b>a and b>c else 2
def direct(mask,x,y,rad):
 a=0
 for Y in range(max(y-rad,mask.y),min(y+rad+1,mask.b)):
  a+=int(mask.p[Y-mask.y,max(0,x-rad-mask.x):max(0,min(mask.w,x+rad+1-mask.x))].sum())
 return a/(2*rad+1)**2
def main():
 rows=src.inventory();se=rd(S/'records.json');models=rd(S/'trees.json');pairs=checks=0
 for ii in se:
  i=int(ii);r=rows[i];b,m,h=src.packet(i,r)
  for j,k,x,y,f in candidates(r,b,m):
   pairs+=1
   for n in sorted({0,len(x)//2,len(x)-1}):
    X,Y=int(x[n]),int(y[n]);row=f[n];expect=decisions(models,row.reshape(1,-1))
    for u,z in [(j,0),(k,5)]:
     w,h=b[u][2:]-b[u][:2]
     for d,rad in enumerate([0,max(1,round(.03*min(w,h))),max(1,round(.09*min(w,h)))]):assert abs(direct(m[u],X,Y,rad)-row[z+2+d])<1e-6
    assert [root(models[a],row)for a in ['B','S']]==expect[2:,0].tolist();checks+=1
 ck=dict(pairs=pairs,pixels=checks,tree_decisions=checks*2,support_sums=checks*6,mismatches=0);assert pairs==rd(O/'seal.json')['pairs'];wr(O/'independent_checks.json',ck);print(ck,flush=True)
if __name__=='__main__':main()
