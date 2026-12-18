from pathlib import Path
import sys,os,json,hashlib
from collections import Counter
import numpy as np
from tree import *
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/open-pixel-ownership';S=Path(os.environ['LOCALAPPDATA'])/'ParkingOpenPixelOwnership01';sys.path.insert(0,str(R/'overlap_pixel_ownership'))
import importlib.util
spec=importlib.util.spec_from_file_location('opo_data',R/'overlap_pixel_ownership/study.py');src=importlib.util.module_from_spec(spec);spec.loader.exec_module(src)
hs,wr,rd=src.hs,src.wr,src.rd
def code():return {n:hs((P/n).read_bytes())for n in ('tree.py','study.py','protocol.md')}
def pick(rows):
 old=src.pick(rows);allold={i for ls in old.values()for i in ls};d={}
 for g in old:
  ls=[(hs(('OPP01 '+r['pixel']).encode()),i)for i,r in enumerate(rows)if i not in allold and src.group(r)==g];d[g]=[i for h,i in sorted(ls)[:20]]
 assert not allold&{i for ls in d.values()for i in ls};return d
def candidates(r,b,m):
 ins=[integral(v.p)for v in m]
 for j in range(len(b)):
  js=np.flatnonzero((np.minimum(b[j,2:],b[j+1:,2:])>np.maximum(b[j,:2],b[j+1:,:2])).all(1))+j+1
  for k0 in js:
   k=int(k0);x,y=src.grid(b[j],b[k],r['size'][::-1])
   if len(x):yield j,k,x,y,np.hstack([single(b[j],m[j],ins[j],x,y),single(b[k],m[k],ins[k],x,y)])
def truth(r,z,b):
 gb,gm=src.geometry(r,z);ix=np.flatnonzero(src.allowed(b,z['zone'],False));mp={ix[j]:k for j,k in src.match(src.bb(b[ix],gb),.5).items()};cnt=np.zeros(r['size'][::-1],np.uint16)
 for p in gm:cnt[p.y:p.b,p.x:p.r]+=p.p
 return mp,gm,cnt,len(gb)
def label(q,j,k,x,y):
 mp,gm,cnt,_=q
 if j not in mp or k not in mp:return None
 a=src.vals(gm[mp[j]],x,y);b=src.vals(gm[mp[k]],x,y);owner=np.where(a,0,np.where(b,1,2)).astype(np.uint8);owner[(a&b)|((a^b)&(cnt[y,x]>1))]=3;return owner
def cal(rows,pk):
 ids=[i for g,l in pk.items()if g in src.DEV for i in l];refs=src.get_refs([rows[i]for i in ids]);X=[];Y=[];labeled=0
 for i in ids:
  r=rows[i];z=refs.get((r['source'],r['key']))
  if z is None:continue
  labeled+=1;b,m,_=src.packet(i,r);q=truth(r,z,b);xs=[];ys=[]
  for j,k,x,y,feat in candidates(r,b,m):
   gt=label(q,j,k,x,y)
   if gt is not None and (gt<3).any():xs.append(feat[gt<3]);ys.append(gt[gt<3])
  if ys:
   f=np.vstack(xs);v=np.concatenate(ys);sel=np.linspace(0,len(v)-1,min(len(v),2000),dtype=int);X.append(f[sel]);Y.append(v[sel])
 X=np.vstack(X);Y=np.concatenate(Y);stats=dict(planned=len(ids),labeled=labeled,rows=len(Y),counts=np.bincount(Y,minlength=3).tolist());X=np.vstack([X,swap(X)]);Y=np.r_[Y,swap_y(Y)];return {a:fit(X,Y,fs)for a,fs in [('B',[0,1,5,6]),('S',list(range(10)))]},stats
def decisions(models,f):
 u=f[:,2]>.5;v=f[:,7]>.5;m=np.where(u==v,2,v).astype(np.uint8);return np.vstack([np.full(len(f),2,np.uint8),m,pred(models['B'],f),pred(models['S'],f)])
def freeze():
 rows=src.inventory();pk=pick(rows);models,st=cal(rows,pk);wr(S/'trees.json',models);se={};n=0
 for g,ids in pk.items():
  if g in src.DEV:continue
  for i in ids:
   r=rows[i];b,m,h=src.packet(i,r);d=hashlib.sha256();cnt=0
   for j,k,x,y,f in candidates(r,b,m):a=decisions(models,f);src.upd(d,j,k,x,y,a);cnt+=1;n+=1
   se[str(i)]=[h,d.hexdigest(),cnt]
 wr(S/'records.json',se);wr(O/'seal.json',dict(code=code(),training=st,eval_planned=len(se),pairs=n,records=hs((S/'records.json').read_bytes()),trees=hs((S/'trees.json').read_bytes())));print('freeze',st,len(se),n,flush=True)
def score():
 s=rd(O/'seal.json');assert code()==s['code']and hs((S/'trees.json').read_bytes())==s['trees']and hs((S/'records.json').read_bytes())==s['records'];models=rd(S/'trees.json');se=rd(S/'records.json');rows=src.inventory();out={};refs=src.get_refs([rows[int(i)]for i in se])
 for i0,(ph,dh,num)in se.items():
  i=int(i0);r=rows[i];v=out.setdefault(src.group(r),dict(tables={a:np.zeros((3,3),np.int64)for a in 'NMBS'},paired=Counter(),flow=Counter()));w=v['flow'];w['planned']+=1;z=refs.get((r['source'],r['key']))
  if z is None:w['missing']+=1;continue
  w['labeled']+=1;b,m,h=src.packet(i,r);assert h==ph;q=truth(r,z,b);w['annotations']+=q[-1];w['matched']+=len(q[0]);d=hashlib.sha256();n=0
  for j,k,x,y,f in candidates(r,b,m):
   a=decisions(models,f);src.upd(d,j,k,x,y,a);n+=1;gt=label(q,j,k,x,y)
   if gt is None:continue
   w['matched_pairs']+=1;ok=gt<3;w['excluded_conflicts']+=int((~ok).sum());gt=gt[ok];a=a[:,ok]
   for tag,ar in zip('NMBS',a):v['tables'][tag]+=np.bincount(gt*3+ar,minlength=9).reshape(3,3)
   old=a[1]==gt;new=a[3]==gt
   for name,mask in [('both',old&new),('M_only',old&~new),('S_only',~old&new),('neither',~old&~new)]:v['paired'][name]+=int(mask.sum())
  assert n==num and d.hexdigest()==dh
 for v in out.values():v['tables']={k:a.tolist()for k,a in v['tables'].items()};v['paired']=dict(v['paired']);v['flow']=dict(v['flow'])
 wr(O/'measurements.json',out);result=aggregate(out);wr(O/'summary.json',result);print(result,flush=True)
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()
