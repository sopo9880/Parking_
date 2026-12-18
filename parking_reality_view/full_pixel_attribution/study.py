from pathlib import Path
import os,sys,json,hashlib
from collections import Counter
from full import *
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/full-pixel-attribution';S=Path(os.environ['LOCALAPPDATA'])/'ParkingFullPixelAttribution01'
import importlib.util
sys.path.insert(0,str(R/'open_pixel_ownership'));sp=importlib.util.spec_from_file_location('opp_backend',R/'open_pixel_ownership/study.py');op=importlib.util.module_from_spec(sp);sp.loader.exec_module(op);src=op.src;wr,rd,hs=src.wr,src.rd,src.hs
def pick(data):
 drop={i for rows in (src.pick(data),op.pick(data))for ls in rows.values()for i in ls};groups={src.group(r)for r in data}-src.DEV
 return {g:[i for h,i in sorted([(hs(('FPA01 '+r['pixel']).encode()),i)for i,r in enumerate(data)if i not in drop and src.group(r)==g])[:16]]for g in sorted(groups)}
def model():
 f=op.S/'trees.json';assert hs(f.read_bytes())==rd(op.O/'seal.json')['trees'];return rd(f)['S']
def runmap(r,b,m,tree):
 ins=[op.integral(p.p)for p in m]
 def duel(i,j,x,y):
  v=np.hstack([op.single(b[k],m[k],ins[k],x,y)for k in(i,j)]);return op.pred(tree,v)
 def bit(i,x,y):return src.vals(m[i],x,y)
 return maps(r['size'][::-1],b,bit,duel)
def digest(arr):return hs(b''.join(np.asarray(v,dtype='<i2').tobytes()for v in arr))
def code():return {n:hs((P/n).read_bytes())for n in('full.py','study.py','protocol.md')}
def freeze():
 data=src.inventory();pk=pick(data);tree=model();q={}
 for g,ls in pk.items():
  for i in ls:
   r=data[i];b,m,h=src.packet(i,r);_,_,N,M,W=runmap(r,b,m,tree);q[str(i)]=[h,digest([N,M,W])]
 wr(S/'photos.json',q);wr(O/'seal.json',dict(code=code(),tree=rd(op.O/'seal.json')['trees'],photos=hs((S/'photos.json').read_bytes()),groups={g:len(v)for g,v in pk.items()}));print('sealed',len(q),flush=True)
def score():
 data=src.inventory();tree=model();s=rd(O/'seal.json');assert code()==s['code']and hs((S/'photos.json').read_bytes())==s['photos'];q=rd(S/'photos.json');refs=src.get_refs([data[int(i)]for i in q]);z={g:{'flow':Counter(),'strata':{t:Counter()for t in('0','1','2','3+')}}for g in s['groups']}
 for iid,(h,dh)in q.items():
  i=int(iid);r=data[i];o=z[src.group(r)];f=o['flow'];f['planned']+=1;ref=refs.get((r['source'],r['key']))
  if ref is None:f['missing']+=1;continue
  b,m,h1=src.packet(i,r);xs,ys,N,M,W=runmap(r,b,m,tree);assert h1==h and dh==digest([N,M,W]);gb,gm=src.geometry(r,ref);f['labeled']+=1;f['annotations']+=len(gb);ix=np.flatnonzero(src.allowed(b,ref['zone'],False));mp={ix[j]:k for j,k in src.match(src.bb(b[ix],gb),.50).items()};f['matched']+=len(mp);to=np.full(len(b)+1,-1,int);to[0]=0;rev={}
  for j,k in mp.items():to[j+1]=k+1;rev[k]=j
  cnt=np.zeros_like(N);who=np.zeros_like(N);matched=np.zeros(N.shape,bool);oracle=matched.copy()
  for k,p in enumerate(gm):
   ro=region([p.x,p.y,p.r,p.b],xs,ys)
   if not okay(ro):continue
   x,y=rows(ro,xs,ys);sl=slices(ro);hit=src.vals(p,x,y).reshape(cnt[sl].shape);cnt[sl]+=hit;who[sl][hit]=k+1
   if k in rev:
    j=rev[k];valid=(x+.5>=b[j,0])&(y+.5>=b[j,1])&(x+.5<b[j,2])&(y+.5<b[j,3]);matched[sl]|=hit;oracle[sl]|=hit&valid.reshape(hit.shape)
  domain=np.ones(N.shape,bool)
  if ref['zone'] is not None:
   l,t,w,h=ref['zone'];domain[:]=False;domain[slices(region([l,t,l+w,t+h],xs,ys))]=True
  for lev,name in enumerate(('0','1','2','3+')):
   local=domain&((N==lev)if lev<3 else (N>=3));a=o['strata'][name];u=local&(cnt==1);n=local&(cnt==0);known=u|n
   for k,mask in [('scope',local),('unique',u),('unmarked',n),('multi',local&(cnt>1)),('unmatched_truth',u&~matched),('outside_matched_box',u&matched&~oracle),('oracle',u&oracle)]:a[k]+=int(mask.sum())
   for tag,pred in [('M',M),('W',W)]:
    assigned=pred>0;right=u&(to[pred]==who);assert not (right&~oracle).any()
    for key,mask in [('right',right),('assigned',known&assigned),('wrong_owner',u&assigned&~right),('unmarked_claim',n&assigned),('unique_unknown',u&~assigned)]:a[tag+'_'+key]+=int(mask.sum())
 for v in z.values():v['flow']=dict(v['flow']);v['strata']={n:dict(a)for n,a in v['strata'].items()}
 wr(O/'measurements.json',z);res=aggregate(z);wr(O/'summary.json',res);print(res,flush=True)
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()
