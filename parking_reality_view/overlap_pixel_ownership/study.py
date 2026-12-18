from pathlib import Path
import sys,os,json,hashlib,itertools
from collections import defaultdict,Counter
from own import *
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/overlap-pixel-ownership';S=Path(os.environ['LOCALAPPDATA'])/'ParkingOverlapPixelOwnership01'
sys.path.insert(0,str(R/'observation_map'))
from io_public import inventory,group,LAB
from registry import open_packet
from scope import get_refs
from geometry import blob,polygon,boxes_xyxy,allowed,bb,match
def hs(b):return hashlib.sha256(b).hexdigest()
def rd(p):return json.loads(p.read_bytes())
def wr(p,x):p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes((json.dumps(x,sort_keys=True,separators=(',',':'))+'\n').encode())
def code():return {n:hs((P/n).read_bytes())for n in ('own.py','study.py','scope.py','protocol.md')}
def pick(rows):
 pool=defaultdict(list)
 for i,r in enumerate(rows):pool[group(r)].append((hs(('OPO01 '+r['pixel']).encode()),i))
 return {g:[i for _,i in sorted(v)[:16]]for g,v in sorted(pool.items())}
def geometry(r,ref):
 box=boxes_xyxy(ref['items']);idx=np.flatnonzero(allowed(box,ref['zone'],False));mask=[polygon(ref['items'][i]['segmentation'],r['size'][::-1])for i in idx];return box[idx],mask
def learn(rows,pick):
 ids=[i for g,l in pick.items()if g in DEV for i in l];refs=get_refs([rows[i]for i in ids]);hist=np.zeros((4,16,16),np.int64);n=np.zeros(4,np.int64);imgs=0
 for i in ids:
  r=rows[i];z=refs.get((r['source'],r['key']))
  if z is None:continue
  imgs+=1;boxes,polys=geometry(r,z);u=(np.arange(16)+.5)/16
  for a,poly in zip(boxes,polys):
   if min(a[2:]-a[:2])<=0:continue
   x,y=np.meshgrid(np.floor(a[0]+u*(a[2]-a[0])).astype(int),np.floor(a[1]+u*(a[3]-a[1])).astype(int));j=asp(a);n[j]+=1;hist[j]+=vals(poly,x.ravel(),y.ravel()).reshape(16,16)
 assert (n>0).all();return hist/n[:,None,None],dict(planned=len(ids),labeled=imgs,shapes=n.tolist())
def packet(i,r):
 f=LAB/'public'/f'{i:04d}-0.json';v=open_packet(i,0,r,f);b=np.array(v['boxes']['Y'],float).reshape(-1,4);m=[blob(p,r['size'][::-1])for p in v['masks']['Y']];assert len(m)==len(b);return b,m,hs(f.read_bytes())
def decisions(r,b,m,prior):
 for i in range(len(b)):
  js=np.flatnonzero((np.minimum(b[i,2:],b[i+1:,2:])>np.maximum(b[i,:2],b[i+1:,:2])).all(1))+i+1
  for j0 in js:
   j=int(j0);x,y=grid(b[i],b[j],r['size'][::-1])
   if len(x):yield i,j,x,y,decide(b[i],b[j],x,y,vals(m[i],x,y),vals(m[j],x,y),prior)
def upd(d,i,j,x,y,a):
 d.update(np.array([i,j,len(x)],dtype='<i8').tobytes());d.update(np.asarray(x,dtype='<i4').tobytes());d.update(np.asarray(y,dtype='<i4').tobytes());d.update(a.tobytes())
def freeze():
 rows=inventory();pk=pick(rows);prior,training=learn(rows,pk);S.mkdir(exist_ok=True);np.save(S/'prior.npy',prior);se={}
 for g,ls in pk.items():
  if g in DEV:continue
  for i in ls:
   r=rows[i];b,m,h=packet(i,r);d=hashlib.sha256();n=0
   for j,k,x,y,a in decisions(r,b,m,prior):upd(d,j,k,x,y,a);n+=1
   se[str(i)]=[h,d.hexdigest(),n]
 wr(S/'records.json',se);wr(O/'seal.json',dict(code=code(),private_rows=hs((S/'records.json').read_bytes()),prior=hs((S/'prior.npy').read_bytes()),training=training,eval_planned=len(se),candidate_pairs=sum(w[2]for w in se.values())));print('Frozen',len(se),training,flush=True)
def score():
 s=rd(O/'seal.json');assert code()==s['code']and hs((S/'records.json').read_bytes())==s['private_rows']and hs((S/'prior.npy').read_bytes())==s['prior'];rows=inventory();se=rd(S/'records.json');prior=np.load(S/'prior.npy');refs=get_refs([rows[int(i)]for i in se]);out={}
 for i0,(hh,dh,n)in se.items():
  i=int(i0);r=rows[i];g=group(r);z=refs.get((r['source'],r['key']));tab=out.setdefault(g,{'hist':np.zeros(240,np.int64),'flow':Counter()});w=tab['flow'];w['planned']+=1
  if z is None:w['missing']+=1;continue
  w['labeled']+=1;b,m,h=packet(i,r);assert h==hh;gb,gm=geometry(r,z);w['truth']+=len(gb);sel=np.flatnonzero(allowed(b,z['zone'],False));mp={sel[k]:v for k,v in match(bb(b[sel],gb),.50).items()};w['det_in_zone']+=len(sel);w['matched']+=len(mp);cnt=np.zeros(r['size'][::-1],np.uint16)
  for v in gm:cnt[v.y:v.b,v.x:v.r]+=v.p
  d=hashlib.sha256();npairs=0
  for j,k,x,y,a in decisions(r,b,m,prior):
   upd(d,j,k,x,y,a);npairs+=1
   if j not in sel or k not in sel:continue
   w['pairs_in_zone']+=1
   if j not in mp or k not in mp:continue
   w['pairs_both_matched']+=1;A=vals(gm[mp[j]],x,y);B=vals(gm[mp[k]],x,y);both=A&B;one=A^B;other=cnt[y,x]>A.astype(np.uint16)+B.astype(np.uint16);ref=np.select([both,one&other,A,B],[3,4,0,1],2);hist=np.bincount(encode(ref,a),minlength=240);assert hist.sum()==len(x);tab['hist']+=hist;w['neither_with_third']+=int((~A&~B&other).sum());ok=ref<2;w['pairs_owned']+=int(ok.any());dlt=int(((a[3]==ref)&ok).sum())-int(((a[0]==ref)&ok).sum())
   if ok.any():w['H_pair_'+('win'if dlt>0 else 'loss'if dlt<0 else 'tie')]+=1
  assert n==npairs and d.hexdigest()==dh
 for v in out.values():v['hist']=v['hist'].tolist();v['flow']=dict(v['flow'])
 wr(O/'measurements.json',out);q=summarize(out);wr(O/'summary.json',q);print(q)
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()

