from pathlib import Path
import sys,os,json,hashlib
from collections import defaultdict,Counter
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/human-mask-repair';ST=Path(os.environ['LOCALAPPDATA'])/'ParkingHumanMaskRepair01';sys.path[:0]=[str(R/'union_instance_recovery'),str(R/'vehicle_masks'),str(R/'observation_map')]
from registry import locked,open_packet,get_refs
from data import LAB,load,canvas
from io_public import group
from membership import encode,decode
from allocation import *
def sh(x):return hashlib.sha256(x).hexdigest()
def rd(f):return json.loads(f.read_bytes())
def wr(f,x):
 b=(json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode();f.parent.mkdir(parents=True,exist_ok=True)
 if f.exists():assert f.read_bytes()==b
 else:f.write_bytes(b)
 return sh(b)
def versions():return {n:sh((P/n).read_bytes()) for n in ('allocation.py','study.py')}
def picks(rows):
 mdg=ST.parent/'ParkingMaskDuplicateGuard01/seal.json';assert sh(mdg.read_bytes())==rd(R/'reports/mask-duplicate-guard/seal.json')['hash'];m=defaultdict(list)
 for i0 in rd(mdg)['records']:
    i=int(i0);r=rows[i];m[group(r)].append((sh(('LMO01:'+r['pixel']).encode()),i))
 seen={i for v in m.values()for _,i in sorted(v)[:8]};assert len(seen)==94;m=defaultdict(list)
 for i,r in enumerate(rows):
    if i not in seen:m[group(r)].append((sh(('HMR01:'+r['pixel']).encode()),i))
 ids=[i for g,v in sorted(m.items())for _,i in sorted(v)[:12]]
 assert len(ids)==144 and len(set(ids)-seen)==144;return ids
def materials(i,rows):
 r=rows[i];h,w=r['size'][::-1];v=open_packet(i,0,r,LAB/'public'/f'{i:04d}-0.json');ms=[canvas(it,(h,w))for it in v['masks']['Y']];pk=encode(ms,(h,w));x=decode('X',pk['X']);co,ga=costs(ms,x);ds={k:select(co,ga,k)for k in 'SD'}
 return ms,x,v,dict(sel={k:a[0]for k,a in ds.items()},bytes={**{k:len(pk[k])for k in 'KX'},**{k:len(pk['X'])+(len(ms)+7)//8+a[1] for k,a in ds.items()}},budget=sum(co)//2,spent={k:a[1]for k,a in ds.items()},code=versions())
def freeze():
 rows=locked()['public'];ids=picks(rows);hs=[]
 for n,i in enumerate(ids):
    *_,z=materials(i,rows);hs.append(wr(ST/f'{i}.json',z))
    if(n+1)%36==0:print('sealed',n+1,flush=True)
 h=wr(ST/'seal.json',dict(ids=ids,files=hs,code=versions()));wr(O/'seal.json',dict(code=versions(),seal=h,planned=144,excluded_prior=94))
def score():
 from geometry import polygon,allowed,boxes_xyxy,Patch,overlaps,bb
 rows=locked()['public'];se=rd(ST/'seal.json');assert sh((ST/'seal.json').read_bytes())==rd(O/'seal.json')['seal']and se['code']==versions();refs=get_refs(rows);out=[];miss=0
 def patch(m):
    yy,xx=np.nonzero(m)
    if not len(xx):return Patch(0,0,np.zeros((0,0),np.uint8))
    x=int(xx.min());y=int(yy.min());return Patch(x,y,m[y:int(yy.max())+1,x:int(xx.max())+1])
 for n,(i,h)in enumerate(zip(se['ids'],se['files'],strict=True)):
    r=rows[i];ref=refs.get((r['source'],r['key']));f=ST/f'{i}.json';assert sh(f.read_bytes())==h
    if ref is None:miss+=1;continue
    ms,x,v,z=materials(i,rows);assert z==rd(f);sz=r['size'][::-1];gb=boxes_xyxy(ref['items']);gx=np.flatnonzero(allowed(gb,ref['zone'],False));truth=[polygon(ref['items'][j]['segmentation'],sz) for j in gx];bx=np.array(v['boxes']['Y']).reshape(-1,4);px=np.flatnonzero(allowed(bx,ref['zone'],False));g=gb[gx];pairs=list(zip(*np.where(np.triu(bb(g,g,True)>=.10,1))));mats={a:overlaps([patch(src[j])for j in px],truth)for a,src in [('K',ms),('X',x)]};q=Counter(images=1,pred=len(px),gt=len(gx),pairs=len(pairs),budget=z['budget'])
    for k in 'KXSD':
       q[k+'_bytes']=z['bytes'][k]
       if k in 'KX':a=mats[k]
       else:
          use=np.isin(px,z['sel'][k]);a=np.where(use[:,None],mats['K'],mats['X']);q[k+'_spent']=z['spent'][k];q[k+'_fixed']=len(z['sel'][k]);assert q[k+'_spent']<=q['budget']
       for t in (50,75):
          hh=hits(a,t/100);q[k+'_'+str(t)]=len(hh)
          if t==75:q[k+'_pair']=sum(int(gi in hh and gj in hh)for gi,gj in pairs)
    out.append(dict(source=r['source'],stats=dict(q)))
 d=dict(rows=out,code=versions(),missing=miss);qs=merge(out);wr(O/'measurements.json',d);wr(O/'summary.json',dict(criteria=criteria(qs),totals=qs));print('missing',miss,'criteria',criteria(qs),'total',qs['all'],flush=True)
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()

