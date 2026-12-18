"""Requires the public VM01 packet/archive cache, never loads site packets."""
from pathlib import Path
import os,sys,json,hashlib
from collections import defaultdict,Counter
from core import *
P=Path(__file__).resolve().parent;ROOT=P.parent;O=ROOT/'reports/complete-frame-agreement';S=Path(os.environ['LOCALAPPDATA'])/'ParkingCompleteFrameAgreement'
sys.path.insert(0,str(ROOT/'observation_map'))
from io_public import inventory,group,LAB
from registry import open_packet
from data import sha,load
def save(path,obj):path.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n',encoding='utf-8',newline='\n')
def cache(i,r):return open_packet(i,0,r,LAB/'public'/f'{i:04d}-0.json')['boxes']
def freeze():
 rows=inventory();h=hashlib.sha256();lock=load(LAB/'lock.json')['public'];assert lock['plan']==sha(LAB/'plan.json')
 out=[]
 for i,r in enumerate(rows):
  h.update(bytes.fromhex(sha(LAB/'public'/f'{i:04d}-0.json')));out.append(dict(group=group(r),pixel=r['pixel'],**probe(cache(i,r))))
 assert h.hexdigest()==lock['rows']and lock['n']==len(rows)==1818
 select(out);S.mkdir(exist_ok=True);save(S/'decisions.json',out)
 save(O/'seal.json',dict(n=len(out),decisions=sha(S/'decisions.json'),packet_digest=h.hexdigest(),code={n:sha(P/n)for n in ('core.py','run.py','protocol.md')}))
def score():
 seal=load(O/'seal.json');assert all(sha(P/n)==s for n,s in seal['code'].items())and sha(S/'decisions.json')==seal['decisions']
 from registry import get_refs
 from geometry import boxes_xyxy,allowed
 rows=inventory();flag=load(S/'decisions.json');refs=get_refs(rows);out={}
 keys='planned missing known count_exact joint50 joint75 truth pred hit50 fp50 fn50 empty_truth nonground_empty identical_miss'.split()
 for i,(r,v) in enumerate(zip(rows,flag,strict=True)):
  grp=group(r);assert r['pixel']==v['pixel']and grp==v['group'];arms=[k for k in 'ACFGBR' if k=='A'or v[k]]
  d=out.setdefault(grp,{k:{n:0 for n in keys} for k in 'ACFGBR'});ref=refs.get((r['source'],r['key']));score={'planned':1,'missing':int(ref is None)}
  if ref:
   a=boxes_xyxy(ref['items']);a=a[allowed(a,ref['zone'],False)];ms={};boxes=cache(i,r)
   for arm in 'YVH':
    b=arr(boxes[arm]);b=b[allowed(b,ref['zone'],False)];m=iou(a,b);hh=[hits(m,t) for t in (.5,.75)];assert hh==[augment(m,t) for t in (.5,.75)]
    ms[arm]=[len(b),hh,(m>=.5).any(axis=1)]
   n=len(a);p,(m,z),_=ms['Y'];shared=int((~np.logical_or.reduce([ms[k][2] for k in 'YVH'])).sum())
   score.update(known=1,count_exact=int(n==p),joint50=int(n==p==m),joint75=int(n==p==z),truth=n,pred=p,hit50=m,fp50=p-m,fn50=n-m,empty_truth=int(n==0),nonground_empty=int(n==0 and p==0),identical_miss=shared)
  for arm in arms:
   for k,t in score.items():d[arm][k]+=t
 save(O/'measurements.json',out);save(O/'summary.json',summarize(out));print(json.dumps(summarize(out)['heldout']));print(summarize(out)['gates'])
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()
