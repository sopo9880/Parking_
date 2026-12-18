from pathlib import Path
from collections import defaultdict
import hashlib,json,sys,os
P=Path(__file__).resolve().parent;ROOT=P.parent;O=ROOT/'reports'/'box-envelope-transfer';S=Path(os.environ.get('BET01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingBoxEnvelopeTransfer01'))
sys.path.insert(0,str(ROOT/'observation_map'))
from io_public import inventory,group,LAB,put,canonical,sha
from registry import get_refs
from fingerprints import add
from geometry import boxes_xyxy,allowed,bb,match
import numpy as np
from bet_math import *
DEV={'cam2','cam4','cam6','cam8'}
def prepare():
 rows=inventory();groups=defaultdict(list)
 for i,r in enumerate(rows):groups[group(r)].append((r['pixel'],i))
 selected={i for li in groups.values() for _,i in sorted(li)[:32]}
 h=hashlib.sha256();chosen={}
 for i,r in enumerate(rows):
    z=json.loads((LAB/'public'/f'{i:04d}-0.json').read_bytes());assert z['index']==i and z['part']==0 and r['pixel']==z['pixel']
    add({'R':h},z['out'],bytes.fromhex(r['pixel']))
    if i in selected:chosen[i]=z['out']['boxes']['Y']
 expected=json.loads((ROOT/'reports'/'vehicle-masks'/'public-fingerprints.json').read_bytes())['methods']['R'];assert h.hexdigest()==expected
 return rows,chosen,expected
def scene(i,rows,chosen,refs):
 r=rows[i];key=(r['source'],r['key'])
 if key not in refs:return None
 ref=refs[key];b=np.asarray(chosen[i],float).reshape(-1,4);g=boxes_xyxy(ref['items'])
 b=b[allowed(b,ref['zone'],False)];g=g[allowed(g,ref['zone'],False)]
 return b,g,match(bb(b,g),.5),r['size']
def fit():
 rows,chosen,fp=prepare();refs=get_refs(rows);a=[];dev={}
 for i in sorted(chosen):
    k=group(rows[i])
    if k not in DEV:continue
    t=scene(i,rows,chosen,refs)
    if t is None:continue
    b,g,m,size=t;rr=[residual(b[u],g[v]) for u,v in m.items()];a.extend(rr);dev[k]=dev.get(k,0)+len(m)
 q,rank=quantile(a);assert sum(z<q for z in a)<rank<=sum(z<=q for z in a)
 code={n:sha((P/n).read_bytes()) for n in ['bet_math.py','bet_io.py','score.py']};seal=dict(q=q,rank=rank,n=len(a),less=int(sum(z<q for z in a)),le=int(sum(z<=q for z in a)),by=dev,fp=fp,split=sha(canonical(sorted((i,rows[i]['pixel']) for i in chosen))),code=code)
 put(S/'seal.json',canonical(seal));put(O/'calibration.json',canonical(seal));print('sealed',dev,q,rank,flush=True)
if __name__=='__main__':fit()
