from pathlib import Path
import sys,json,os,hashlib,tarfile
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'observation_map'))
from io_public import LAB,SRC,inventory,group,put,canonical,sha
sys.path.insert(0,str(HERE))
from data import unpack,META
from geom_anchor import features,center
from collections import defaultdict,Counter
from geometry import boxes_xyxy,bb,match,allowed
STORE=Path(os.environ.get('APX01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingBayAnchor20261218'))
OUT=ROOT/'reports/bay-anchor'
def groups():
    rr=inventory();a=defaultdict(list)
    for i,r in enumerate(rr):
        g=group(r)
        if g=='ufpr05' or g.startswith('cam') and g!='cam1':a[g].append((r['pixel'],i,str(r['key']),0))
    for i,r in enumerate(json.loads((LAB/'bridge/images.json').read_bytes())):a[r['source']].append((r['pixel'],i,str(r['key']),1))
    a={g:sorted(li)[:32 if g.startswith('cam') else 64] for g,li in a.items()};assert len(a)==11 and sum(map(len,a.values()))==448
    return a
def cached(r):
    pixel,i,_,kind=r
    if kind:
        z=json.loads((LAB/'bridge/records'/f'{i:04d}.json').read_bytes());a=z['result'];box,m=a['boxes'],a['H']
    else:
        z=json.loads((LAB/'public'/f'{i:04d}-0.json').read_bytes());a=z['out'];box,m=a['boxes']['H'],a['masks']['H']
    assert pixel==z['pixel'] and i==z['index'] and len(box)==len(m)
    b=np.asarray(box,float).reshape(-1,4)
    f=[features(v,(p[0],p[1],unpack(p))) for v,p in zip(b,m,strict=True)]
    return b,f
def data_for(g,records,tag):
    cnr=g.startswith('cam');sub='CNRPark-EXT/cnr-camera-'+g[3:] if cnr else 'PKLot/'+g
    archive=META/('annotations/original/'+tag+'/'+sub+'_'+tag+'.tar.xz')
    with archive.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    with tarfile.open(archive) as t:
        m,=[m for m in t if m.isfile() and m.name.endswith('.json')];doc=json.load(t.extractfile(m))
    keys={key for _,_,key,_ in records};labels={};mp={}
    for im in doc['images']:
        if cnr:
            day,hh,mm,ss=Path(im['file_name']).stem.split('_');assert int(ss)==0;key=g[3:]+'/'+day+'/'+str(int(hh)*60+int(mm))
        else:key=str(im['id'])
        if key not in keys:continue
        assert key not in labels;mp[im['id']]=key;labels[key]=(im.get('annotationsRectangle'),[])
    for a in doc['annotations']:
        if a['image_id'] in mp:labels[mp[a['image_id']]][1].append(a)
    return labels,digest
def reference(cars,spots,boxes):
    cz,car=cars;sz,sp=spots;tb=boxes_xyxy(car);cm=np.where(allowed(tb,cz,False))[0]
    bx=np.where(allowed(boxes,cz,False))[0];mm=match(bb(boxes[bx],tb[cm]),.5);pair={int(cm[v]):int(bx[u]) for u,v in mm.items()}
    by=defaultdict(list);oc=defaultdict(list)
    for i,a in enumerate(car):by[a.get('car_id',-1)].append(i)
    for i,a in enumerate(sp):
        if int(a['category_id'])==1:oc[a.get('car_id',-1)].append(i)
    polys=[]
    for a in sp:
        q=a['segmentation'];assert len(q)==1;polys.append(np.array(q[0],float).reshape(-1,2))
    meta=Counter(occupied=sum(map(len,oc.values())),proposals=len(bx),frame=1);out=[]
    for v,keys in oc.items():
        if not isinstance(v,int) or v<0:meta['invalid']+=len(keys);continue
        if len(keys)!=1 or len(by[v])>1:meta['ambiguous_id']+=len(keys);continue
        if not by[v]:meta['missing_car']+=1;continue
        j=keys[0];car_i=by[v][0];c,area=center(polys[j])
        if sz is not None and not (sz[0]<=c[0]<=sz[0]+sz[2] and sz[1]<=c[1]<=sz[1]+sz[3]):meta['roi_spot']+=1;continue
        if not np.any(cm==car_i):meta['roi_car']+=1;continue
        p=pair.get(car_i);meta['eligible']+=1
        if p is None:meta['undetected']+=1;continue
        meta['matched']+=1;out.append((p,j,c,area))
    assert meta['occupied']==sum(meta[k] for k in ('invalid','ambiguous_id','missing_car','roi_spot','roi_car','eligible'))
    assert meta['matched']+meta['undetected']==meta['eligible']
    return out,polys,meta
def packet(g,k):return STORE/g/(str(k)+'.json')
def seal(allg):
    h=hashlib.sha256()
    for g,rs in sorted(allg.items()):
        if g=='ufpr05':continue
        for k,r in enumerate(rs):
            raw=packet(g,k).read_bytes();a=json.loads(raw);assert a['pixel']==r[0];h.update(hashlib.sha256(raw).digest())
    return h.hexdigest()

