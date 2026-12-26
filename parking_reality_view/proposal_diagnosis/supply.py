"""Private I/O only. Importing the parent lab also blocks all socket connections."""
from pathlib import Path
from itertools import islice
import base64
import hashlib
import json
import sys
import zlib

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=ROOT/'reports/proposal-diagnosis'
sys.path.insert(0,str(ROOT/'instance_evidence'))
import records as ive
from records import HOME,LAB,STORE,vm,np,cv,read,write,sha,fixed,NAMES
from rules import per_image
from lab import public_rows,panel_cache
from edges import edge_rows,inventory
from edge_input import payload,image_table,POOLS

FOLDER=HOME/'ParkingProposalDiagnosisPDG01'
assert __debug__ and not any((p/'.git').exists() for p in (FOLDER,*FOLDER.parents))
FOLDER.mkdir(exist_ok=True)
WEIGHT=FOLDER/'maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth'
WEIGHT_SHA='73cbd0190fcbe3ba339921fbce2c3a0b6bb9126c9a133c85e43a2a8e060a109e'
PLAN=FOLDER/'settings.json'
SEALED=FOLDER/'sealed.json'
FRESH=FOLDER/'new-private.json'
LENGTHS=dict(R=124,points=42,public=1818,strips=561,whole=256,cut=256,road=42,new=128)
PINS=dict(capture='18e338c1ef4e2cfdb0caf8158e55f5006174537b28cb244906b0d08c1d688976',
          resolved='96a32cf63c98bfcd156e2de4881f42749dfacd91a6642b90ab2e98804261443f',
          edge='63b2ab008162539031ffcfd6790d8cb437891fb9417d352d532af13a6e0fad9b')
BATCH=16


def encode(arr):
    a=np.asarray(arr,dtype='<f4')
    assert a.ndim==2 and np.isfinite(a).all()
    return base64.b64encode(zlib.compress(a.tobytes(),1)).decode('ascii')


def decode(s,width=4):
    return np.frombuffer(zlib.decompress(base64.b64decode(s)),dtype='<f4').reshape(-1,width)


def current():
    return {n:sha(HERE/n) for n in ['protocol.md','supply.py','propose.py','compare.py','collect.py']}


def parents():
    for k,d in PINS.items():
        fixed(ive.CACHE/(k+'.json'),d)
    return ive.after_lock()


def select():
    used=read(fixed(vm.LAB/'bridge/images.json',
        '56adf6bfb584ae82b0afc871a358b8ba8e4a95ddec891064b77f986eed93e3a2'))+inventory()+public_rows()
    ids={(r['source'],str(r['key']))for r in used}
    known={r[k]for r in used for k in ('sha','pixel')}
    out=[]
    for name in POOLS:
        table=image_table(name)
        def rank(k):
            return hashlib.sha256(f'PDG01 / {name} / {k}'.encode()).digest()
        n=0
        for k in sorted(table,key=rank):
            if (name,k) in ids:
                continue
            _,h,p=payload(table[k])
            if h in known or p in known:
                continue
            known.update((h,p))
            out.append(dict(source=name,key=k,path=table[k],sha=h,pixel=p))
            n+=1
            if n==64:
                break
        assert n==64
    assert len(used)==3312
    write(FRESH,dict(images=out,excluded=len(used)))
    return out


def inputs(kind,refs,images=True):
    """Join by source and tick. Evaluation iterators never need to re-open the pixels."""
    prev,raw,final=refs
    if kind in ('whole','cut','new'):
        new=kind=='new'
        records=read(FRESH)['images'] if new else inventory()
        priors=([None]*len(records) if new else edge_rows())
        for j,(row,v) in enumerate(zip(records,priors,strict=True)):
            item=None if new else v[kind]
            a,b=row['crop'] if kind=='cut' else (0,720)
            im=None
            if images:
                arr,h,p=payload(row['path'])
                assert (h,p)==(row['sha'],row['pixel'])
                im=arr[a:b]
            yield j,[im],[(None,None) if new else (item['p'],item['d'])],(b-a,1280)
        return
    pix=panel_cache() if kind=='R' and images else None
    rows=public_rows() if kind in ('strips','public') else None
    if kind=='points':
        rows=[r for r in vm.source('site')[1]if r['review_key']]
    f=None
    if rows and images:
        f=(STORE/(('site' if kind=='points' else 'public')+'-private.bin')).open('rb')
    road=ive.kit() if kind=='road' else None
    try:
        ar=zip(ive.union(kind,raw,prev),final.rows(kind),strict=True)
        if kind=='public':
            ar=islice(ar,LENGTHS[kind])
        for i,(old,dec) in enumerate(ar):
            key=old['key']
            assert old['i']==dec['i']==i and dec['key']==key
            data=list(zip(per_image(old),dec['out'],strict=True))
            if kind=='R' and key%20:
                continue
            if not images:
                imgs=[None]*len(data)
            elif kind=='R':
                imgs=list(pix[key])
            elif kind=='road':
                imgs=[cv.imread(str(fixed(road[key],raw.plan['road'][key])))]
            else:
                imgs=list(vm.fetch(f,rows[key]))
                if kind=='strips':
                    x=imgs[0].copy()
                    x[:,~ive.visible(x.shape[1])]=114
                    imgs=[x]
            assert len(imgs)==len(data)
            yield key,imgs,data,tuple(old['hw'])
    finally:
        if f:
            f.close()


def block(kind,j):
    base=FOLDER/'chunks'/kind/f'{j:05}'
    return base.with_suffix('.jsonl'),base.with_suffix('.pin')


def put(kind,j,h,rows):
    data,seal=block(kind,j)
    assert not seal.exists()
    data.parent.mkdir(parents=True,exist_ok=True)
    tmp=data.with_suffix('.tmp')
    with tmp.open('w',encoding='utf8',newline='\n') as f:
        for obj in rows:
            f.write(json.dumps(obj,separators=(',',':'),allow_nan=False)+'\n')
    tmp.replace(data)
    write(seal,dict(plan=h,kind=kind,j=j,n=len(rows),digest=sha(data)))


def read_block(kind,j,h):
    data,pin=block(kind,j)
    a=read(pin)
    assert (a['plan'],a['kind'],a['j'],a['n'])==(h,kind,j,min(BATCH,LENGTHS[kind]-j))
    rows=list(map(json.loads,fixed(data,a['digest']).read_bytes().splitlines()))
    assert [r['i']for r in rows]==list(range(j,j+a['n']))
    return rows


def guard():
    seal=read(SEALED)
    plan=read(fixed(PLAN,seal['plan']))
    assert plan['files']==current() and plan['pins']==PINS and plan['lengths']==LENGTHS
    fixed(FRESH,plan['more'])
    for kind,n in LENGTHS.items():
        for j,s in zip(range(0,n,BATCH),seal['parts'][kind],strict=True):
            fixed(block(kind,j)[1],s)
            list(read_block(kind,j,seal['plan']))
    return seal


def rows(kind,refs,images=False):
    seal=read(SEALED)
    def iter_records():
        for j,s in zip(range(0,LENGTHS[kind],BATCH),seal['parts'][kind],strict=True):
            fixed(block(kind,j)[1],s)
            yield from read_block(kind,j,seal['plan'])
    for i,(raw,new) in enumerate(zip(inputs(kind,refs,images),iter_records(),strict=True)):
        key,ims,base,hw=raw
        assert i==new['i'] and new['key']==key and tuple(new['hw'])==hw
        batch=[]
        for im,(p,d),x in zip(ims,base,new['views'],strict=True):
            if images:
                assert hashlib.sha256(im).hexdigest()==x['pixel']
            if kind=='new':
                p,d=x['p'],x['d']
            batch.append((p,d,x,im))
        yield i,key,hw,batch


if __name__=='__main__':
    print('Reserved public images',len(select()),sha(FRESH))
