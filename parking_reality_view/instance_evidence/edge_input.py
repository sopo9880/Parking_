"""Read only the image table from the car archives. Select without any label information."""
import hashlib
import json
import tarfile
from records import CACHE,vm,np,cv,read,sha,write,fixed,HERE,strip_ids
from lab import public_rows

POOLS={'pucpr':'1a08a39c53e2c8eed19a54edd4e2d91135e8632e859786b5c26b829774127f4c',
       'ufpr04':'6a3831bb5af85685942cd4a018e3dcef1ccca2043f870f8f7d6f2b571308e977'}
INVENTORY=CACHE/'edge-inventory.json'


def archive(name):
    return fixed(vm.META/f'annotations/original/cars/PKLot/{name}_cars.tar.xz',POOLS[name])


def image_table(name):
    with tarfile.open(archive(name)) as t:
        m,=[v for v in t if v.isfile() and v.name.endswith('.json')]
        text=t.extractfile(m).read().decode('utf-8')
        begin=text.index('[',text.index('"images"'))
        images,_=json.JSONDecoder().raw_decode(text,begin)
        assert len(images)==len({a['id'] for a in images})=={'pucpr':4156,'ufpr04':2754}[name]
    return {str(a['id']):a['file_name'] for a in images}


def payload(rel):
    path=(vm.META/rel).resolve()
    assert path.is_relative_to(vm.META.resolve())
    x=path.read_bytes()
    img=cv.imdecode(np.frombuffer(x,np.uint8),cv.IMREAD_COLOR)
    assert img.shape==(720,1280,3)
    return img,hashlib.sha256(x).hexdigest(),hashlib.sha256(img).hexdigest()


def slices(i):
    y=[240,360,480][i%3]
    return [0,y] if i%2==0 else [y,720]


def main():
    hist=read(fixed(vm.LAB/'bridge/images.json',
            '56adf6bfb584ae82b0afc871a358b8ba8e4a95ddec891064b77f986eed93e3a2'))
    old=hist+public_rows()
    seen={(r['source'],str(r['key'])) for r in old}
    digests={r['sha'] for r in old}
    pixels={r['pixel'] for r in old}
    items=[]
    for name in POOLS:
        names=image_table(name)
        def rank(k):
            return hashlib.sha256(f'IVE01 / {name} / {k}'.encode()).digest()
        n=0
        for k in sorted(names,key=rank):
            if (name,k) in seen:
                continue
            img,h,p=payload(names[k])
            if h in digests or p in pixels:
                continue
            digests.add(h)
            pixels.add(p)
            items.append(dict(source=name,key=k,path=names[k],sha=h,pixel=p,crop=slices(n)))
            n+=1
            if n==128:
                break
        assert n==128
    write(INVENTORY,dict(images=items,code=sha(HERE/'edge_input.py'),prior_images=len(old)))
    print('fixed inventory',len(items),'external photos',len(old),'comparisons excluded',sha(INVENTORY))


if __name__=='__main__':
    main()
