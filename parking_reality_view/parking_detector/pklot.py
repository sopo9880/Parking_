"""Deterministic PKLot splits. Never touch the field tree or training-time validation rows."""
from collections import defaultdict,Counter
from hashlib import sha256
import tarfile
import json
from settings_local import ROOT,STORE,hashes,sha,read,save,pixels,pixel_id,checked

SPLIT=STORE/'pk-split-private.json'
SPLIT_LOCK=STORE/'pk-lock.json'
PK_SOURCES=('pucpr','ufpr04','ufpr05')


def source(name):
    assert name in PK_SOURCES
    return ROOT/f'annotations/original/cars/PKLot/{name}_cars.tar.xz'


def content(name):
    with tarfile.open(source(name)) as t:
        f=next(k for k in t if k.name.endswith('.json') and k.isfile())
        return t.extractfile(f).read().decode('utf8')


def metadata(name):
    body=content(name)
    i=body.index('[',body.index('"images"'))
    return json.JSONDecoder().raw_decode(body,i)[0]


def subset_targets(name,keep):
    # Annotation records not in the requested set are never emitted.
    result=defaultdict(list)
    body=content(name)
    i=body.index('[',body.index('"annotations"'))+1
    dec=json.JSONDecoder()
    while True:
        while body[i] in ' \t\n\r,':
            i+=1
        if body[i]==']':
            break
        a,i=dec.raw_decode(body,i)
        if a['image_id'] not in keep:
            continue
        assert a['category_id']==1 and not a['iscrowd']
        x,y,w,h=a['bbox']
        if min(w,h)<=0:
            raise ValueError('Nonpositive box size')
        result[a['image_id']].append([x,y,x+w,y+h])
    return result


def day(row):
    return '-'.join(str(k).zfill(2) for k in row['date'])


def sample(rows,n):
    assert n<=len(rows)
    return [rows[(2*i+1)*len(rows)//(2*n)] for i in range(n)]


def plan():
    for name in PK_SOURCES:
        rows=sorted(metadata(name),key=lambda r:(r['date'],r['time'],r['id']))
        assert all([r['width'],r['height']]==[1280,720] for r in rows)
        if name=='ufpr05':
            yield 'pk_camera', name, sample(rows,256)
        else:
            dates=sorted(set(map(day,rows)))
            last=dates[len(dates)*4//5]
            yield 'train', name, sample([r for r in rows if day(r)<last],384)
            yield 'pk_time', name, sample([r for r in rows if day(r)>=last],64)


def build():
    info=hashes('pklot.py','PROTOCOL_ko.md')
    if SPLIT_LOCK.exists():
        return load()[1]
    records=[]
    summary=[]
    for split,name,selected in plan():
        fit=split=='train'
        labels=subset_targets(name,{r['id'] for r in selected}) if fit else {}
        days=sorted(set(map(day,selected)))
        summary.append(dict(split=split,source=name,n=len(selected),dates=len(days),
                            first=days[0],last=days[-1],train_boxes=sum(map(len,labels.values())) if fit else None))
        print(summary[-1],flush=True)
        for r in selected:
            raw=(ROOT/r['file_name']).read_bytes()
            im=pixels(raw)
            assert im.shape==(720,1280,3)
            key=str(r['id'])
            rows=dict(split=split,source=name,key=key,filename=r['file_name'],day=day(r),
                      sha=sha256(raw).hexdigest(),pixel=pixel_id(im))
            if fit:
                rows.update(rect=r['annotationsRectangle'],boxes=labels[r['id']])
            records.append(rows)
    for attr in ['key','filename','sha','pixel']:
        group=defaultdict(set)
        for row in records:
            group[row[attr]].add(row['split'])
        if any(len(v)>1 for v in group.values()):
            raise ValueError(f'Same {attr} used in multiple splits')
    for name in PK_SOURCES[:2]:
        assert max(r['day'] for r in records if r['source']==name and r['split']=='train') < min(
               r['day'] for r in records if r['source']==name and r['split']=='pk_time')
    lock=dict(code=info,private=save(SPLIT,records),sources={n:sha(source(n)) for n in PK_SOURCES},
              splits=summary,sizes=Counter(r['split'] for r in records),
              unique={k:len({r[k] for r in records}) for k in ['key','filename','sha','pixel']})
    save(SPLIT_LOCK,lock,True)
    return lock


def load():
    lock=read(SPLIT_LOCK)
    assert lock['code']==hashes('pklot.py','PROTOCOL_ko.md')
    assert all(sha(source(n))==v for n,v in lock['sources'].items())
    return read(checked(SPLIT,lock['private'])),lock


if __name__=='__main__':
    print(build(),flush=True)
