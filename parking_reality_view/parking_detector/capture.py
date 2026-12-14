"""Build a private input stream. Only the raw panel or photo is supplied to the detector."""
from settings_local import (BASE,ROOT,STORE,SIZES,checked,hashes,sha,pixels,pixel_id,save,read,np,cv)
from pklot import load, SPLIT_LOCK
from hashlib import sha256
from collections import Counter
from time import perf_counter
import sys
import argparse

DEPS=['PROTOCOL_ko.md','settings_local.py','capture.py','pklot.py','../vehicle_evidence/inputs.py',
      '../position_preservation/acquire.py','../view_witness/site_run.py','../overlap_evidence/anchors.py',
      '../study-partial-count/native.py']


def public(stream):
    sys.path.insert(0,str(BASE/'position_preservation'))
    from acquire import cnr,epfl
    from inputs import photos
    from verify import open_seal
    rows=[]
    train=set()
    records,_=load()
    for r in records:
        if r['split']=='train':
            train.add(r['pixel'])
    def add(name,key,raw,im,orig):
        pix=pixel_id(im)
        if pix in train:
            raise ValueError('Training pixels present in evaluation')
        h,w=im.shape[:2]
        rows.append(dict(source=name,key=key,offset=stream.tell(),length=len(raw),size=[w,h],
                         pixel=pix,sha=sha256(raw).hexdigest()))
        stream.write(raw)
        return orig
    references={}
    for r in records:
        if r['split']=='train':
            continue
        raw=checked(ROOT/r['filename'],r['sha']).read_bytes()
        add(r['split'],r['key'],raw,pixels(raw),None)
    for generator in (cnr,epfl):
        for name,key,raw,orig in generator():
            references[name+'/'+key]=add(name,key,raw,pixels(raw),orig.tolist())
        print('Read public images',generator.__name__,len(rows),flush=True)
    for (k,raw,im),old in zip(photos(),open_seal()[2],strict=True):
        assert old['key']==k
        u=old['references']['native']
        orig=np.column_stack([np.array(u['coords']).reshape(-1,4),u['scores'],u['types']])
        references['ndis/'+k]=add('ndis',k,raw,im,orig.tolist())
    assert Counter(r['source'] for r in rows)==SIZES
    assert len(set((r['source'],r['key']) for r in rows))==len(rows)
    return rows,references,dict(pk=sha(SPLIT_LOCK),train_overlap=0)


def site(stream):
    sys.path.insert(0,str(BASE/'view_witness'))
    import site_run as sr
    sr.LAB=STORE
    stamps=sr.check_source(video=True)
    _, selected, _, common=sr.joined(stamps)
    mats=sr.exact.projection(sr.read(sr.base.GRID)['monitor_grid']['grid_xy'],1920,1080)
    assert len(mats)==3 and tuple(sr.exact.SIZE)==(864,486)
    rows=[]
    old={}
    for i,frame in sr.decode(sorted(selected),stamps):
        panels=np.stack([cv.warpPerspective(frame,m,sr.exact.SIZE) for m in mats])
        r=selected[i]
        old[str(i)]=r['main']
        rows.append(dict(source='site',key=str(i),offset=stream.tell(),length=panels.nbytes,
                         pixel=[pixel_id(p) for p in panels],size=list(sr.exact.SIZE),tick=r['tick'],
                         review_key=r['review_key'],pts=float(stamps[i])))
        stream.write(panels)
    assert len(rows)==124+42-common and np.all(np.diff([r['pts'] for r in rows])>0)
    return rows,old,dict(source=sr.base.sha(sr.base.GRID),stamps=len(stamps),grid=124,other=42,both=common)


def files(name):
    assert name in ['public','site']
    return [STORE/(name+ext) for ext in ('-private.bin','-private.json','-reference-private.json','-seal.json')]


def capture(name):
    path,meta,old,stamp=files(name)
    if stamp.exists():
        print('Existing input stream',name,len(inventory(name)))
        return
    start=perf_counter()
    tmp=path.with_suffix('.writing')
    with tmp.open('wb') as f:
        rows,references,aux=(site if name=='site' else public)(f)
    tmp.replace(path)
    lock=dict(inputs=sha(path),manifest=save(meta,rows),archive=save(old,references),
              aux=aux,code=hashes(*DEPS),n=len(rows),sizes=Counter(r['source'] for r in rows),
              seconds=perf_counter()-start)
    save(stamp,lock,True)
    print('Frozen inputs',name,lock['sizes'],round(lock['seconds'],2),flush=True)


def inventory(name):
    path,meta,_,stamp=files(name)
    seal=read(stamp)
    assert seal['code']==hashes(*DEPS)
    checked(path,seal['inputs'])
    return read(checked(meta,seal['manifest']))


def batches(name):
    rows=inventory(name)
    with files(name)[0].open('rb') as f:
        for row in rows:
            assert row['offset']==f.tell()
            raw=f.read(row['length'])
            if name=='site':
                ims=list(np.frombuffer(raw,np.uint8).reshape(3,486,864,3))
                assert [pixel_id(im) for im in ims]==row['pixel']
            else:
                assert row['sha']==sha256(raw).hexdigest()
                ims=[pixels(raw)]
                assert pixel_id(ims[0])==row['pixel']
            assert all(list(im.shape[1::-1])==row['size'] for im in ims)
            yield row,ims
        assert not f.read(1)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name',choices=['public','site'])
    capture(parser.parse_args().name)
