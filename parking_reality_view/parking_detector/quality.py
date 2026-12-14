"""A pre-score, paired low-resolution repeat on *public* photographs only."""
from settings_local import (STORE,read,save,sha,checked,hashes,np,cv,Usage,pixel_id,pixels)
from capture import inventory,files
from direct import YOLODirect,validate,restore,paths
from hashlib import sha256
import argparse

ADAPTED=('A','D','E','F')
SELECT=('pk_camera','ndis')
CODE=('quality.py','QUALITY_ko.md','direct.py','settings_local.py','capture.py')


def selected():
    manifest=inventory('public')
    with files('public')[0].open('rb') as f:
        for meta in manifest:
            if meta['source'] not in SELECT:
                continue
            f.seek(meta['offset'])
            im=pixels(f.read(meta['length']))
            assert pixel_id(im)==meta['pixel']
            h,w=im.shape[:2]
            k=min(1.,512/max(w,h))
            small=cv.resize(im,(round(w*k),round(h*k)),interpolation=cv.INTER_AREA)
            ok,raw=cv.imencode('.jpg',small,[cv.IMWRITE_JPEG_QUALITY,65])
            assert ok
            yield meta,cv.resize(pixels(raw),(w,h),interpolation=cv.INTER_LINEAR)


def files_for(name):
    return STORE/f'low-{name}-private.json',STORE/f'low-{name}-seal.json'


def confirm():
    digests=set()
    out={}
    for m in ADAPTED:
        path,seal=files_for(m)
        lock=read(seal)
        assert lock['parent']==sha(paths(m,'public')[1]) and lock['code']==hashes(*CODE)
        assert lock['weights']==restore(m,'public')['config']['model']['weight_sha']
        checked(path,lock['pred'])
        digests.add(lock['inputs'])
        out[m]=sha(seal)
    assert len(digests)==1
    return out


def run(method):
    import torch
    torch.set_num_threads(2)
    rows=[]
    inputs=sha256()
    path,seal=files_for(method)
    if seal.exists():
        raise FileExistsError('This stage was already frozen')
    orig=restore(method,'public')
    with torch.inference_mode():
        model=YOLODirect(method)
        assert model.spec==orig['config']['model']
        usage=Usage()
        for i,(meta,im) in enumerate(selected()):
            result=model([im],False)[0]
            validate(result,meta['size'])
            code=pixel_id(im)
            inputs.update(code.encode())
            rows.append(dict(source=meta['source'],key=meta['key'],pixel=code,det=result))
            if i%10==0:usage.sample()
    assert len(rows)==515
    summary=dict(n=len(rows),code=hashes(*CODE),parent=sha(paths(method,'public')[1]),
                 inputs=inputs.hexdigest(),weights=model.spec['weight_sha'],pred=save(path,rows),usage=usage.finish())
    print(method,len(rows),save(seal,summary,True),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('method',choices=ADAPTED)
    run(p.parse_args().method)
