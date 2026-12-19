"""Local prediction only. Inputs are prior predictions and observation-only image bundles."""
import hashlib,sys
import numpy as np
import cv2 as cv
from core import step
from utils import *
def images(mode,groups):
    public=mode=='epfl'
    n='public' if public else 'site'
    s=read(checked(STORE/(n+'-seal.json'),('b263fec456b17f1450b4a214d0e9a0f564229e9ea434685f7b66d56405c6c83b' if public else '9692f5a0b6c2f596495a2d21f9984cadbd8ccc0fbf1d074d632386426cbb6e44')))
    meta={r['key']:r for r in read(checked(STORE/(n+'-private.json'),s['manifest'])) if not public or r['source']=='epfl'}
    with checked(STORE/(n+'-private.bin'),s['inputs']).open('rb') as f:
        for r in groups:
            m=meta[r['key']];f.seek(m['offset']);raw=f.read(m['length'])
            if public:
                assert hashlib.sha256(raw).hexdigest()==m['sha']
                im=cv.imdecode(np.frombuffer(raw,np.uint8),cv.IMREAD_COLOR);h=m['pixel']
            else:
                im=np.frombuffer(raw,np.uint8).reshape(3,486,864,3)[r['idx']];h=m['pixel'][r['idx']]
            assert hashlib.sha256(np.ascontiguousarray(im)).hexdigest()==h
            yield cv.cvtColor(im,cv.COLOR_BGR2GRAY)
def run():
    LAB.mkdir(exist_ok=True)
    if (LAB/'seal.json').exists():getpred();print('existing seal verified');return
    prior=read(checked(TWW/'predictions.json',PRIOR));result={}
    for mode in ('site','epfl'):
        pub=mode=='epfl'; group=lambda r:int(r['key'].split('/')[0]) if pub else int(r['idx'])
        seq=lambda r:int(r['key'].split('/')[1]) if pub else r['grid']
        rows=sorted(prior[mode],key=lambda r:(group(r),seq(r)));lastG=None
        res=[]
        for r,im in zip(rows,images(mode,rows),strict=True):
            d=[q[:4] for q in r['D']]
            if group(r)==lastG:
                assert seq(r)>lastSeq
                arms,tag=step(prev,d,old,im)
            else:arms={a:d for a in 'PMH'};tag=[]
            res.append(dict(key=r['key'],group=group(r),t=seq(r),D=d,B=[q[:4] for q in r['B']],F=len(r['F']),tag=tag,**arms))
            lastG,lastSeq,old,prev=group(r),seq(r),im,d
        result[mode]=res
    assert len(result['site'])==372 and len(result['epfl'])==126
    put(LAB/'predictions.json',result)
    put(LAB/'seal.json',dict(predictions=sha(LAB/'predictions.json'),sources={n:sha(HERE/n) for n in ('PROTOCOL_ko.md','core.py','freeze.py','utils.py')},parent=PRIOR))
    print(read(LAB/'seal.json')['predictions'])
if __name__=='__main__':run()
