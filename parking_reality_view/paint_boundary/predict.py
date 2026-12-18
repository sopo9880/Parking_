"""Read only the eight observation photographs per camera; spot labels are not an input."""
from paintdata import *
from data import fetch,fixed,RAW,unpack
from fingerprints import add
from surface import maps,score
import cv2,time
def run():
    cv2.setNumThreads(1);rows=inventory();groups=partitions(rows);dig={'H':hashlib.sha256()};kept={i for a,b in groups.values() for i in a};source={}
    for i,r in enumerate(rows):
        v=json.loads((LAB/'public'/f'{i:04d}-0.json').read_bytes())
        assert (v['pixel'],v['index'],v['part'])==(r['pixel'],i,0)
        add(dig,v['out'],bytes.fromhex(r['pixel']))
        if i in kept:source[i]=v['out']['masks']['H']
    expected=json.loads((ROOT/'reports/vehicle-masks/public-fingerprints.json').read_bytes())['methods']['H'];assert dig['H'].hexdigest()==expected
    status={};clock={}
    with fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb') as f:
        for g,(ii,unused) in groups.items():
            aa=[];vv=[];tic=time.perf_counter()
            for i in ii:
                r=rows[i];frame,=fetch(f,r);h,w=frame.shape[:2];new=(800,round(800*h/w))
                gray=cv2.resize(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),new,interpolation=cv2.INTER_AREA);aa.append(score(gray))
                m=np.zeros((h,w),np.uint8)
                for s in source[i]:
                    x,y,dx,dy,_=s
                    if dx:m[y:y+dy,x:x+dx]|=unpack(s)
                m=cv2.resize(m,new,interpolation=cv2.INTER_NEAREST)
                vv.append(cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15))).astype(bool))
            a,n=maps(aa,vv);rb=enc(a);assert np.array_equal(dec(rb),a);put(out(g),rb)
            status[g]=dict(visible3=n,area=a[0].size,emitted=[int(v.sum()) for v in a]);clock[g]=(time.perf_counter()-tic)*1000
    frozen={'maps':seal(groups),'H':expected,'observations':80,'cameras':10,'predictor':{n:sha((HERE/n).read_bytes()) for n in ('PROTOCOL_ko.md','surface.py','predict.py','paintdata.py')},'coverage':status}
    put(STORE/'seal.json',canonical(frozen))
    if not (STORE/'timing.json').exists():put(STORE/'timing.json',canonical(clock))
    print('SEALED',frozen['maps'],flush=True)
if __name__=='__main__':run()

