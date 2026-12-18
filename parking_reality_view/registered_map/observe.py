from pathlib import Path
import sys,json,os
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'bay_heatmap'),str(ROOT/'density_head'),str(ROOT/'view_change')]
from predict import hdr,seal,EV,STORE as OLD
from shared import split,LAB,SRC,fixed,RAW,fetch,sha,put,canonical
import bridge as ex
import estimate as est
import cv2,numpy as np
from warp import *
STORE=Path(os.environ.get('RGM01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingRegisteredMap20261218'));OUT=ROOT/'reports/registered-map'
def path(g,j):return STORE/g/(str(j)+'.json')
def digest():return sha(b''.join(path(g,j).read_bytes() for g in EV for j in range(16)))
def sol(a,b):
    u,v=est.matches(a,b,False);d,inlier=est.fit(u,v);guard=est.solve(u,v,(360,640),True)
    n=0 if d is None else len(np.unique((u[inlier,0]*4/640).astype(int).clip(0,3)+4*(u[inlier,1]*4/360).astype(int).clip(0,3)))
    return d,guard,n
def main():
    cv2.setNumThreads(1);rows,br,gs=split();fh=fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb');handles=[r for g in ex.SETS for r in ex.picture_list(g)]
    def im(r):
        pix,i,key,k=r
        if k:
            ck,q,v=ex.read(handles[i]);assert (ck,q)==(br[i]['sha'],pix)
        else:
            v,=fetch(fh,rows[i]);assert pix==rows[i]['pixel']
        return cv2.cvtColor(cv2.resize(v,(640,360),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY),v.shape[:2]
    assert json.loads((OLD/'seal.json').read_bytes())['prediction']==seal();total=0
    for g in EV:
        source=json.loads(hdr(g).read_bytes());rs=gs[g];assert [x[0] for x in rs[:16]]==source['images'] and len({x[0] for x in rs[:32]})==32
        ref,sh=im(rs[0]);alt,_=im(rs[1]);fa,fb=[est.features(x,'S') for x in (ref,alt)];ab=sol(fa,fb)[0]
        for j,r in enumerate(rs[16:32]):
            dest,shape=im(r);assert sh==shape;output={}
            for mode,x in views(dest,j).items():
                fx=est.features(x,'S');d,b,n=sol(fa,fx);via=sol(fb,fx)[0];chain=None if (ab is None or via is None) else comp(ab,via)
                w=d if n>=4 and same(d,chain) else None
                transforms={k:None if m is None else m.tolist() for k,m in dict(I=E,D=d,G=b,W=w,WF=E if w is None else w).items()}
                output[mode]=transforms;total+=1
            put(path(g,j),canonical(dict(pixel=r[0],shape=shape,source=sha(hdr(g).read_bytes()),transforms=output)))
        print('sealed image transforms',g,flush=True)
    fh.close();assert total==288;put(STORE/'seal.json',canonical(dict(pred=digest(),base=seal(),code={x:sha((HERE/x).read_bytes()) for x in ('observe.py','warp.py','PROTOCOL_ko.md')})))
if __name__=='__main__':main()

