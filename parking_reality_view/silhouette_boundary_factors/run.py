from pathlib import Path
import sys,json,os
from collections import Counter
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/silhouette-boundary-factors';sys.path.insert(0,str(R/'vacancy_silhouette_transfer'))
from shared import C as PRE,by_site,bounds,mask,raw,sha,dump,observe,feature,cv2,corroborate
from experiment import prep
from mix import mix
C=Path(os.environ['LOCALAPPDATA'])/'ParkingSilhouetteBoundaryFactorsSBF01'
PLAN='48c4ac0decf0d120602a8a5550bf368f7ee421fc07f6ccb3cec8e9a388e3e815';SEAL='dac3cc1587607c16575be512b359417742466ff6fa610a6bda09ae14c791d925'
def locked():
    f=PRE/'plan.json';h=PRE/'raw.json';assert sha(f.read_bytes())==PLAN and sha(h.read_bytes())==SEAL
    return json.loads(f.read_bytes()),json.loads(h.read_bytes())['sites']
def main():
    from single import Single
    import torch
    torch.set_num_threads(2);cv2.setNumThreads(1);net=Single(False);C.mkdir(exist_ok=True);plan,previous=locked();full={}
    for g,rows in plan.items():
        z,ix,ims,ref,_=by_site(g);B=np.asarray(z['anchors']);trained=prep(g,z,ix,ims,{r[1] for r in rows});out=[]
        for i,(j,a,oc,ci,em,num) in enumerate(rows):
            refcar=ref[str(ix[oc]['key'])][1][ci];box=bounds(refcar);m=mask(refcar,box);l,t,r,b=box;assert m.sum()==num
            base=raw(ims[j],ix[j]);raw_patch=base[t:b,l:r];rec={}
            for cond,src in [('C',oc),('P',em)]:
                donor=raw(ims[src],ix[src])[t:b,l:r];rec[cond]={}
                for mode in ['H0','H1','F0','F1']:
                    patch,ring=mix(raw_patch,donor,m,mode);frame=base.copy();frame[t:b,l:r]=patch
                    assert np.array_equal(patch[~m],raw_patch[~m]);digest=sha(frame.tobytes());change=np.abs(patch.astype(np.int32)-raw_patch.astype(np.int32))
                    if mode=='H0':
                        prev=previous[g][i][cond];assert prev['sha']==digest;hb=prev['H'];v=prev['V'];d=prev['dist'];bb=prev['bb']
                    else:
                        with torch.inference_mode():boxes,_=net.detect(frame,'H')
                        bb=boxes.tolist();hb=any(i==a for i,_ in observe(boxes/[1280,720,1280,720],B));v,d=corroborate(feature(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),B[a]),trained[a])
                    rec[cond][mode]=dict(H=bool(hb),V=bool(v),clear=bool(not hb and v),bb=bb,dist=d,sha=digest,ring=int(ring.sum()),area=num,ring_abs=int(change[ring].sum()),all_abs=int(change[m].sum()))
            out.append(rec)
        full[g]=out;print(g,len(out),'complete',flush=True)
    dump(C/'records.json',full)
if __name__=='__main__':main()

