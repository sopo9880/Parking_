"""Independent COCO-padded-mask and bbox sweep: largest and smallest predicted crop per arm/photo."""
from inputs import *
import numpy as np
from pycocotools import mask as coco
from registry import get_refs
from geometry import overlaps,bb,blob,polygon,boxes_xyxy
from data import canvas
def run():
    rows=inventory();assert make_seal(rows)==json.loads((STORE/'seal.json').read_bytes())
    refs=get_refs(rows);pairs=preds=photos=0; worst=0.
    for i,r in selected(rows):
        rr=refs.get((r['source'],r['key']))
        if rr is None or not rr['items']:continue
        w,h=r['size'];shape=h,w; entries=rr['items']
        truth=[polygon(a['segmentation'],shape) for a in entries]
        rles=[coco.merge(coco.frPyObjects(a['segmentation'],h,w)) for a in entries]
        tb=boxes_xyxy(entries);rawbox=np.array([a['bbox'] for a in entries],float)
        ads=json.loads(packet(i).read_bytes())['arms'];photos+=1
        for a in ads.values():
            m=a['masks']
            if not m:continue
            sizes=[k[2]*k[3] for k in m];ids=sorted(set([int(np.argmin(sizes)),int(np.argmax(sizes))]))
            cut=[blob(m[j],shape) for j in ids];b=np.array([a['boxes'][j] for j in ids]);bs=b.copy();bs[:,2:]-=bs[:,:2]
            pr=[coco.encode(np.asfortranarray(canvas(m[j],shape))) for j in ids]
            b1=bb(b,tb);b2=coco.iou(bs,rawbox,[0]*len(truth));m1=overlaps(cut,truth);m2=coco.iou(pr,rles,[0]*len(truth))
            err=max(float(np.max(np.abs(b1-b2))),float(np.max(np.abs(m1-m2))));assert err<1e-9
            worst=max(err,worst);preds+=len(ids);pairs+=m1.size
    audit={'photos':photos,'predictions':preds,'mask_pairs':int(pairs),'box_pairs':int(pairs),'max_abs_difference':worst}
    put(OUT/'audit.json',canonical(audit));print(audit)
if __name__=='__main__':run()

