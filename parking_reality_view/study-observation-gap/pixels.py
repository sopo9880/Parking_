"""Paired context evidence without detector or trajectory changes."""
import cv2 as cv
import numpy as np

from cases import CAMS


def ordered_rect(box,w=864,h=486):
    x,y,r,b=box
    return (max(0,min(w-1,int(x))),max(0,min(h-1,int(y))),
            max(1,min(w,int(np.ceil(r)))),max(1,min(h,int(np.ceil(b)))))


def mask_boxes(rows, w=864,h=486):
    bits=np.zeros((h,w),bool)
    for box in rows:
        x,y,r,b=ordered_rect(box[:4],w,h)
        bits[y:b,x:r]=True
    return bits


def roi(move, endpoint, pad):
    shape=(486,864)
    if not move:
        return (0,0,shape[1],shape[0]),None
    x,y,r,b=move["first_box"]
    if endpoint:
        dx,dy=move["last_direction_xy"]
        x,r=x+dx,r+dx
        y,b=y+dy,b+dy
    w,h=r-x,b-y
    return ordered_rect((x-pad*w,y-pad*h,r+pad*w,b+pad*h)),ordered_rect((x,y,r,b))


def coherent(mask,min_size):
    n,labels,props,_=cv.connectedComponentsWithStats(mask.astype(np.uint8))
    keep=np.zeros(n,bool)
    keep[1:]=props[1:,cv.CC_STAT_AREA]>=min_size
    return keep[labels]


def fraction(mask,region):
    view=mask[region]
    return round(float(view.mean()),5) if view.size else 0.


def contexts(cache,panels,keys,cam,before,after,rect,focus,cfg):
    if any(t not in keys for t in before+after) or len(before)<3 or len(after)<3:
        return None
    ix=CAMS.index(cam)
    left=[panels[keys[t],ix] for t in before]
    right=[panels[keys[t],ix] for t in after]
    count=min(len(left),len(right))
    if count<3:
        return None
    # Signed persistence at the same pixel across three before/after pairs.
    luma=np.stack([cv.cvtColor(b,cv.COLOR_BGR2GRAY).astype(np.int16)-
                   cv.cvtColor(a,cv.COLOR_BGR2GRAY).astype(np.int16) for a,b in zip(left,right)])
    gray=np.stack([cache.gray[cache.index[b],ix].astype(np.int16)-
                   cache.gray[cache.index[a],ix].astype(np.int16) for a,b in zip(before,after)])
    chroma=np.stack([cv.cvtColor(b,cv.COLOR_BGR2LAB)[:,:,1:].astype(np.int16)-
                     cv.cvtColor(a,cv.COLOR_BGR2LAB)[:,:,1:].astype(np.int16) for a,b in zip(left,right)])
    bm=np.stack([mask_boxes(cache.observations(cam,t)) for t in before])
    am=np.stack([mask_boxes(cache.observations(cam,t)) for t in after])
    union=bm.any(axis=0)|am.any(axis=0)
    fixed=~union
    luma=luma-np.median(luma[:,fixed],axis=1)[:,None,None] if fixed.any() else luma
    gray=gray-np.median(gray,axis=(1,2))[:,None,None]
    chroma=chroma-np.median(chroma[:,fixed,:],axis=1)[:,None,None,:] if fixed.any() else chroma
    thresh=cfg["background_luma_min_delta"]
    native=coherent((luma>=thresh).all(axis=0)|(luma<=-thresh).all(axis=0),cfg["coherent_native_min_pixels"])
    down=coherent((gray>=thresh).all(axis=0)|(gray<=-thresh).all(axis=0),2)
    down_at_native=cv.resize(down.astype(np.uint8),(864,486),interpolation=cv.INTER_NEAREST).astype(bool)
    c=cfg["chroma_min_delta"]
    chroma_mask=coherent(((chroma>=c).all(axis=0)|(chroma<=-c).all(axis=0)).any(axis=2),
                         cfg["coherent_native_min_pixels"])
    region=np.zeros_like(native)
    x,y,r,b=rect
    region[y:b,x:r]=True
    if focus:
        fx,fy,fr,fb=focus
        footprint=np.zeros_like(native)
        footprint[fy:fb,fx:fr]=True
    else:
        footprint=region
    vacated=bm.all(axis=0)&~am.any(axis=0)
    # Neighbor changes with no YOLO footprint anywhere in either set.
    support=native|chroma_mask
    candidate_bg=vacated&support&footprint
    return {"native_luma_fraction":fraction(native,region),"cached_luma_fraction":fraction(down_at_native,region),
            "native_luma_only_fraction":fraction(native&~down_at_native,region),
            "native_chroma_only_fraction":fraction(chroma_mask&~native&~down_at_native,region),
            "new_pixel_outside_box_fraction":fraction(support&~union,region),
            "stable_footprint_change_fraction":fraction(candidate_bg,footprint),
            "box_presence_before":fraction(bm.any(axis=0),footprint),
            "box_presence_after":fraction(am.any(axis=0),footprint),
            "native_change_global_percent":round(float(support.mean()*100),3),
            "roi_touches_edge":x==0 or y==0 or r==864 or b==486,
            "color_and_luma_change_fraction":fraction(support,region)}
