
"""Explicit image-space conversion for crops, points, masks and flow vectors."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Coordinates:
    source: tuple[int,int]
    target: tuple[int,int]

    def __post_init__(self):
        if len(self.source)!=2 or len(self.target)!=2 or min(*self.source,*self.target)<=0:
            raise ValueError("Image sizes must be positive (width, height)")

    def points(self, points):
        return np.asarray(points,dtype=float) * np.divide(self.target,self.source)

    def boxes(self, boxes):
        array=np.asarray(boxes,dtype=float)
        if array.shape[-1]!=4 or not np.isfinite(array).all():
            raise ValueError("Boxes must have four finite edges")
        return self.points(array.reshape(*array.shape[:-1],2,2)).reshape(array.shape)

    def bounds(self, box, inset=0):
        lo,hi=self.boxes(box).reshape(2,2)
        if (hi<=lo).any() or not 0<=inset<.5:
            return None
        pad=(hi-lo)*inset
        lo=np.maximum(np.floor(lo+pad),0).astype(int)
        hi=np.minimum(np.ceil(hi-pad),self.target).astype(int)
        if (hi<=lo).any():
            return None
        return with_order(lo,hi)

    def crop(self, pixels, box, inset=0):
        self.check_image(pixels,self.target)
        bounds=self.bounds(box,inset)
        if bounds is None:
            return None
        l,t,r,b=bounds
        return pixels[t:b,l:r]

    def mask(self, labels):
        self.check_image(labels,self.source)
        # OpenCV requires a supported scalar type. Boolean inputs are converted.
        kind=labels.dtype
        typed=labels.astype(np.uint8) if kind==np.bool_ else labels
        return cv2.resize(typed,self.target,interpolation=cv2.INTER_NEAREST_EXACT).astype(kind,copy=False)

    @staticmethod
    def check_image(image, size):
        if image.shape[:2]!=size[::-1]:
            raise ValueError("Image dimensions disagree with coordinate space")


def with_order(lo,hi):
    return int(lo[0]),int(lo[1]),int(hi[0]),int(hi[1])


def vehicle_flow(previous,current,box,geometry):
    """Estimate displacement in cache pixels from points inside the converted box."""
    geometry.check_image(previous,geometry.target)
    geometry.check_image(current,geometry.target)
    bounds=geometry.bounds(box,.12)
    if bounds is None:
        return None
    l,t,r,b=bounds
    mask=np.zeros_like(previous)
    mask[t:b,l:r]=255
    points=cv2.goodFeaturesToTrack(previous,24,.015,3,mask=mask)
    if points is None or len(points)<4:
        return None
    later,valid,_=cv2.calcOpticalFlowPyrLK(previous,current,points,None,winSize=(13,13),maxLevel=2)
    if later is None or valid is None:
        return None
    back,good,_=cv2.calcOpticalFlowPyrLK(current,previous,later,None,winSize=(13,13),maxLevel=2)
    if back is None or good is None:
        return None
    keep=(valid.ravel()>0)&(good.ravel()>0)&(np.linalg.norm(back[:,0]-points[:,0],axis=1)<1.1)
    if keep.sum()<4:
        return None
    return np.median((later-points)[keep,0],axis=0)
