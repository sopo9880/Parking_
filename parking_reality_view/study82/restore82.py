"""Scale, restore and align local imagery. Temporal outputs use current and past frames."""
import cv2 as cv
import numpy as np
import torch


def resize(image,factor,mode):
    return cv.resize(image,None,fx=factor,fy=factor,interpolation=mode)


def contrast(image):
    lab=cv.cvtColor(image,cv.COLOR_BGR2LAB)
    lab[:,:,0]=cv.createCLAHE(clipLimit=1.8,tileGridSize=(8,8)).apply(lab[:,:,0])
    return cv.cvtColor(lab,cv.COLOR_LAB2BGR)


def suppress_reflection(image):
    hsv=cv.cvtColor(image,cv.COLOR_BGR2HSV)
    lum=hsv[:,:,2].astype(np.float32)
    mask=np.clip((lum-200)/55,0,1)*np.clip((64-hsv[:,:,1].astype(np.float32))/64,0,1)
    hsv[:,:,2]=np.clip(lum-22*cv.GaussianBlur(mask,(0,0),3),0,255).astype(np.uint8)
    return cv.cvtColor(hsv,cv.COLOR_HSV2BGR)


def temporal(images,mode):
    current=images[-1]
    height,width=current.shape[:2]
    here=cv.cvtColor(current,cv.COLOR_BGR2GRAY)
    hh,ww=height//2,width//2
    here_small=cv.resize(here,(ww,hh),interpolation=cv.INTER_AREA)
    x,y=np.meshgrid(np.arange(width,dtype=np.float32),np.arange(height,dtype=np.float32))
    motion=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
    stack=[current.astype(np.float32)]
    for prior in images[:-1]:
        gray=cv.cvtColor(prior,cv.COLOR_BGR2GRAY)
        prior_small=cv.resize(gray,(ww,hh),interpolation=cv.INTER_AREA)
        flow=cv.resize(motion.calc(here_small,prior_small,None),(width,height),interpolation=cv.INTER_LINEAR)*2
        mapped=cv.remap(prior,x+flow[:,:,0],y+flow[:,:,1],cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
        delta=cv.absdiff(mapped,current).mean(axis=2)
        same=(delta<16)&(np.linalg.norm(flow,axis=2)<24)
        stack.append(np.where(same[:,:,None],mapped,current).astype(np.float32))
    if mode=="denoise":
        return np.median(stack,axis=0).astype(np.uint8)
    enlarged=np.stack([resize(f,2,cv.INTER_LANCZOS4) for f in stack])
    base=np.median(enlarged,axis=0)
    # Bounded back-projection, anchored to the actual current frame.
    downgraded=cv.resize(base,(width,height),interpolation=cv.INTER_AREA)
    residual=np.clip(current.astype(np.float32)-downgraded,-12,12)
    return np.clip(base+resize(residual,2,cv.INTER_LINEAR),0,255).astype(np.uint8)


class NeuralRestore:
    def __init__(self,weight):
        from spandrel import ModelLoader
        self.desc=ModelLoader(device="cuda").load_from_file(weight)
        self.desc.eval()
        if self.desc.supports_half:
            self.desc.half()

    @torch.inference_mode()
    def __call__(self,image):
        # Use explicit reflected halos on every tile to bound peak VRAM.
        step,halo,scale=160,20,self.desc.scale
        h,w=image.shape[:2]
        src=cv.copyMakeBorder(image,halo,halo,halo,halo,cv.BORDER_REFLECT_101)
        result=np.empty((h*scale,w*scale,3),np.uint8)
        dtype=next(self.desc.model.parameters()).dtype
        for y in range(0,h,step):
            for x in range(0,w,step):
                dh,dw=min(step,h-y),min(step,w-x)
                patch=src[y:y+dh+2*halo,x:x+dw+2*halo,::-1].copy()
                tensor=torch.from_numpy(patch).permute(2,0,1)[None].to(device="cuda",dtype=dtype)/255
                prediction=self.desc(tensor).float().clip(0,1)[0].permute(1,2,0).cpu().numpy()
                ys,xs=halo*scale,halo*scale
                core=prediction[ys:ys+dh*scale,xs:xs+dw*scale,::-1]
                result[y*scale:(y+dh)*scale,x*scale:(x+dw)*scale]=np.rint(core*255).astype(np.uint8)
        return result
