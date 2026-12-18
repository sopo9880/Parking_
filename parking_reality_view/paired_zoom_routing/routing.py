import cv2,numpy as np
def texture(gray):
    q=cv2.resize(gray,(320,180),interpolation=cv2.INTER_AREA).astype(np.float32)
    return abs(cv2.Sobel(q,cv2.CV_32F,1,0,ksize=3,borderType=cv2.BORDER_REFLECT_101))+abs(cv2.Sobel(q,cv2.CV_32F,0,1,ksize=3,borderType=cv2.BORDER_REFLECT_101))
def route(a,b):
    d=texture(b)-texture(a);f=np.maximum(d,0)-.5*np.maximum(-d,0);s=[]
    for y in (0,90):
        for x in (0,160):
            z=f[y:y+88,x:x+160].reshape(11,8,20,8).mean((1,3)).ravel();s.append(float(np.mean(np.sort(z)[-5:])))
    return int(np.argmax(s)),s

