import cv2,numpy as np
def gamma(im):
    lut=np.rint(255*np.power(np.arange(256,dtype=np.float64)/255,.6)).clip(0,255).astype(np.uint8);return cv2.LUT(im,lut)
def weight(smoothed):return np.clip((110-smoothed.astype(np.float32))/80,0,1)
def conditions(im):
    l,a,b=cv2.split(cv2.cvtColor(im,cv2.COLOR_BGR2LAB));c=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(l);w=weight(cv2.GaussianBlur(l,(9,9),0));s=np.rint(w*c+(1-w)*l).clip(0,255).astype(np.uint8)
    def bgr(light):return cv2.cvtColor(cv2.merge((light,a,b)),cv2.COLOR_LAB2BGR)
    grey=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(64,48),interpolation=cv2.INTER_AREA);return {'O':im,'G':gamma(im),'C':bgr(c),'S':bgr(s)},bool(np.median(grey)<75)

