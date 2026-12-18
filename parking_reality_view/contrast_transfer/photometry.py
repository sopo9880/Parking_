import numpy as np,cv2
def gamma(im):
 lut=np.rint(255*np.power(np.arange(256,dtype=float)/255,.6)).clip(0,255).astype(np.uint8);return cv2.LUT(im,lut)
def brightness(im):return float(np.median(cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(64,48),interpolation=cv2.INTER_AREA)))
def arms(im):
 lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB);c=lab.copy();c[:,:,0]=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(lab[:,:,0]);return dict(O=im,R=cv2.cvtColor(lab,cv2.COLOR_LAB2BGR),C=cv2.cvtColor(c,cv2.COLOR_LAB2BGR),G=gamma(im))
def bands(vals):
 q=sorted(range(len(vals)),key=lambda i:(vals[i],i));n=len(q);return {i:('low' if j<n//4 else 'high' if j>=3*n//4 else 'mid') for j,i in enumerate(q)}

