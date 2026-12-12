"""Local temporal diagnostics at native sample cadence. No camera IDs estimated."""
import cv2 as cv
import numpy as np

from base import OUT,CAMS,dump,grids,pts,sha

FREQ=np.arange(4,16)


def highpass(photo):
    return cv.subtract(photo,cv.blur(photo,(7,7)),dtype=cv.CV_16S)


class Recorder:
    def __init__(self,n):
        yy,xx=np.indices((162,288),np.float32)
        lattice=np.vstack([cv.perspectiveTransform(np.dstack((xx,yy)),np.linalg.inv(m))
                           for m in grids(288,162)])
        self.map=cv.convertMaps(lattice,None,cv.CV_16SC2)
        self.changes=np.empty((n-1,3,144),np.float32)
        self.last=None

    def add(self,tick,img):
        y=highpass(cv.remap(img,*self.map,cv.INTER_LINEAR))
        if self.last is not None:
            points=cv.absdiff(y,self.last).astype(np.float32)
            # Ignore the pair of outer rows near the vertical stacking seams.
            points.reshape(3,162,288)[:,[0,1,2,-1,-2,-3]]=0
            self.changes[tick-1]=cv.resize(points,(16,27),interpolation=cv.INTER_AREA).reshape(3,144)
        self.last=y

    def save(self):
        np.save(OUT/'cell-energy-local.npy',self.changes)


def spectrum(traces):
    x=np.asarray(traces,float)
    x=np.minimum(x,np.quantile(x,.95,axis=1,keepdims=True))
    x=x-np.median(x,axis=1,keepdims=True)
    z=np.fft.rfft(x,axis=1)
    energy=np.sum(abs(z[:,1:])**2,axis=1)
    peaks=z[:,FREQ*4]
    powers=abs(peaks)**2/np.maximum(energy[:,None],1.e-8)
    return powers,peaks


def signals(trace,t,lo,hi):
    sel=trace[(t>=lo)&(t<hi)]
    sel=sel[:len(sel)//120*120].reshape(-1,120,144)
    order=np.argsort(sel.mean(1),axis=1)
    ordered=np.take_along_axis(sel,order[:,None,:],axis=2)
    return np.mean(ordered[:,:,-4:],axis=2),np.median(ordered[:,:,:-4],axis=2)


def measure(trace,t,regions=((0,590),(650,1230))):
    parts=[signals(trace,t,lo,hi) for lo,hi in regions]
    cutoff=np.quantile(parts[0][0].mean(1),.75)
    result={}
    k=None
    for part,(moving,background) in zip(['development','reserved'],parts):
        ok=moving.mean(1)>=cutoff
        d={'active_windows':int(ok.sum()),'windows':len(ok)}
        if ok.any() and (k is not None or part=='development'):
            for group,signal in [('high',moving[ok]),('rest',background[ok]),('all_high',moving)]:
                power,peaks=spectrum(signal)
                if k is None:k=np.argmax(power.mean(0))
                phase=peaks[:,k]/np.maximum(abs(peaks[:,k]),1e-10)
                d[group]=dict(power_by_frequency=power.mean(0),power=power[:,k].mean(),
                              phase_concentration=abs(phase.mean()),peak=FREQ[power.mean(0).argmax()])
        result[part]=d
    return dict(selected_hz=FREQ[k] if k is not None else None,by_period=result)


def main():
    series=np.load(OUT/'cell-energy-local.npy',mmap_mode='r')
    t=pts()[1:]
    assert len(t)==len(series)
    records={name:measure(series[:,j],t) for j,name in enumerate(CAMS)}
    for name,r in records.items():
        print(name,r['selected_hz'],[(s['active_windows'],s.get('high',{}).get('peak'),
            round(s.get('high',{}).get('power',0),4),round(s.get('rest',{}).get('power',0),4))
            for s in r['by_period'].values()])
    dump('refresh.json',dict(frequencies=FREQ,views=records,physical_hz=None,
                            integrity=sha(OUT/'cell-energy-local.npy')))


if __name__=='__main__':main()
