"""Independent synthetic overlays and activity rhythms. No images required for review."""
from time import perf_counter
import numpy as np
import cv2 as cv

from base import CAMS,OUT,pts,read,dump
from clock import HALF,peaks,features,stats
from refresh import measure


def synthetic_clock(rng,offset,mode,t):
    basis=rng.normal(size=(38,62))*12+85
    xx=np.arange(62)[None,None,:]
    image=np.repeat(basis[None],len(t),axis=0)
    image+=rng.normal(size=image.shape)*1.5
    image+=12*np.sin(t[:,None,None]*2*np.pi*.37)
    image+=30*((xx+16*np.sin(.314*t[:,None,None]))%62<3)
    if mode in ('signal','jitter'):
        signatures=[]
        for digit in range(10):
            sig=np.zeros((38,62),np.uint8)
            cv.putText(sig,str(digit),(35,23),cv.FONT_HERSHEY_SIMPLEX,.44,135,1,cv.LINE_AA)
            signatures.append(sig)
        # Each second has one onset and a single draw of latency.
        jitter=rng.normal(0,.04 if mode=='jitter' else 0,int(t[-1])+3)
        starts=np.arange(len(jitter))+offset+jitter
        code=np.searchsorted(starts,t,side='right')-1
        image+=np.array(signatures)[code%10]
    if mode=='pulse':
        image+=(t%1<.08)[:,None,None]*33
        image+=(t%1<.08)[:,None,None]*(xx%4<1)*15
    return np.clip(image,0,255).astype('uint8')


def overlays():
    out={}
    t=np.arange(3600)/30
    for mode in ['signal','jitter','pulse','no_clock']:
        good=[];e=[]
        for i,offset in enumerate(np.arange(8)/8+.017):
            search=synthetic_clock(np.random.default_rng(581+i),offset,mode,t[::3])
            hold=synthetic_clock(np.random.default_rng(1081+i),offset,mode,t)
            candidates=peaks(search)
            results=[]
            for x,y in candidates:
                crop=hold[:,y-HALF-4:y+HALF+5,x-HALF-4:x+HALF+5]
                a=stats(np.stack([features(f)[4:-4,4:-4] for f in crop]),t,30)
                results.append(a)
            rep=[r for r in results if r['cyclic']]
            good.append(bool(rep))
            if rep and mode in ['signal','jitter']:
                e.append(abs((rep[0]['phase_s']-offset+.5)%1-.5)*1000)
        out[mode]=dict(n=len(good),hits=sum(good),median_phase_error_ms=np.median(e) if e else None,
                       max_phase_error_ms=max(e) if e else None)
    return out


def rhythm():
    r={}
    t=np.arange(30*160)/30
    for hz in (0,10,15):
        rng=np.random.default_rng(8401)
        trace=np.abs(rng.normal(1,.2,(len(t),144)))
        if hz:
            tick=np.arange(len(t))%(30//hz)==0
            trace[tick,:4]+=5*rng.uniform(.6,1.4,(tick.sum(),4))
        r[str(hz)]=measure(trace,t,regions=((0,80),(80,160)))
    return r


def check_prefix():
    orig=np.load(OUT/'prefix-local.npy',mmap_mode='r')
    raw=np.load(OUT/'clock-patches-local.npy',mmap_mode='r')
    plans=read('clock-rois-local.json')['views']
    errors=[]
    for j,c in enumerate(CAMS):
        for k,point in enumerate(plans[c]):
            x,y=point['center']
            tile=orig[j,:,y-9:y+10,x-9:x+10]
            signal=np.stack([features(a)[4:-4,4:-4] for a in tile])
            errors.append(abs(signal-raw[:3*len(tile):3,4*j+k]))
    e=np.array(errors)
    return dict(checks=int(e.size),max_error=e.max(),mean_error=e.mean(),different_pixels=int((e!=0).sum()))


if __name__=='__main__':
    start=perf_counter()
    a=overlays()
    b=rhythm()
    c=check_prefix()
    print(a,c)
    for k,v in b.items():
        print(k,v['selected_hz'],v['by_period']['reserved']['high']['peak'],
              round(v['by_period']['reserved']['high']['power'],3))
    dump('control.json',dict(overlay=a,rhythm=b,alignment=c,elapsed_s=perf_counter()-start))
