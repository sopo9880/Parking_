"""Create a standalone, private-only time strip. Never emits or uploads an image."""
import base64
import json
from time import perf_counter

import cv2 as cv
import numpy as np

from record import prepare, read, write, digest, program, LAB, HERE
from site_run import PART, STAMP, CODE, SPLIT, inputs, base
from anchors import assignment
from frozen import NAMES, LOCAL

OUTPUT=LAB/'evidence-private.html'
TIMES=(-8,-6,-4,-2,0,2,4,6,8)


def uri(im):
    ok,b=cv.imencode('.jpg',im,[cv.IMWRITE_JPEG_QUALITY,90])
    if not ok:raise ValueError('Cannot encode local observation')
    return 'data:image/jpeg;base64,'+base64.b64encode(b).decode()


def window(roi):
    """Same local context in every thumbnail. No invented inpainting."""
    x,y,u,v=roi
    w,h=216,122
    cx=(x+u)*.5*w
    cy=(y+v)*.5*h
    side=min(h,int(np.ceil(max((u-x)*w,(v-y)*h,16)*1.6)))
    a=int(np.clip(round(cx-side/2),0,w-side))
    b=int(np.clip(round(cy-side/2),0,h-side))
    return a,b,side


def snippets(anchor,i,c,t,lookup,gray,pre):
    a,b,s=window(anchor)
    out=[]
    for d in TIMES:
        tick=t+d
        if tick<SPLIT or tick>12300:
            out.append(None)
            continue
        j=lookup[tick]
        pic=gray[j,int(c)-1,b:b+s,a:a+s]
        assert pic.shape==(s,s)
        out.append(dict(delta=d,hit=i in pre[tick][c],img=uri(pic)))
    assert not out[4]['hit']
    return out


def run():
    begin=perf_counter()
    prepare()
    if OUTPUT.exists():raise FileExistsError('Existing private page')
    stamp=read(STAMP)
    assert digest(PART)==stamp['sealed'] and stamp['code']==program(*CODE)
    original=read(PART)
    positions=original['positions']
    rows={r['tick']:r for r in original['rows'] if r['tick'] is not None and r['tick']>=SPLIT}
    assert len(rows)==94
    stream=inputs()
    gray=np.load(base.CACHE/'gray.npy',mmap_mode='r')
    assert gray.shape==(len(stream),3,122,216)
    where={r['t']:i for i,r in enumerate(stream)}
    needed={k+d for k in rows for d in TIMES if SPLIT<=k+d<=12300}
    pre={}
    for t in needed:
        z=assignment(positions,stream[where[t]]['by_camera_xyxy'])
        pre[t]={c:{i for i,_ in vals} for c,vals in z.items()}
    caps=[cv.VideoCapture(str(LOCAL/'ParkingHumanValidation'/'media'/(n+'.mp4'))) for n in NAMES]
    frame_count=0
    delta=[]
    data=[]
    try:
        if not all(c.isOpened() and c.get(cv.CAP_PROP_FPS)==2 and c.get(cv.CAP_PROP_FRAME_COUNT)==2461
                   for c in caps):raise ValueError('Missing archived local panels')
        for frame in range(2461):
            if not all(c.grab() for c in caps):raise ValueError('Missing local frame')
            t=frame*5
            if t not in rows:continue
            r=rows[t]
            panels=[]
            for n,cap in enumerate(caps):
                c=str(n+1)
                assert r['main'][c]==stream[where[t]]['by_camera_xyxy'][c]
                ok,p=cap.retrieve()
                if not ok or p.shape!=(486,864,3):raise ValueError('Different panel dimensions')
                g=cv.cvtColor(cv.resize(p,(216,122),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
                delta.append(float(cv.absdiff(g,gray[where[t],n]).mean()))
                extra=[]
                for i,j in r['local'][c]['more']:
                    seq=snippets(positions[c][i],i,c,t,where,gray,pre)
                    extra.append(dict(box=r['auxiliary'][c][j],samples=seq))
                panels.append(dict(img=uri(p),direct=r['main'][c],extra=extra))
                frame_count+=1
            data.append(dict(s=t//10,panels=panels))
    finally:
        for c in caps:c.release()
    assert (len(data),frame_count)==(94,282) and max(delta)<3
    spots=[item for r in data for p in r['panels'] for item in p['extra']]
    full=[b['samples'] for b in spots if all(b['samples'])]
    both=sum(any(d['hit'] for d in q[:4]) and any(d['hit'] for d in q[5:]) for q in full)
    prev=read(LAB/'site-check.json')['neighboring']['per_condition']['additional']
    assert (len(spots),len(full),both)==(prev['all'],prev['complete'],prev['both'])
    content=json.dumps(data,separators=(',',':'),allow_nan=False)
    assert '<' not in content
    template=(HERE/'local.html').read_text('utf8')
    assert template.count('@@SAMPLES@@')==1
    OUTPUT.write_bytes(template.replace('@@SAMPLES@@',content).encode('utf-8'))
    result=dict(primary=stamp['sealed'],rows=len(data),checked=frame_count,
        maximum_mean_gray_error=max(delta),average_gray_error=float(np.mean(delta)),
        suggestions=len(spots),complete=len(full),past_and_future=both,
        thumbnail_count=sum(x is not None for r in spots for x in r['samples']),
        local_bytes=OUTPUT.stat().st_size,seconds=perf_counter()-begin)
    write(LAB/'playback.json',result)
    print(result)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    run()
