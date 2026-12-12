"""Known, separate geometry and input-clock controls. Anonymous observations without ID hints."""
from time import perf_counter

import numpy as np

from align import train,project,valid,HEIGHT,EMPTY,payload
from validation import temporal
from base import dump

H=np.array([[.76,.067,.10],[-.045,.91,.06],[.12,-.03,1.]])


def build(seed,mode,delay):
    """Mildly curved paths on a plane, plus missed detections and independent points."""
    rng=np.random.default_rng(seed)
    t=np.arange(360.)
    def population():
        phase=rng.uniform(-1,1,(1,6,2))+t[:,None,None]/rng.uniform(30,90,(1,6,2))
        uv=1-np.abs(phase%2-1)
        z=uv*[.77,.40]+[.10,.082]
        if mode=='line':z[:,:,1]=.08+.32*z[:,:,0]
        return z
    a=population()
    b=population() if mode=='unrelated' else a.copy()
    b=project(b.reshape(-1,2),H).reshape(a.shape)
    def seq(data):
        obs=[]
        for x in data:
            y=x[rng.random(len(x))>.18]
            y=y+rng.normal(0,.003 if mode!='line' else .00025,y.shape)
            if mode!='line' and rng.random()<.55:y=np.vstack((y,rng.random((1,2))*[1,HEIGHT]))
            obs.append(y[np.argsort(y[:,0])])
        return obs
    left=seq(a);right=seq(b)
    if delay>0:right=[EMPTY]*delay+right[:-delay]
    if delay<0:right=right[-delay:]+[EMPTY]*(-delay)
    return left,right


def run():
    start=perf_counter()
    result={}
    yy,xx=np.mgrid[.09:.48:14j,.11:.87:24j]
    points=np.c_[xx.ravel(),yy.ravel()]
    for group in ('shared','line','unrelated'):
        rows=[]
        for k in range(12):
            lag=[-3,-1,0,2,3,1][k%6]
            a,b=build(k+41220,group,lag)
            model=train(a[:170],b[:170],2,range(-4,5))
            val=temporal(a[190:],b[190:],2,model)
            err=None
            if valid(model['H']):
                err=np.quantile(np.linalg.norm(project(points,H)-project(points,model['H']),axis=1),.95)
            rows.append(dict(input_lag=lag,selected=model['lag'],selected_correct=lag==model['lag'],
                 qualified_development=model['ok'],p95_grid=err,support=val['matched_frames'],
                 significant_only=val['p']<=.05))
        result[group]=rows
        e=[r['p95_grid'] for r in rows if r['p95_grid'] is not None]
        print(group,'lag',sum(r['selected_correct'] for r in rows),'pass dev',
              sum(r['qualified_development'] for r in rows),'error',np.median(e) if e else None,flush=True)
    dump('synthetic.json',dict(trials=result,duration_s=perf_counter()-start))


if __name__=='__main__':run()
