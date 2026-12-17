"""SR01-N. Controlled no-replacement challenges, downstream of X. No new labels."""
from collections import Counter
from time import perf_counter
import numpy as np

from common import CNR,LAB,image,sample,sha,require,read,save,code,sig,chain
from network import Extractor,initialize
from predict import get_features
from fit import load_head
from associate import match,overlap,rects
from exchange import DIR,decision,camera_pair,lock

N=12
KINDS=('same','dim','bright','shade','shift')


def vary(frame,mode):
    require(mode in KINDS and frame.dtype==np.uint8,'condition')
    x=frame.copy()
    w=x.shape[1]
    if mode=='shift':
        x[:,2:]=frame[:,:-2]
        x[:,:2]=frame[:,:1]
    elif mode=='shade':
        x[:,w//3:2*w//3]//=2
    elif mode in ('dim','bright'):
        scale=7 if mode=='dim' else 13
        x=((x.astype(np.uint16)*scale+5)//10).clip(0,255).astype(np.uint8)
    return x


def amounts(a,b,cut):
    r=decision(a,b,cut)
    links=match(overlap(rects(b['boxes']),rects(a['boxes'])),cut['B'])
    out=Counter(n=1,linked=len(links),before=len(a['boxes']),after=len(b['boxes']),
                different=int(a['boxes']!=b['boxes']))
    for k,rows in r['swap'].items():
        out[k]=len(rows)
        out[k+'_frames']=int(len(rows)>0)
    require(out['X']<=out['T1']<=len(links) and out['C2']<=len(links),'agreement')
    for way in ('in','out'):
        for arm in ('B','T','X'):
            out[arm+'_'+way]=len(r[way][arm])
        require(out['X_'+way]==out['B_'+way]+out['X'],'unwindowed arithmetic')
    return out


def main():
    initialize()
    start=perf_counter()
    roster=read(DIR/'roster-private.json')
    require(lock(roster)==read(DIR/'seal.json') and
            read(DIR/'summary.json')['proof']==sha(DIR/'seal.json'),'X proof')
    cut=read(LAB/'calibration.json')['cut']
    net,head=Extractor(),load_head('T')
    totals={k:Counter() for k in KINDS}
    cams={}
    logs=[]
    for cam in CNR:
        rows=sorted((r for r in roster['frames'].values() if r['cam']==cam),
                    key=lambda r:(r['day'],r['sec'],r['uid']))
        cams[cam]={k:Counter() for k in KINDS}
        for row in sample(rows,N):
            frame=image(row)[1]
            before=get_features(net,frame)
            for kind in KINDS:
                adjusted=vary(frame,kind)
                now=get_features(net,adjusted)
                result=camera_pair(head,before,now,cut)
                counts=amounts(*result,cut)
                logs.append(dict(before=row['pixel'],after=sig(adjusted),condition=kind,
                                 decisions=result,counters=counts))
                totals[kind].update(counts)
                cams[cam][kind].update(counts)
        print(cam,round(perf_counter()-start,2),flush=True)
    require(len(logs)==len(KINDS)*N*len(CNR),'panel count')
    digest=save(DIR/'challenge-private.json',logs)
    same=totals['same']
    valid=not (same['different'] or same['X'] or same['C2'])
    report=dict(code=code(('nuisance.py','NULL_ko.md')),parent=sha(DIR/'summary.json'),
                inputs=chain(row['before'] for row in logs if row['condition']=='same'),
                outputs=digest,total=totals,cameras=cams,control=valid)
    save(DIR/'challenge.json',report,True)
    print('control',valid,totals,flush=True)
    require(valid,'identical image failed')


if __name__=='__main__':
    main()
