"""Rolling blackout experiment. Decision code never receives the target's hidden detections."""
from argparse import ArgumentParser
from itertools import permutations
import json
from pathlib import Path
import time

import numpy as np
from transfer import CAMERAS, ROWS, COLS, ROOT, N, Transfer, normalize, mass_maps, dump, checksum

GAPS=(1,3,5,10)
TICKS=np.arange(6622,12300,2)
TICKS=TICKS[TICKS%5!=0]
POLICIES=['A','B','C','D','E']
WINDOW=np.array([(x,y) for y in range(ROWS-3+1) for x in range(COLS-6+1)])
DX,DY=np.indices((ROWS,COLS))[::-1].reshape(2,-1)
X,Y=WINDOW.T[:, :, None]
WINDOWS=((DX>=X)&(DX<X+6)&(DY>=Y)&(DY<Y+3)).astype(float)


def pair(previous,current):
    """Reciprocal center proposals in the same class. Outputs refer to current rows."""
    if not len(previous) or not len(current):
        return np.full(len(current),-1,int)
    a,b=centers(previous),centers(current)
    dist=np.linalg.norm(a[:,None]-b,axis=-1)
    dist[previous[:,None,5]!=current[:,5]]=np.inf
    p=dist.argmin(0)
    j=np.arange(len(b))
    return np.where((dist.argmin(1)[p]==j)&np.isfinite(dist[p,j]),p,-1)


def centers(box):
    return (box[:,:2]+box[:,2:4])/2


def motion(boxes,t,camera,strict=False):
    a,b=[np.asarray(boxes[tick][camera],float).reshape(-1,6) for tick in (t-10,t)]
    link=pair(a,b)
    pick=np.flatnonzero(link>=0)
    d=centers(b)[pick]-centers(a)[link[pick]]
    width=b[pick,2]-b[pick,0]
    length=np.linalg.norm(d,axis=-1)
    keep=(length>=.1*width)&(length<=width)&(width>0)
    if strict and len(pick):
        mid=np.asarray(boxes[t-4][camera],float).reshape(-1,6)
        if len(mid)==0:return np.empty((0,2))
        m=pair(mid,b)[pick]
        keep&=(m>=0)&(pair(a,mid)[m]==link[pick])
        dm=centers(mid)[m]-centers(a)[link[pick]]
        progress=(dm*d).sum(-1)/np.maximum(length**2,1.e-7)
        keep&=(progress>=.2)&(progress<=.9)&(np.linalg.norm(dm-progress[:,None]*d,axis=1)<=.3*length)
    return (centers(b)[pick[keep]]/[864,486]).clip(0,1-1.e-8)


def bins(xy):
    ij=(xy*[COLS,ROWS]).astype(int)
    return ij[:,1]*COLS+ij[:,0]


def hist(xy):
    return np.bincount(bins(xy),minlength=N).astype(float)


def rectangle(score,frequent):
    """Select contiguous 10 percent; tie-break without any future frame."""
    d2=((WINDOW+[3,1.5]-[COLS/2,ROWS/2])**2).sum(1)
    order=np.lexsort((d2,-(WINDOWS@frequent)))
    sums=np.atleast_2d(score)@WINDOWS.T
    return order[np.argmax(sums[:,order],axis=1)]


def predict(train,val,prefix_centers,last):
    """train/val are the two cameras' fit maps and the source's query maps.
    prefix_centers ends at 590s. last contains only pre-blackout center histograms.
    """
    x,y=train[:,0],train[:,1]
    a,s=mass_maps(x)
    b,_=mass_maps(y)
    v,w=mass_maps(val)
    centers_five=prefix_centers
    freq=centers_five.sum(0)
    prior=rectangle(freq,freq)[0]
    r={'A':np.full(len(v),prior)}
    model=Transfer.fit(a,b,s)
    model_d=Transfer.fit(a[1::2],normalize(centers_five[::5]),s[1::2])
    for k,fit in [('C',model),('D',model_d)]:
        if fit is None:
            r[k]=r['A']
        else:
            proposal=rectangle(fit.predict(v,w)['transfer'],freq)
            r[k]=np.where(v.sum(1)>0,proposal,prior)
    predictions={}
    for gap,histories in last.items():
        r['B']=rectangle(histories,freq)
        r['E']=np.where(histories.sum(1)>0,r['B'],r['D'])
        predictions[gap]=np.stack([r[k] for k in POLICIES],axis=1)
    return predictions,dict(history_frames=len(centers_five),fit_C=model.training_pairs if model else 0,
                            fit_D=model_d.training_pairs if model_d else 0)


def build(boxes):
    data=np.load(ROOT/'local-only.npz')
    fit,query=data['raw_fit'],data['raw_val']
    assert len(query)==1160 and len(fit)==1180
    indices=TICKS//5-1301
    assert (indices>=0).all() and (TICKS-(indices+1301)*5>0).all()
    def counts(times,c):
        return np.array([hist(motion(boxes,int(t),c)) for t in times])
    stored={'ticks':TICKS}
    fits={}
    for j,name in enumerate(CAMERAS):
        early=counts(range(10,5901,2),j)
        last={gap:counts(TICKS-gap*10,j) for gap in GAPS}
        for gap in GAPS:
            stored[f'{name}__seen_{gap}']=last[gap].sum(1)>0
        for i,src in enumerate(CAMERAS):
            if i==j:continue
            key=src+'__'+name
            windows,fits[key]=predict(fit[:,[i,j]],query[indices,i],early,last)
            for gap,p in windows.items():stored[f'{key}__{gap}']=p.astype('uint8')
    path=ROOT/'windows-local.npz'
    np.savez_compressed(path,**stored)
    dump('windows-seal.json',dict(fits=fits,sha256=checksum(path),n=len(TICKS)))
    return path


def reduction(values,prior,blocks):
    """Smallest remaining gain when one non-empty minute is left out."""
    ix=np.unique(blocks)
    if len(ix)<2:return None
    return min(float((values-prior)[blocks!=b].mean()) for b in ix)


def score(windows,seen,truth):
    ix=np.repeat(np.arange(len(truth)),list(map(len,truth)))
    if not len(ix):return dict(n=0)
    targets=bins(np.concatenate(truth))
    found=WINDOWS[windows[ix],targets[:,None]]
    active,inv=np.unique(ix,return_inverse=True)
    blocks=(TICKS[ix]-6620)//600
    any_found=np.zeros((len(active),len(POLICIES)))
    np.maximum.at(any_found,inv,found)
    unseen=~seen[ix]
    stat=dict(n=len(ix),frames=len(active),empty=len(TICKS)-len(active),blocks=len(np.unique(blocks)),
              no_motion_before=int(unseen.sum()),policies={})
    for j,k in enumerate(POLICIES):
        v=found[:,j]
        stat['policies'][k]=dict(hits=int(v.sum()),rate=v.mean(),
            frame_misses=int((any_found[:,j]==0).sum()),cold_hits=int(v[unseen].sum()),
            cold_rate=v[unseen].mean() if unseen.any() else None,
            min_over_A=reduction(v,found[:,0],blocks),min_over_B=reduction(v,found[:,1],blocks))
    return stat


def qualify(record,k):
    for gap in GAPS:
        for group in ['all','strict']:
            entry=record[str(gap)][group]
            if not entry['n']:return False
            p=entry['policies']
            if p[k]['rate']<=max(p['A']['rate'],p['B']['rate']):return False
            if group=='all' and min(p[k]['min_over_A'] or 0,p[k]['min_over_B'] or 0)<=0:return False
    return True


def evaluate(path,boxes):
    seal=json.loads((ROOT/'windows-seal.json').read_bytes())
    assert checksum(path)==seal['sha256']
    data=np.load(path)
    result={}
    for j,target in enumerate(CAMERAS):
        labels={k:[motion(boxes,int(t),j,strict) for t in TICKS] for k,strict in [('all',False),('strict',True)]}
        for i,src in enumerate(CAMERAS):
            if i==j:continue
            key=src+'__'+target
            rows={}
            for gap in GAPS:
                rows[str(gap)]={k:score(data[f'{key}__{gap}'],data[f'{target}__seen_{gap}'],v)
                                for k,v in labels.items()}
            rows['passes']={k:qualify(rows,k) for k in ['C','D']}
            result[key]=rows
    return result


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('archive',type=Path)
    arg=parser.parse_args()
    start=time.perf_counter()
    with (arg.archive/'detections.jsonl').open() as f:boxes=dict(map(json.loads,f))
    p=build(boxes)
    dur=time.perf_counter()-start
    results=evaluate(p,boxes)
    dump('windows.json',dict(n_queries=len(TICKS),fit_and_predict_s=dur,score_s=time.perf_counter()-start-dur,
                             directions=results))
    for k,row in results.items():
        print(k,row['passes'])
        for group in ['all','strict']:
            a=row['1'][group]
            print(group,a['n'],[a['policies'][m]['hits'] for m in POLICIES],
                  [row[str(gap)][group]['policies']['B']['hits'] for gap in GAPS])
