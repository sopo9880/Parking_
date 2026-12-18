"""Cross-sample changes indicate image repetition, not proof that a camera is up or down."""
import numpy as np,cv2
METHODS='BDRS';ARMS='LEJQ'
def source(i,arm):
    if arm not in ARMS or not 0<=i<12:raise ValueError('script')
    return 3 if arm in 'EJ' and 4<=i<=8 else i
def repr_frame(pic):
    gray=cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray,(64,48),interpolation=cv2.INTER_AREA).astype(float)
def change(a,b,lo,hi):
    diff=hi-lo;res=diff-np.median(diff);blocks=np.abs(res).reshape(6,8,8,8).mean(axis=(1,3))
    return {'B':float(not np.array_equal(a,b)),'D':float(np.abs(diff).mean()),'R':float(np.quantile(blocks,.9))}
def stream(frames,arm):
    out={m:[None] for m in METHODS};last=small=None;last_source=None
    for i in range(12):
        j=source(i,arm);pic=frames[j]
        if arm in 'JQ':
            ok,b=cv2.imencode('.jpg',pic,[cv2.IMWRITE_JPEG_QUALITY,(62,82,94,73)[i%4]]);assert ok
            pic=cv2.imdecode(b,cv2.IMREAD_COLOR)
        cur=repr_frame(pic)
        if last is not None:
            d=change(last,pic,small,cur);d['S']=float(j!=last_source)
            for m in METHODS:out[m].append(d[m])
        last,small,last_source=pic,cur,j
    return out
def alarms(scores,t):
    return [i>=2 and scores[i-1]<=t and scores[i]<=t for i in range(len(scores))]
def fit(records,m):
    allvals=sorted({-1.,0.,*(v for z in records for a in ARMS for v in z[a][m][1:])})
    best=None
    for t in allvals:
        neg=sum(sum(alarms(z[a][m],t)) for z in records for a in 'LQ');n=len(records)*24
        if neg/n>.01:continue
        pos=sum(sum(alarms(z[a][m],t)[5:9]) for z in records for a in 'EJ')
        key=(pos,-t)
        if best is None or key>best[0]:best=(key,t,neg,pos)
    return dict(threshold=best[1],normal_alarms=best[2],stale_alarms=best[3])
