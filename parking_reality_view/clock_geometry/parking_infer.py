"""Camera-free setup from full-frame detection time series. No CNR metadata or targets."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from base import OUT, dump, read, sha
from align import one_to_one
from parking_detect import FEATURES

VIEWS = range(1, 10)
SEED = 20261212
N_SHUFFLE = 1999
OUTFILE = 'parking-inference-local.json'


def box_iou(x, y):
    p = np.maximum(x[..., :2], y[..., :2])
    q = np.minimum(x[..., 2:4], y[..., 2:4])
    overlap = np.maximum(q-p, 0).prod(axis=-1)
    area = lambda b: np.prod(b[..., 2:4] - b[..., :2], axis=-1)
    return overlap / np.maximum(area(x)+area(y)-overlap, 1.e-10)


def graph(boxes):
    """All pairs with IoU >= 0.5, sparse. Overlap implies center distance <= max diagonal."""
    mid = (boxes[:, :2]+boxes[:, 2:4])/2
    radii = np.linalg.norm(boxes[:, 2:4]-boxes[:, :2],axis=1)/2
    tree = cKDTree(mid)
    result = []
    for start in range(0, len(mid), 160):
        block = slice(start, start+160)
        # If IoU is >= 1/2 each side length ratio is at most 2.
        # The sum of circumscribed radii is therefore <= 3 times the first radius.
        neighborhoods = tree.query_ball_point(mid[block],3*radii[block]+1e-9)
        rows = np.repeat(np.arange(start, start+len(neighborhoods)),list(map(len,neighborhoods)))
        cols = np.concatenate(neighborhoods).astype(int)
        ok = (rows <= cols)
        rows,cols = rows[ok],cols[ok]
        m = box_iou(boxes[rows],boxes[cols]) >= .50
        result.append(np.stack((rows[m],cols[m])))
    i,j = np.hstack(result)
    n = len(mid)
    z = csr_matrix((np.ones(len(i),np.int32),(i,j)),shape=(n,n))
    return z.maximum(z.T)


def locations(frames):
    """Medoids supported on multiple days. Camera indices and labels never score an anchor."""
    if not frames or not sum(len(x['boxes']) for x in frames):
        return np.empty((0,4))
    boxes = np.array([b[:4] for x in frames for b in x['boxes']])
    times = np.repeat(np.arange(len(frames)),[len(x['boxes']) for x in frames])
    dates = np.unique([x['day'] for x in frames],return_inverse=True)[1][times]
    linked = graph(boxes)
    available = np.ones(len(boxes),bool)
    candidates = np.ones(len(boxes),bool)
    anchors = []
    while np.any(available & candidates):
        # Sparse totals are upper bounds. Resolve the ranking exactly counting unique frames.
        high = linked @ available.astype(np.int32)
        ranked = np.argsort(-high,kind='stable')
        maximum = 0
        chosen = None
        for i in ranked:
            if high[i] <= maximum:break
            if not (available[i] and candidates[i]):continue
            rows = linked.indices[linked.indptr[i]:linked.indptr[i+1]]
            rows = rows[available[rows]]
            if len(np.unique(dates[rows]))<3:
                candidates[i]=False
                continue
            n = len(np.unique(times[rows]))
            if n>maximum:
                chosen=(i,rows)
                maximum=n
        if chosen is None:break
        i,rows = chosen
        anchors.append(boxes[i])
        available[rows]=False
    return np.asarray(anchors).reshape(-1,4)


def observe(boxes, anchors):
    if not len(boxes) or not len(anchors):return []
    overlaps=box_iou(anchors[:,None,:],np.asarray(boxes)[None,:,:4])
    i,j=one_to_one((overlaps>=.50)*(min(overlaps.shape)+1+overlaps))
    return np.stack((i,j),axis=1).tolist()


def key_frame(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r['day'],r['minute']//30].append(r)
    return {t:min(group,key=lambda r:(abs(r['minute']%30-15),r['minute'])) for t,group in groups.items()}


def timings(frames, days, n):
    mask=np.zeros((len(days),48),bool)
    states=np.zeros((*mask.shape,n))
    ref=key_frame(frames)
    for j,d in enumerate(days):
        for k in range(48):
            if (d,k) not in ref:continue
            mask[j,k]=True
            for loc,_ in ref[d,k]['hits']:
                states[j,k,loc]=1
    return states,mask


def residual(states, valid):
    if not states.shape[2]:return states
    time_of_day=states.sum(axis=0)/np.maximum(valid.sum(axis=0)[:,None],1)
    delta=(states-time_of_day[None])*valid[...,None]
    centered=delta-delta.mean(axis=2,keepdims=True)
    size=np.sqrt(np.sum(centered**2,axis=(0,1)))
    return centered/np.maximum(size,1.e-12)


def matrix(a,b):
    return np.einsum('dti,dtj->ij',a,b,optimize=True)


def mutual(s):
    if not s.size:return np.zeros_like(s,dtype=bool)
    best0=s==s.max(axis=0,keepdims=True)
    best1=s==s.max(axis=1,keepdims=True)
    return (s>0)&best0&best1&(best0.sum(axis=0,keepdims=True)==1)&(best1.sum(axis=1,keepdims=True)==1)


def max_statistic(a,b,pa,pb):
    # Shuffling each camera's dates once per replication preserves within-camera dependencies.
    # The same date permutation is reused for all pairs involving that camera.
    if a.shape[2]==0 or b.shape[2]==0:return np.zeros(len(pa))
    scores=np.einsum('dti,etj->deij',a,b,optimize=True)
    result=np.empty(len(pa))
    for start in range(0,len(pa),48):
        sl=slice(start,start+48)
        result[sl]=scores[pa[sl],pb[sl]].sum(axis=1).max(axis=(1,2))
    return result


def compare(training,days):
    spans=[slice(None),slice(0,7),slice(7,None)]
    tensors={c:[residual(x[s],m[s]) for s in spans] for c,(x,m) in training.items()}
    rand=np.random.default_rng(SEED)
    perms={c:rand.random((N_SHUFFLE,len(days))).argsort(axis=1) for c in VIEWS}
    family=np.zeros(N_SHUFFLE)
    trials={}
    for a,b in combinations(VIEWS,2):
        v,w=tensors[a],tensors[b]
        test=[matrix(x,y) for x,y in zip(v,w)]
        mask=list(map(mutual,test))
        family=np.maximum(family,max_statistic(v[0],w[0],perms[a],perms[b]))
        trials[(a,b)]=(test[0],mask[0],np.logical_and.reduce(mask))
    links=[]
    for (a,b),(score,weak,consistent) in trials.items():
        for i,j in zip(*np.where(weak)):
            s=float(score[i,j])
            p=(1+np.count_nonzero(family>=s-1e-12))/(1+N_SHUFFLE)
            links.append(dict(a=[a,int(i)],b=[b,int(j)],similarity=s,adjusted_p=p,
                           replicated=bool(consistent[i,j]),guarded=bool(consistent[i,j] and p<=.05)))
    return links,np.quantile(family,[0,.5,.95,1])


def run():
    start=perf_counter()
    meta=read('parking-detector.json')
    if meta['sha_cache']!=sha(OUT/FEATURES):raise ValueError('Detector cache changed')
    records=read(FEATURES)
    dates=sorted(set(r['day'] for r in records))
    days=dates[:15]
    assert len(dates)==23
    cams={};series={};times={}
    for c in VIEWS:
        t=perf_counter()
        source=[r for r in records if r['cam']==c]
        anchors=locations([r for r in source if r['day'] in days])
        rows=[dict(day=r['day'],minute=r['minute'],n=len(r['boxes']),hits=observe(r['boxes'],anchors))
              for r in source]
        train=[r for r in rows if r['day'] in days]
        series[c]=timings(train,days,len(anchors))
        cams[str(c)]=dict(centers=anchors,frames=rows)
        times[str(c)]=perf_counter()-t
        print(c,len(anchors),len(train),len(rows)-len(train),round(times[str(c)],2),flush=True)
    t=perf_counter()
    links,null=compare(series,days)
    dump(OUTFILE, dict(fit_days=days,test_days=dates[15:],cameras=cams,links=links))
    guard=sum(r['guarded'] for r in links)
    stable=sum(r['replicated'] for r in links)
    sealed=dict(output=sha(OUT/OUTFILE),detector=meta['sha_cache'],code={n:sha(Path(__file__).with_name(n))
        for n in ['parking_detect.py','parking_infer.py','align.py']},seed=SEED,permutations=N_SHUFFLE,
        days=[len(days),len(dates)-len(days)],locations=[len(c['centers']) for c in cams.values()],
        raw=len(links),replicated=stable,guarded=guard,null_max_quantiles=null,elapsed_s=perf_counter()-start,
        association_s=perf_counter()-t,anchor_s=times)
    dump('parking-seal.json',sealed)
    print('sealed',len(links),stable,guard,null,round(perf_counter()-start,2))


if __name__=='__main__':
    run()
