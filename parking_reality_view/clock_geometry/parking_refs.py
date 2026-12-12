"""Evaluation-only CNR-EXT release reader. Access two hash-pinned public CSV resources."""
from collections import defaultdict
from csv import DictReader
from hashlib import sha256
from io import BytesIO
from urllib.request import urlopen, Request
import tarfile

import numpy as np
from align import one_to_one
from base import OUT, sha

FOLDER=OUT/'public-cnr'
URL='https://github.com/fabiocarrara/deep-parking/releases/download/archive/'
FILES={
    'cnr.csv':('CNRPark+EXT.csv',18132695,
           '26416454cb8b184006431d0c149d31beabb8ef65d8eb2212cf4a39914a470dc8'),
    'tail':('CNR-EXT_FULL_IMAGE_1000x750.tar',2000000,
           '538ad31640bd3ad7086ea20a60011f9f8ce41de527a3d671354777a85aa3acdf')}


def download():
    FOLDER.mkdir(exist_ok=True)
    for base,(name,n,h) in FILES.items():
        dest=FOLDER/base
        if not dest.exists():
            request=Request(URL+name)
            if base=='tail':
                request.add_header('Range','bytes=1102364544-1104364543')
            with urlopen(request,timeout=90) as stream:
                if base=='tail' and (stream.status!=206 or
                    stream.headers['Content-Range']!='bytes 1102364544-1104364543/1104364544'):
                    raise OSError('Full archive should not be fetched')
                raw=stream.read(n+1)
            if len(raw)!=n or sha256(raw).hexdigest()!=h:
                raise ValueError('Public reference changed')
            dest.write_bytes(raw)
        if sha(dest)!=h:
            raise ValueError('Incorrect annotation release')


def load():
    for name,(_,_,h) in FILES.items():
        if sha(FOLDER/name)!=h:raise ValueError('Bad reference checksum')
    block=(FOLDER/'tail').read_bytes()
    start=block.index(b'camera6.csv\0')
    boxes={}
    with tarfile.open(fileobj=BytesIO(block[start:]),mode='r:') as archive:
        for item in archive:
            if not item.name.endswith('.csv'):continue
            c=int(item.name[6])
            rows=DictReader(archive.extractfile(item).read().decode().splitlines())
            boxes[c]={}
            for r in rows:
                k=int(r['SlotId'])
                xywh=np.array([float(r[v]) for v in 'XYWH'])/[2592,1944,2592,1944]
                if k in boxes[c]:raise ValueError('Duplicate patch')
                boxes[c][k]=xywh
    labels=defaultdict(dict)
    with (FOLDER/'cnr.csv').open(encoding='utf8') as f:
        for entry in DictReader(f):
            if entry['camera'] in ('A','B'):continue
            c=int(entry['camera'])
            t=(c,entry['datetime'][:10],int(entry['hour'])*60+int(entry['minute']))
            k=int(entry['slot_id'])
            if k in labels[t] or k not in boxes[c]:raise ValueError('Duplicate or unmatched label')
            labels[t][k]=int(entry['occupancy'])
    if not all(set(row)==set(boxes[c]) for (c,_,_),row in labels.items()):
        raise ValueError('Not all slot labels available')
    return boxes,dict(labels)


def match(anchors, patches):
    # These are patch centers, NOT the bottom-center ground contacts used in align.py.
    a=np.asarray(anchors).reshape(-1,4)
    centers=(a[:,:2]+a[:,2:])/2
    regions=np.array(list(patches.values()))
    relative=(centers[:,None]-regions[None,:,:2])/regions[None,:,2:]
    eligible=((relative>=0)&(relative<=1)).all(axis=2)
    distance=np.linalg.norm(relative-.5,axis=2)
    i,j=one_to_one(np.where(eligible, min(eligible.shape)+1-distance, 0))
    single=(eligible.sum(axis=1)[i]==1)&(eligible.sum(axis=0)[j]==1)
    keys=np.array(list(patches))
    paired=dict(zip(i.tolist(),keys[j].tolist()))
    strict={x:paired[x] for x in i[single].tolist()}
    return paired,strict,dict(proposals=len(a),patches=len(patches),matches=len(i),
        strict=len(strict),unassigned=len(a)-len(i),missed=len(patches)-len(j),
        no_patch=int((eligible.sum(axis=1)==0).sum()),ambiguous_candidates=int((eligible.sum(axis=1)>1).sum()),
        contested_patches=int((eligible.sum(axis=0)>1).sum()),
        normalized_median=float(np.median(distance[i,j])) if len(i) else None)
