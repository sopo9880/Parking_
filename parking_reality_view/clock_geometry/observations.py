"""Read the same public box releases used by the previous study. Never expose IDs to fitting."""
import sys
from pathlib import Path
import numpy as np

from base import PUBLIC
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'temporal_overlap'))
import datasets
import identity

assert datasets.PUBLIC.resolve()==PUBLIC.resolve()


def scenes():
    yield 'wildtrack',datasets.wildtrack(),190,210
    for name,data in datasets.synthehicle():
        yield name,data,180,198


def sorted_view(view):
    data=np.array(view,float).reshape(-1,3)
    # A consistent permutation by position, never by label or annotation order.
    return data[np.lexsort((data[:,1],data[:,0]))]


def anonymous(frames):
    per_camera=[]
    for j in range(len(frames[0])):
        per_camera.append([sorted_view(frame[j])[:,:2].copy()*[1.,9/16] for frame in frames])
    return per_camera


def ids_for_evaluation(frames):
    out=[]
    for j in range(len(frames[0])):
        ids=[sorted_view(frame[j])[:,2].astype(int) for frame in frames]
        if any(len(x)!=len(set(x)) for x in ids):raise ValueError('Non-unique ID in a single camera image')
        out.append(ids)
    return out


def activity(seq):
    return np.array([datasets.encode(p/[1.,9/16]).sum(0) for p in seq])


def correspondence(p,q,a,b):
    if not len(p) or not len(q) or a is None or b is None:
        return np.zeros((len(p),len(q)),bool)
    x=datasets.encode(p/[1.,9/16])
    y=datasets.encode(q/[1.,9/16])
    return identity.mutual((x@a)@y.T,(y@b)@x.T)
