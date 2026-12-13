"""Observation generator for the DLP controlled comparison, not an estimator."""
from itertools import product
import numpy as np

SIZE = np.array([864., 486.])
W, H = SIZE
LENS = W / (2*np.tan(np.deg2rad(78/2)))
FLOOR = np.array([70.,40.,0.])
SIGNS = np.array(list(product((-1,1),(-1,1),(0,1))),dtype=float)
MODES = ('ideal', 'noisy', 'bottom', 'visible_center', 'disjoint')


def projection(index, camera):
    # A virtual rig, independent of the identities and coordinates in the scene.
    theta = np.deg2rad(index*137.508 + camera*120.)
    pos = FLOOR + np.array([18*np.cos(theta),18*np.sin(theta),7.])
    forward = (FLOOR-pos)/np.linalg.norm(FLOOR-pos)
    right = np.cross(forward,[0,0,1.])
    right /= np.linalg.norm(right)
    down = np.cross(forward,right)
    rt = np.vstack([right,down,forward])
    k = np.array([[LENS,0,W/2],[0,LENS,H/2],[0,0,1.]])
    return k @ np.column_stack([rt,-rt@pos])


def image(p, xyz):
    q = xyz @ p[:,:3].T+p[:,3]
    return q[...,:2]/q[...,2:], q[...,2]


def corners(body):
    # [x,y,heading_rad,length,width]. All heights are assumptions for this control.
    offsets = SIGNS[None,:,:2] * body[:,None,3:5]/2
    c,s = np.cos(body[:,2:3]), np.sin(body[:,2:3])
    x,y = offsets[:,:,0],offsets[:,:,1]
    return np.stack((body[:,0:1]+x*c-y*s,body[:,1:2]+x*s+y*c,
                     np.broadcast_to(1.6*SIGNS[:,2], x.shape)),axis=-1)


def observe(p, body):
    foot, z = image(p,np.column_stack([body[:,:2], np.zeros(len(body))]))
    keep = np.flatnonzero((z>=5)&(z<=38)&(foot>=0).all(1)&(foot<SIZE).all(1))
    if not len(keep):
        return keep, foot[keep], np.array([],bool), foot[keep]
    verts,depth = image(p,corners(body[keep]))
    if (depth <= 0).any():
        raise ValueError('Body corner behind viewer')
    lo = np.clip(verts.min(1),0,SIZE)
    hi = np.clip(verts.max(1),0,SIZE)
    span = hi-lo
    area = np.prod(span,axis=1)
    low = np.maximum(lo[:,None],lo[None,:])
    high = np.minimum(hi[:,None],hi[None,:])
    overlap = np.prod(np.maximum(high-low,0),axis=-1)
    nearer = z[keep][None,:] < z[keep][:,None]
    # Max single nearer rectangle intersection over own area, not true visibility.
    visible = (overlap*nearer).max(1) < area*.5
    bottom = np.column_stack([(lo[:,0]+hi[:,0])/2, hi[:,1]])
    return keep, foot[keep], visible, bottom


def sample(index, body, rng, modes=MODES):
    """Return anonymized x,y and row references kept only for the evaluator."""
    cameras=[projection(index,i) for i in range(3)]
    views=[observe(p,body) for p in cameras]
    eligible=np.zeros((3,len(body)),bool)
    for c,(ids, *_) in enumerate(views):
        eligible[c,ids]=True
    owner=np.where(eligible,rng.random(eligible.shape),-1).argmax(0)
    x={mode:[] for mode in modes}
    refs={mode:[] for mode in modes}
    for c,(ids,foot,visible,bottom) in enumerate(views):
        noisy=foot+rng.normal(0,2,foot.shape)
        good=(rng.random(len(ids))>=.15)&(noisy>=0).all(1)&(noisy<SIZE).all(1)
        for mode in modes:
            if mode == 'ideal':
                pts,mask = foot,np.ones(len(ids),bool)
            elif mode == 'noisy':
                pts,mask = noisy,good
            elif mode == 'bottom':
                pts,mask = bottom,visible
            elif mode == 'visible_center':
                pts,mask = foot,visible
            elif mode == 'disjoint':
                pts,mask = foot,owner[ids]==c
            else:
                raise ValueError(mode)
            ind = rng.permutation(np.flatnonzero(mask))
            x[mode].append(np.round(pts[ind],5).tolist())
            refs[mode].append(ids[ind].tolist())
    return x, refs
