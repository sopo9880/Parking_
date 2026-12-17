"""Isolated rendering. All camera/annotation knowledge stops at this module."""
from data_lm import DEV,TEST,store,read,name
import numpy as np
from corpus import TYPES,LENSES,observe

VIEWS=("N","B","C")
CHALLENGE="X"
CONDITIONS=("base","clean","sparse","half","scrambled","bias","severe","few")


def camera(raw,view):
    # Align exactly with the upstream projection; X adds a rolled, anisotropic readout.
    angle,s,k=LENSES[view if view!="X" else "B"]
    theta=np.deg2rad(angle)
    rotation=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    origin=np.nanmedian(raw.x[0],axis=0)
    change=np.eye(3)
    change[:2,:2]=rotation
    change[:2,2]=-rotation@origin
    plane=np.array([[7.,.70,0.],[0.,-7*s,0.],[0.,k/100.,1.]])
    center=np.array([[1.,0.,960.],[0.,1.,540.],[0.,0.,1.]])
    return center@readout(view)@plane@change


def readout(view):
    if view!="X":
        return np.eye(3)
    return np.array([[.82,-.36,0.],[.42,1.25,0.],[0.,0.,1.]])


def project(H,x):
    p=x@H[:2,:2].T+H[:2,2]
    return p/(x@H[2,:2]+H[2,2])[...,None]


def stream(raw,i,view):
    key=view if view in ("B","C") else ("B" if view=="X" else "N")
    t,p,c=observe(raw,i,key,evaluation=view!="A")
    if view=="X":
        p=(p-[960,540])@readout(view)[:2,:2].T+[960,540]
        ix=np.lexsort((p[:,1],p[:,0],t))
        t,p,c=t[ix],np.round(p[ix],4),c[ix]
    return t,p,c


def first_view(i,raw):
    """No post-start direction: render initial outlines, including moving objects."""
    def open_file(field):
        return read(store()/"annotations"/name(i,field))
    a=open_file("agents")
    b=open_file("obstacles")
    agents=sorted(r for r in a if a[r]["type"] in TYPES)
    fixed=sorted(r for r in b if b[r]["type"] in TYPES)
    first=open_file("scene")["first_frame"]
    obj=open_file("instances")
    rows=[]
    for index,key in enumerate(agents):
        if np.isfinite(raw.x[0,index,0]):
            state=obj[a[key]["first_instance"]]
            if state["frame_token"]!=first or not np.array_equal(state["coords"],raw.x[0,index]):
                raise ValueError("not start")
            rows.append((state["coords"],state["heading"],a[key]["size"]))
    del obj
    for key in fixed:
        rows.append((b[key]["coords"],b[key]["heading"],b[key]["size"]))
    if len(rows)!=np.isfinite(raw.x[0,:,0]).sum():
        raise ValueError("inconsistent source count")
    centers,yaw,size=(np.asarray(v,dtype=float) for v in zip(*rows))
    phi=np.mod(yaw,np.pi)
    a=np.column_stack((np.cos(phi),np.sin(phi)))
    b=np.column_stack((-np.sin(phi),np.cos(phi)))
    length=size[:,0,None]*a/2
    width=size[:,1,None]*b/2
    return np.stack([centers-length-width,centers+length-width,
                     centers+length+width,centers-length+width],axis=1)


def sensor(quads,H,i,kind="base"):
    if kind not in CONDITIONS:
        raise ValueError("unknown corruption")
    n=len(quads)
    gen=np.random.default_rng(110303+i)
    q=project(H,quads)
    iid=gen.random(n)
    swap=gen.random(n)
    noise=gen.normal(size=q.shape)
    size=gen.normal(size=(n,1,2))
    coin=gen.random(n)
    d=gen.normal(size=(n,2))
    order=gen.permutation(n)
    center=q.mean(axis=1,keepdims=True)
    keep=iid<.45
    if kind=="clean":
        return np.round(q[order],5)
    if kind=="few":
        keep=np.argsort(iid)[:5]
    elif kind=="sparse":
        keep=iid<.12
    elif kind=="half":
        keep&=center[:,0,0]<np.median(center[:,0,0])
    high=kind=="severe"
    q=center+(q-center)*np.exp(size*(.15 if high else .06))*(1.2 if kind=="bias" else 1.)
    q+=noise*(1.8 if high else .6)
    q[:,0]+=d*(coin<.05)[:,None]*5
    bad=swap<(.25 if high else .08)
    q[bad]=np.roll(q[bad],1,axis=1)
    if kind=="scrambled":
        from metric import displace
        q=displace(q[keep])
        return np.round(q[np.random.default_rng(331).permutation(len(q))],5)
    arr=q[keep]
    return np.round(arr[np.random.default_rng(331).permutation(len(arr))],5)
