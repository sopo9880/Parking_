from field import *
sys.path.insert(0,str(root/'PRVXFeat'))
sys.path.append(str(root/'ParkingRealityView77/venv/Lib/site-packages'))
from modules.xfeat import XFeat

def describe(name):
    bg=cv.imread(str(source/f'{name}-background.png'))
    rec=np.load(source/f'{name}-dev1.npz')
    label=rec['labels']
    clean=rec['valid']&(bg.max(2)>0)
    floor=cv.erode((clean&(label==1)).astype('uint8'),np.ones((9,9),np.uint8))>0
    fixed=cv.erode((clean&np.isin(label,[2,3])).astype('uint8'),np.ones((9,9),np.uint8))>0
    count,_,stats,_=cv.connectedComponentsWithStats((clean&(label==3)).astype('uint8'))
    cols=sum(w*h>100 and h>w for x,y,w,h,n in stats[1:] if n>100)
    lines=families(line_groups(name)['floor'])
    vp=None
    if len(lines):
        L=unit(np.cross(np.c_[lines[:,0],np.ones(len(lines))],np.c_[lines[:,1],np.ones(len(lines))]))
        L/=np.linalg.norm(L[:,:2],axis=1,keepdims=True)
        vanishing=np.linalg.lstsq(L[:,:2],-L[:,2],rcond=None)[0]
        vp=float(np.median(abs(L@np.r_[vanishing,1])))
    return dict(rgb=cv.cvtColor(bg,cv.COLOR_BGR2RGB),floor=floor,fixed=fixed,columns=int(cols),
        vp_px=vp,trails=load(source/(name+'.json'))['trails'])

def pair(a,b,model):
    src,dst=model.match_xfeat(a['rgb'],b['rgb'],min_cossim=.82)
    def mask(d,p,key):
        x,y=p.astype(int).T
        return d[key][y,x]
    result=dict(matches=len(src),floor_vp_residual_px=[a['vp_px'],b['vp_px']],column_components=[a['columns'],b['columns']])
    for key in ['floor','fixed']:
        keep=mask(a,src,key)&mask(b,dst,key)
        result[key]=int(keep.sum())
        if key=='floor' and keep.sum()>=12:
            p,q=src[keep],dst[keep]
            test=np.arange(len(p))%3==0
            H,m=cv.findHomography(p[~test],q[~test],cv.RANSAC,3)
            if H is not None:
                result['inliers']=int(m.sum())
                result['heldout_p95_px']=np.quantile(np.linalg.norm(cv.perspectiveTransform(p[test,None],H)[:,0]-q[test],axis=1),.95)
    # Diagnostic only: potential directed handoffs, no route used to fit a transform.
    for side,(x,y) in enumerate([(a,b),(b,a)]):
        arrivals=[]
        for s in x['trails']:
            if len(s)<3:continue
            def border(v):return min(v[1],480-v[1],v[2],270-v[2])<48
            if border(s[-1]):
                arrivals.append(sum(0<=t[0][0]-s[-1][0]<=10 and border(t[0]) for t in y['trails'] if len(t)>=3))
        result['forward' if side==0 else 'reverse']=dict(ends=len(arrivals),possible=sum(arrivals),competing=sum(i>1 for i in arrivals))
    result.update(physical_transform=None,vehicle_identity=None)
    return result

if __name__=='__main__':
    model=XFeat()
    data={name:describe(name) for name in views}
    results={a+'-'+b:pair(data[a],data[b],model) for a,b in itertools.combinations(views,2)}
    print(results)
    save('match.json',results)
