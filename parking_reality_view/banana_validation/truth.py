from core import *
from surface import model,normals
from depth_compare import load_v2
import zipfile,time

def synthetic(seed,case):
    rng=np.random.default_rng(seed)
    def active(key):return case==key or case=='combined'
    K=np.array([[360.,0,238],[0,354,128],[0,0,1]])
    a=rng.uniform(.31,.53)
    up=np.array([0,-np.cos(a),-np.sin(a)])
    R=rays(K)
    incidence=-R@up
    truth=1/np.maximum(incidence,.05)
    if active('ripple'):
        for _ in range(6):
            truth=(1+.028*np.sin(R[...,0]*truth*3)*np.cos(truth*1.5))/np.maximum(incidence,.05)
    points=R*truth[...,None]
    n=unit(np.cross(np.gradient(points,axis=1),np.gradient(points,axis=0)))
    fit=(incidence>.18)&(xx<355)
    test=(incidence>.18)&(xx>=355)
    occluded=((abs(xx-153)<15)&(yy<212))|((xx>211)&(xx<322)&(yy>120)&(yy<198))
    z=truth.copy()
    if active('occlusion'):
        fit &= ~occluded
        z[occluded]=1.18
        n[occluded]=[0,0,1]
    if active('inverse_bias'):
        z=1/(rng.uniform(.7,1.5)/z+rng.uniform(.04,.17))
    if active('depth_bias'):z+=.45
    z*=1+rng.normal(0,.002,z.shape)
    if active('normals'):
        n=unit(n+rng.normal(0,.06,n.shape)+rng.normal(0,.04,3))
    if active('lighting'):
        glare=(xx+yy>310)&(xx+yy<395)
        z[glare]*=1.24
        n[glare]=unit(n[glare]+[.2,.2,-.2])
    if active('resolution'):
        def low(x):return cv.resize(cv.resize(x,(96,54),interpolation=cv.INTER_AREA),(480,270))
        z=low(z)
        n=unit(low(n))
    k=K.copy()
    if active('intrinsic'):
        k[0,0]*=1.12
        k[1,1]*=1.12
        k[:2,2]+=[22,-12]
    prior=unit(up+np.array([.03,0,.06])) if active('tilt') else up
    results,_=variants(z,n,k,fit,prior)
    ref=points[test]@basis(up)
    uv=np.stack((xx[test],yy[test]),axis=1)
    metrics={}
    for key,(d,u,_) in results.items():
        error=np.linalg.norm(ground(uv,k,u)-ref,axis=1)
        metrics[key]=dict(p95_H=np.nanquantile(error,.95),valid=np.isfinite(error).mean(),tilt_deg=deg(up,u))
    return metrics

def indoor():
    net=model()
    sys.path.append(str(root/'ParkingRealityView77/venv/Lib/site-packages'))
    infer,info,_=load_v2('cuda')
    result=[]
    with zipfile.ZipFile(root/'PRVredwood.zip') as data:
        K=np.array(json.loads(data.read('camera_primesense.json'))['intrinsic_matrix']).reshape(3,3).T
        K=np.diag([.75,.5625,1])@K
        for i in range(5):
            def read(name,method):
                im=cv.imdecode(np.frombuffer(data.read(name),np.uint8),-1)
                return cv.resize(im,(480,270),interpolation=method)
            im=read(f'color/{i:05}.jpg',cv.INTER_AREA)
            depth=read(f'depth/{i:05}.png',cv.INTER_NEAREST)/1000.
            near=infer(cv.cvtColor(im,cv.COLOR_BGR2RGB))
            z=np.median(near)/np.maximum(near,.1*np.median(near))
            n=normals(net,im,K)
            g=gradients(n,K)
            c,_=shift(z,g)
            b,_=shift(1/z,-g)
            result.append({key:depth_error(d,depth,depth>0) for key,d in zip(methods,[z,z+c,(z+c)/np.median(z+c),1/(1/z+b)])})
    return result

if __name__=='__main__':
    start=time.perf_counter()
    results={}
    for case in ['clean','depth_bias','inverse_bias','normals','intrinsic','tilt','occlusion','resolution','lighting','ripple','combined']:
        group=[synthetic(seed,case) for seed in range(120,125)]
        results[case]={m:{k:np.mean([s[m][k] for s in group]) for k in group[0][m]} for m in methods}
        print(case,[round(x['p95_H'],4) for x in results[case].values()],flush=True)
    save('synthetic.json',results)
    public=indoor()
    save('indoor.json',public)
    print({k:np.mean([v[k]['abs_rel'] for v in public]) for k in public[0]},time.perf_counter()-start)
