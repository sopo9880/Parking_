"""Construct anonymous inputs and seal predictions; no comparison with the reference map."""
import argparse, sys, hashlib
from settings import SCENES, VIEWS, KINDS, offline, need, read, write, store, inputs, code_pins, private_file
import numpy as np
from scene_lm import camera, sensor, TYPES
from rows import propose


def first(paths):
    scene,agents,fixed,frames=(read(paths[k]) for k in ('scene','agents','obstacles','frames'))
    keys=frames[scene['first_frame']]['instances']
    states=read(paths['instances'])
    initial={states[t]['agent_token']:states[t] for t in keys}
    records=[]
    for key in sorted(initial):
        r=initial[key]
        if agents[key]['type'] in TYPES:
            need(agents[key]['first_instance'] in keys and r['frame_token']==scene['first_frame'],'bad first view')
            records.append((r['coords'],r['heading'],agents[key]['size']))
    for key in sorted(fixed):
        r=fixed[key]
        if r['type'] in TYPES:
            records.append((r['coords'],r['heading'],r['size']))
    centers,yaw,sz=map(np.asarray,zip(*records))
    theta=np.mod(yaw,np.pi)
    t=np.stack([np.cos(theta),np.sin(theta)],1)
    f=np.stack([-np.sin(theta),np.cos(theta)],1)
    L=sz[:,0,None]*t/2
    W=sz[:,1,None]*f/2
    return centers, np.stack([centers-L-W,centers+L-W,centers+L+W,centers-L+W],1)


def hash_rows(bundle):
    s=hashlib.sha256()
    for k,v in sorted(bundle.items()):
        a=np.ascontiguousarray(v)
        s.update(f'{k} {a.shape} {a.dtype.str}'.encode())
        s.update(a.tobytes())
    return s.hexdigest()


def predict(stage):
    from types import SimpleNamespace
    seals={}
    for i in SCENES[stage]:
        centers,q=first(inputs(i))
        seals[i]={}
        for view in VIEWS[stage]:
            H=camera(SimpleNamespace(x=centers[None]),view)
            bundle={'world':centers,'camera':H}
            samples={}
            for kind in KINDS:
                z=sensor(q,H,i,kind)
                result=propose(z)
                samples[kind]=len(z)
                bundle[kind+'_sensor']=z
                bundle.update({kind+'_'+m:v for m,v in result.items()})
            path=private_file(stage,i,view)
            if path.exists():
                with np.load(path,allow_pickle=False) as cur:
                    need(hash_rows(cur)==hash_rows(bundle),'existing predictions differ')
            else:
                np.savez(path,**bundle)
            seals[i][view]={'arrays':hash_rows(bundle),'samples':samples}
        print('sealed',i,len(centers),'objects',len(seals[i]),'streams',flush=True)
    write(store()/(stage+'-seal.json'),dict(code=code_pins(),scenes=seals))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=SCENES)
    sys.addaudithook(offline)
    predict(ap.parse_args().stage)
