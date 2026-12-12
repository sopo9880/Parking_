"""Log depth operators adapted from PlayBanana3 maps.js (see LICENSE-PlayBanana3.txt)."""
import sys
from types import SimpleNamespace
import numpy as np
import cv2 as cv
import torch
from background import root

def model():
    folder=root/'PRVDSINE'
    sys.path.insert(0,str(folder))
    import geffnet
    from models.dsine.v02 import DSINE_v02
    args=SimpleNamespace(NNET_encoder_B=5,NNET_decoder_NF=2048,NNET_decoder_BN=False,
        NNET_decoder_down=8,NNET_learned_upsampling=True,NRN_prop_ps=5,NRN_num_iter_train=5,
        NRN_num_iter_test=5,NRN_ray_relu=True,NNET_output_dim=3,NNET_feature_dim=64,NNET_hidden_dim=64)
    original=geffnet.create_model
    try:
        geffnet.create_model=lambda name,**kw: original(name,**{**kw,'pretrained':False})
        net=DSINE_v02(args)
    finally:
        geffnet.create_model=original
    net.load_state_dict(torch.load(folder/'dsine.pt',map_location='cpu',weights_only=True)['model'])
    return net.eval().cuda()

@torch.inference_mode()
def normals(net,bgr,K):
    rgb=cv.cvtColor(bgr,cv.COLOR_BGR2RGB)
    a=torch.tensor(rgb,device='cuda').float()/255
    a=torch.nn.functional.pad(a.permute(2,0,1)[None],(0,0,9,9))
    k=torch.tensor(K,device='cuda',dtype=torch.float32)[None]
    k[:,1,2]+=9
    a=(a-a.new_tensor([.485,.456,.406])[None,:,None,None])/a.new_tensor([.229,.224,.225])[None,:,None,None]
    return net(a,intrins=k,mode='test')[-1][0,:,9:-9].permute(1,2,0).cpu().numpy()

def rays(K):
    y,x=np.indices((270,480))
    return np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(K).T

def gradients(n,K):
    denom=(n*rays(K)).sum(-1)
    valid=np.abs(denom)>.04
    g=-n[:,:,:2]/np.where(valid,denom,1)[...,None]/np.diag(K)[:2]
    return np.where(valid[...,None],g,np.nan)

def shift(z,g):
    values=[]
    for axis in [0,1]:
        depth=z if axis==0 else z.T
        grad=g[...,axis] if axis==0 else g[...,axis].T
        diff=np.diff(np.log(depth),axis=1)
        expected=(grad[:,1:]+grad[:,:-1])/2
        def windows(a):
            return np.lib.stride_tricks.sliding_window_view(a,16,axis=1)[2:-2:3,2::3]
        good=np.all(abs(windows(diff))<.06,axis=-1)
        e=windows(expected).sum(-1)
        good &= abs(e)>.05
        a=depth[2:-2:3,2:-16:3][good]
        b=depth[2:-2:3,18::3][good]
        ratio=np.exp(e[good])
        values.extend((b-ratio*a)/(ratio-1))
    if len(values)<300:
        return 0,dict(n=len(values),accepted=False)
    lo,c,hi=np.quantile(values,[.25,.5,.75])
    ok=bool(c+z.min()>.01)
    return c if ok else 0,dict(n=len(values),quartiles=[lo,c,hi],accepted=ok)

def poisson(z,g):
    base=torch.tensor(np.log(z),device='cuda',dtype=torch.float32)
    rhs=.0175*base
    weight=torch.full_like(base,.0175)
    edges=[]
    for axis in [0,1]:
        dim=1-axis
        grad=torch.tensor(g[...,axis],device='cuda',dtype=torch.float32)
        step=(grad+grad.roll(-1,dim))/2
        delta=base.roll(-1,dim)-base
        active=((delta-step).abs()<.06)&(delta.abs()<1.2)
        active.select(dim,-1).fill_(False)
        flux=torch.where(active,step,0.)
        rhs+=flux.roll(1,dim)-flux
        weight+=active.float()+active.roll(1,dim).float()
        edges.append(active)
    current=base
    for _ in range(140):
        total=rhs.clone()
        for dim,active in zip([1,0],edges):
            total+=current.roll(-1,dim)*active+(current*active).roll(1,dim)
        current=total/weight
    return current.exp().cpu().numpy(),[a.cpu().numpy() for a in edges]

def fit(front,back,mask):
    x,y=np.log(back[mask]),np.log(front[mask])
    s,o=np.polyfit(x,y,1) if len(x)>50 and np.std(x)>1e-6 else (1,0)
    if not .3<s<3:
        s,o=1,float(np.mean(y-x)) if len(x) else 0
    return np.exp(s*np.log(back)+o),[s,o]

if __name__=='__main__':
    print(normals(model(),np.zeros((270,480,3),np.uint8),np.eye(3)).shape)
