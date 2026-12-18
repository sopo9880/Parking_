from pathlib import Path
import sys,os,json
from collections import Counter
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'density_head'))
from shared import split,LAB,SRC,RAW,fixed,fetch,data_for,canonical,sha,put
import bridge as extra
import numpy as np,cv2,torch
from torchvision.models import resnet18
from torch.nn import functional as F
from math_bay import R,C,X,Y,grid,zone_mask,label,target,norm,heat,peaks,matches,metrics,fit
STORE=Path(os.environ.get('BLH01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingBayHeatmap20261218'));OUT=ROOT/'reports/bay-heatmap'
TR=('ufpr05','cam2','cam4','cam6','cam8');DEV='cam1';EV=('cam3','cam5','cam7','cam9','ufpr04','pucpr')
INIT=Path.home()/'.cache/torch/hub/checkpoints/resnet18-f37072fd.pth';HASH='f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
def chosen():
    rows,br,gs=split();return rows,br,{g:gs[g][:8 if g in TR else 16] for g in (*TR,DEV,*EV)}
def hdr(g):return STORE/(g+'.json')
def old_boxes(r):
    pixel,i,_,kind=r;d=json.loads(((LAB/'bridge/records'/f'{i:04d}.json') if kind else (LAB/'public'/f'{i:04d}-0.json')).read_bytes())
    assert d['pixel']==pixel and d['index']==i
    return np.asarray(d['result']['boxes'] if kind else d['out']['boxes']['H'],float).reshape(-1,4)
def seal():
    return sha(b''.join(hdr(g).read_bytes() for g in EV))
@torch.inference_mode()
def main():
    cv2.setNumThreads(1);torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;torch.manual_seed(0)
    net=resnet18(weights=None);net.load_state_dict(torch.load(fixed(INIT,HASH),map_location='cpu',weights_only=True));net=net.cuda().eval()
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None];sd=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    def feat(im):
        rgb=cv2.cvtColor(cv2.resize(im,(1024,576),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
        z=(torch.from_numpy(rgb).cuda().permute(2,0,1)[None].float()/255-mean)/sd
        l1=net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(z)))));l2=net.layer2(l1);l3=net.layer3(l2)
        return torch.cat([F.interpolate(v,(R,C),mode='bilinear',align_corners=False) for v in (l1,l2,l3)],1)[0].permute(1,2,0).cpu().numpy()
    rows,br,gs=chosen();handles=[r for g in extra.SETS for r in extra.picture_list(g)]
    fh=fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb')
    def picture(r):
        pixel,i,_,kind=r
        if kind:
            ck,q,im=extra.read(handles[i]);assert (ck,q)==(br[i]['sha'],pixel)
        else:
            im,=fetch(fh,rows[i]);assert pixel==rows[i]['pixel']
        return im
    xs=[];ys=[];prior=[];ledger={};rng=np.random.default_rng(271)
    for g in TR:
        rs=gs[g];labs,digest=data_for(g,rs,'spots');cnt=0;maps=[]
        for r in rs:
            if r[2] not in labs:continue
            im=picture(r);sp=labs[r[2]];truth=label(sp,im.shape[:2]);valid=zone_mask(np.stack([X,Y],-1).reshape(-1,2),sp[0],im.shape[:2]).reshape(R,C)
            if not len(truth):continue
            d=target(truth);maps.append(d);cnt+=1
            for flip in (False,True):
                v=(valid[:,::-1] if flip else valid).ravel();t=(d[:,::-1] if flip else d).ravel();z=feat(im[:,::-1].copy() if flip else im).reshape(R*C,-1)
                a,b=[np.flatnonzero(v & s) for s in (t>=.2,t<.2)];assert len(a) and len(b);n=min(512,len(a),len(b))
                ii=np.concatenate([rng.choice(arr,n,False) for arr in (a,b)])
                xs.append(z[ii].astype(float));ys.append(t[ii])
        assert cnt>0,g;prior.append(np.mean(maps,axis=0));ledger[g]=[cnt,digest];print('train layouts',g,cnt,flush=True)
    mu,st,b,yi=fit(xs,ys);del xs,ys;P=norm(np.mean(prior,0));STORE.mkdir(parents=True,exist_ok=True)
    w=STORE/'parameters.npz'
    if not w.exists():np.savez(w,mu=mu,st=st,b=b,yi=yi,P=P)
    with np.load(w) as old:
        for k,v in [('mu',mu),('st',st),('b',b),('yi',yi),('P',P)]:assert np.allclose(old[k],v,rtol=1e-8,atol=1e-8)
    def maps(g):
        preds=[];pts=[];shape=None
        for r in gs[g]:
            im=picture(r);sh=im.shape[:2];assert shape is None or shape==sh;shape=sh
            ft=feat(im);v=ft@(b/st)+(yi-mu@(b/st));preds.append(v)
            box=old_boxes(r);pts.extend(grid((box[:,:2]+box[:,2:])/2,shape))
        h=norm(heat(pts));m=norm(np.mean(preds,axis=0));return shape,dict(S=P,H=h,M=m,MH=(m+h)/2)
    def get_dev(g):
        l,d=data_for(g,gs[g],'spots');key=next(r[2] for r in gs[g] if r[2] in l);return l[key],d
    sh,d=maps(DEV);dev,devhash=get_dev(DEV);truth=label(dev,sh);choose={}
    for k,h in d.items():
        opts=[]
        for u in (.15,.25,.4,.55):
            for rad in (2,3,4):
                a=peaks(h,u,rad);a=a[zone_mask(a,dev[0],sh)];n=len(matches(a,truth));opts.append((metrics(n,len(a),len(truth))[2],u,rad))
        _,cut,rad=max(opts);choose[k]=[cut,rad]
    lock=dict(train=ledger,dev=devhash,choice=choose,parameters=sha(w.read_bytes()),initial=HASH)
    put(STORE/'fit.json',canonical(lock))
    for g in EV:
        sh,dd=maps(g);out={k:peaks(z,*choose[k]).astype(int).tolist() for k,z in dd.items()}
        put(hdr(g),canonical(dict(images=[r[0] for r in gs[g]],shape=sh,out=out)))
        print('inference sealed',g,flush=True)
    fh.close();put(STORE/'seal.json',canonical(dict(fit=sha((STORE/'fit.json').read_bytes()),prediction=seal(),initial=HASH,code={f:sha((HERE/f).read_bytes()) for f in ('predict.py','math_bay.py','PROTOCOL_ko.md')})))
if __name__=='__main__':main()

