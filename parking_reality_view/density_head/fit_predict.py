"""Training labels may be opened only on TRAIN cameras. Inference uses sole RGB frame."""
from shared import *
from density_math import R,C,values,valid,prior,fit,pred
from data import cv2,np,save
import torch,torchvision
from torchvision.models import resnet18
from torch.nn import functional as F
from time import perf_counter
import bridge as extra
INIT=Path(os.environ.get('DS_INIT',Path.home()/'.cache/torch/hub/checkpoints/resnet18-f37072fd.pth'))
HASH='f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
@torch.inference_mode()
def main():
    torch.manual_seed(0);torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;cv2.setNumThreads(1)
    net=resnet18(weights=None);net.load_state_dict(torch.load(fixed(INIT,HASH),map_location='cpu',weights_only=True));net=net.eval().cuda()
    mean=torch.tensor([.485,.456,.406],device='cuda').view(1,3,1,1);std=torch.tensor([.229,.224,.225],device='cuda').view(1,3,1,1)
    def features(im):
        rgb=cv2.cvtColor(cv2.resize(im,(1024,576),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
        x=(torch.from_numpy(rgb).cuda().permute(2,0,1)[None].float()/255-mean)/std
        x=net.maxpool(net.relu(net.bn1(net.conv1(x))));x=net.layer2(net.layer1(x));y=net.layer3(x)
        stack=[op(t,(R,C)) for op in (F.adaptive_avg_pool2d,F.adaptive_max_pool2d) for t in (x,y)]
        v=torch.cat(stack,dim=1)[0].permute(1,2,0).cpu().numpy();assert v.shape==(R,C,768);return v
    rows,br,groups=split()
    # Existing public image metadata is decoded only up to its list of images; no evaluation car or bay annotation enters predictions.
    handles=[r for g in extra.SETS for r in extra.picture_list(g)];assert len(handles)==len(br)
    fh=fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb')
    def picture(r):
        pixel,i,key,kind=r
        if kind:
            ck,p,im=extra.read(handles[i]);assert (ck,p)==(br[i]['sha'],pixel)
        else:
            im,=fetch(fh,rows[i]);assert rows[i]['pixel']==pixel
        return im
    X=[];Y=[];total=np.zeros((R,C));count=np.zeros((R,C),int);ledger={}
    for g in TRAIN:
        records=groups[g];label,h=data_for(g,records,'cars');used=no_label=empty=0;cc=yc=0
        for r in records:
            tag=r[2]
            if tag not in label:no_label+=1;continue
            im=picture(r);zone,items=label[tag];mask=valid(im.shape[:2],zone);counts,_=values(boxes_xyxy(items),im.shape[:2])
            if not mask.any():empty+=1;continue
            vector=features(im);X.append(vector[mask]);Y.append(counts[mask]);count+=mask;total+=mask*counts;used+=1;cc+=int(mask.sum());yc+=int(counts[mask].sum())
        ledger[g]=dict(selected=len(records),used=used,no_label=no_label,no_full_cell=empty,full_cells=cc,vehicles=yc,annotation_sha=h);print('train',g,used,cc,flush=True)
    x=np.concatenate(X);y=np.concatenate(Y);assert len(x)==int(count.sum());A=fit(x[:,:384],y);M=fit(x,y);P=prior(total,count)
    STORE.mkdir(parents=True,exist_ok=True);weights=STORE/'parameters.npz'
    if not weights.exists():np.savez(weights,**{k+str(j):a for k,f in [('A',A),('M',M)] for j,a in enumerate(f)},P=P)
    with np.load(weights) as a:
        for k,f in [('A',A),('M',M)]:
            for j,z in enumerate(f):assert np.allclose(a[k+str(j)],z,rtol=1e-11,atol=1e-12)
        assert np.array_equal(a['P'],P)
    lock=dict(ledger=ledger,parameters=sha(weights.read_bytes()),initial=HASH,torch=str(torch.__version__),vision=torchvision.__version__,gpu=torch.cuda.get_device_name())
    put(STORE/'train.json',canonical(lock))
    for g in EVAL:
        for j,r in enumerate(groups[g]):
            im=picture(r);feat=features(im);out={'A':pred(feat[:,:,:384],A),'M':pred(feat,M),'P':P}
            save(pp(g,j),dict(pixel=r[0],shape=im.shape[:2],out={k:a.tolist() for k,a in out.items()}))
        print('predicted',g,len(groups[g]),flush=True)
    fh.close();sign=dict(predictions=seal(groups),train=sha((STORE/'train.json').read_bytes()),code={f:sha((HERE/f).read_bytes()) for f in ('PROTOCOL_ko.md','shared.py','fit_predict.py','density_math.py')})
    put(STORE/'seal.json',canonical(sign));print('SEALED',sign['predictions'],flush=True)
if __name__=='__main__':main()
