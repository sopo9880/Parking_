"""Read a public two-stage detector at fixed scales, independently of the prior detections."""
from time import perf_counter as now
from supply import np,vm,encode,WEIGHT,WEIGHT_SHA,fixed
import torch
from torchvision import ops
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.transform import resize_boxes
from torchvision.models.detection.roi_heads import paste_masks_in_image

# COCO class numbers differ from the YOLO indexes. The order is fixed.
CATEGORIES=(3,4,6,8)
LOCAL=(2,3,5,7)
LABELS=('car','motorcycle','bus','truck')
SIDE={'N':960,'T':1536}
SETTINGS=dict(box_score_thresh=.25,box_nms_thresh=.60,box_detections_per_img=100)


def to_input(frame):
    return torch.from_numpy(frame[:,:,::-1].copy()).to('cuda',dtype=torch.float32).permute(2,0,1)/255.


def sync_time():
    torch.cuda.synchronize()
    return now()


def parts(mask_prob,boxes,hw):
    out=[]
    for j in range(0,len(boxes),5):
        z=paste_masks_in_image(mask_prob[j:j+5],boxes[j:j+5],hw)
        out.extend(vm.pack(r) for r in (z[:,0]>=.5).cpu().numpy())
    return out


def latent_masks(net,f,size,b,c,hw):
    """Use independent ROI crops, no concatenation across native and supplied boxes."""
    result=[]
    head=net.roi_heads
    for j in range(0,len(b),32):
        box=b[j:j+32]
        labels=c[j:j+32]
        x=head.mask_roi_pool(f,[box],[size])
        logits=head.mask_predictor(head.mask_head(x))
        prob=logits[torch.arange(len(labels),device=b.device),labels].sigmoid()[:,None]
        result.extend(parts(prob,resize_boxes(box,size,hw),hw))
    return result


def tensor_boxes(p):
    rows=p['SN']['b']+p['H']['b']
    boxes=torch.as_tensor([r[:4] for r in rows],device='cuda',dtype=torch.float32).reshape(-1,4)
    labels=torch.as_tensor([CATEGORIES[LOCAL.index(int(r[5]))]for r in rows],device='cuda',dtype=torch.int64)
    return boxes,labels


class Detector:
    def __init__(self):
        w=MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1
        assert tuple(w.meta['categories'][j]for j in CATEGORIES)==LABELS
        model=maskrcnn_resnet50_fpn_v2(weights=None,weights_backbone=None,**SETTINGS)
        model.load_state_dict(torch.load(fixed(WEIGHT,WEIGHT_SHA),map_location='cpu',weights_only=True),strict=True)
        self.net=model.eval().cuda()
        rpn=self.net.rpn
        assert (rpn.pre_nms_top_n(),rpn.post_nms_top_n(),rpn.nms_thresh)==(1000,1000,.7)
        self.labels=torch.tensor(CATEGORIES,device='cuda')
        self.cl=torch.tensor(LOCAL,device='cuda')

    def scale(self,tag):
        self.net.transform.min_size=(SIDE[tag],)
        self.net.transform.max_size=SIDE[tag]

    @torch.inference_mode()
    def __call__(self,tag,frame,p):
        t0=sync_time()
        self.scale(tag)
        hw=tuple(frame.shape[:2])
        net=self.net
        images,_=net.transform([to_input(frame)])
        size=images.image_sizes[0]
        assert abs(max(size)-SIDE[tag])<=1 and images.tensors.dtype==torch.float32
        f=net.backbone(images.tensors)
        prop,_=net.rpn(images,f)
        head=net.roi_heads
        features=head.box_roi_pool(f,prop,images.image_sizes)
        logits,reg=head.box_predictor(head.box_head(features))
        out,sc,lab=head.postprocess_detections(logits,reg,prop,images.image_sizes)
        choose=lab[0][:,None]==self.labels
        ok,idx=torch.where(choose)
        boxes=out[0][ok]
        cls=lab[0][ok]
        b=resize_boxes(boxes,size,hw)
        rows=torch.cat([b,sc[0][ok,None],self.cl[idx,None]],1).cpu().tolist()
        masks=latent_masks(net,f,size,boxes,cls,hw)
        t1=sync_time()
        assert len(rows)==len(masks) and len(rows)<=SETTINGS['box_detections_per_img']
        assert all(0<=x<u<=hw[1]+.001 and 0<=y<v<=hw[0]+.001 and s>.25 and k in LOCAL
                   for x,y,u,v,s,k in rows)
        pack=dict(b=rows,m=masks,shape=list(size))
        # Keep proposal-stage data locally. Do not preselect any reference region.
        probabilities=logits.softmax(-1)[:,self.labels]
        best=probabilities.amax(dim=1)
        pi,ci=torch.where(probabilities>SETTINGS['box_score_thresh'])
        raw=head.box_coder.decode(reg,prop)
        qualified=ops.clip_boxes_to_image(raw[pi,self.labels[ci]],size)
        qualified=qualified[ops.remove_small_boxes(qualified,1e-2)]
        pack['rpn']=encode(torch.cat([resize_boxes(prop[0],size,hw),best[:,None]],1).cpu().numpy())
        pack['raw']=encode(resize_boxes(qualified,size,hw).cpu().numpy())
        t2=sync_time()
        if tag=='T':
            fixed_boxes,kind=tensor_boxes(p)
            pack['conditioned']=latent_masks(net,f,size,resize_boxes(fixed_boxes,hw,size),kind,hw)
        t3=sync_time()
        pack['ms']=[1000*(b-a)for a,b in [(t0,t1),(t1,t2),(t2,t3)]]
        return pack

    @torch.inference_mode()
    def verify_stock(self,im,tag,snap):
        """Test agreement with uninstrumented inference, including the original paste path."""
        self.scale(tag)
        v=self.net([to_input(im)])[0]
        ids=[i for i,c in enumerate(v['labels'].tolist())if c in CATEGORIES]
        assert len(ids)==len(snap['b'])
        diff=0
        for i,box,m in zip(ids,snap['b'],snap['m'],strict=True):
            assert CATEGORIES[LOCAL.index(int(box[5]))]==int(v['labels'][i])
            assert np.allclose(v['boxes'][i].cpu().numpy(),box[:4],atol=1e-4,rtol=0.)
            assert abs(v['scores'][i].item()-box[4])<1e-6
            a=(v['masks'][i,0]>=.5).cpu().numpy()
            b=vm.canvas(m,im.shape[:2])
            err=int(np.count_nonzero(a!=b))
            assert err<=max(1,int(np.count_nonzero(a)*.001))
            diff+=err
        return [len(ids),diff]
