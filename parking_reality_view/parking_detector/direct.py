"""One model sees one full image per camera. No access to archive detections during prediction."""
from settings_local import (STORE,V8,V8_SHA,RF_DIR,RF_SHA,NEW,STUDY,Usage,env,checked,hashes,
                            sha,save,read,METHODS,PRED,np,cv,encode)
from capture import batches,files
from collections import Counter
from time import perf_counter
import sys
import argparse

SOURCES=('public','site')
DEPS=('PROTOCOL_ko.md','settings_local.py','capture.py','adapt.py','pklot.py','direct.py')
YOLO_PARAMS=dict(imgsz=960,conf=.25,iou=.60,device=0,quantize=16,batch=1,verbose=False,save=False)
VEHICLES=[2,3,5,7]
RF_MANIFEST={'config.json':'03b30b6ec4305333d81faf3884946818de6d390ed4b71781ae06b92b127010ac',
             'preprocessor_config.json':'4e55a721a4ca13007d7ee4bbe914958060519f64da7c6e21b8e75732d46b8fb6',
             'model.safetensors':RF_SHA}


def adapted(method):
    from ultralytics import YOLO
    from adapt import single_class
    import torch
    root=STUDY/method
    meta=read(root/'result.json')
    assert meta['config']['variant']==method and len(meta['epochs'])==6
    assert meta['config']['code']==hashes(*meta['config']['code'])
    path=checked(root/'weights.pt',meta['sha'])
    net=single_class()
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    net.eval()
    net.args=vars(net.args)
    net.pt_path=str(path)
    model=YOLO(str(V8))
    model.model=net
    model.predictor=None
    return model,path


class YOLODirect:
    def __init__(self,method):
        from ultralytics import YOLO
        from weights import ITEMS
        if method in ('A','B'):
            path=checked(V8,V8_SHA) if method=='A' else checked(NEW,ITEMS['yolo26m.pt'][1])
            self.model=YOLO(str(path))
            self.keys=VEHICLES
            assert [self.model.names[k] for k in VEHICLES]==['car','motorcycle','bus','truck']
        else:
            self.model,path=adapted(method)
            self.keys=[0]
            assert self.model.names=={0:'vehicle'}
        self.params=YOLO_PARAMS.copy()
        if method=='B':
            # The 8.3 checkpoint's YAML selects one-to-one. 8.4.191 initializes its property
            # before backend setup, which otherwise reports False until the first forward.
            assert self.model.model.yaml['end2end'] and hasattr(self.model.model.model[-1],'one2one_cv2')
            self.model.model.end2end=True
            self.params['nms']=False
        endtoend=bool(getattr(self.model.model,'end2end',False))
        assert endtoend==(method=='B')
        self.shapes=Counter()
        self.spec=dict(names=[self.model.names[k] for k in self.keys],parameters=self.params,classes=self.keys,
                       n_params=sum(p.numel() for p in self.model.model.parameters()),end_to_end=endtoend,
                       weight_sha=sha(path),bytes=path.stat().st_size,precision='fp16')
        def record(_,args):
            if args:
                self.shapes[str(list(args[0].shape))]+=1
        self.record=self.model.model.model[0].register_forward_pre_hook(record)

    def __call__(self,images,car_only):
        out=self.model.predict(images if len(images)>1 else images[0],classes=self.keys,**self.params)
        assert bool(self.model.predictor.model.end2end)==self.spec['end_to_end']
        assert self.model.predictor.model.fp16
        result=[]
        for x in out:
            det=x.boxes.data.detach().cpu().numpy().astype(float)
            if car_only:
                det=det[det[:,5]==self.keys[0]]
            result.append(det)
        return result


class RFDirect:
    def __init__(self,method):
        sys.path.insert(0,str(STORE/'hf'))
        import transformers as ht
        for file,digest in RF_MANIFEST.items():
            checked(RF_DIR/file,digest)
        self.s=576 if method=='C' else 960
        self.model=ht.AutoModelForObjectDetection.from_pretrained(str(RF_DIR),local_files_only=True,
                                                                use_kernels=False).eval().cuda()
        self.proc=ht.AutoImageProcessor.from_pretrained(str(RF_DIR),local_files_only=True)
        labels=[self.model.config.id2label[i+1] for i in VEHICLES]
        assert labels==['car','motorcycle','bus','truck']
        self.spec=dict(precision='autocast fp16',classes=[3,4,6,8],names=labels,
                       n_params=sum(p.numel() for p in self.model.parameters()),end_to_end=True,
                       parameters=dict(imgsz=self.s,threshold=.25,top_k=300,use_kernels=False),
                       transformers=ht.__version__,files=RF_MANIFEST,weight_sha=RF_SHA,
                       bytes=(RF_DIR/'model.safetensors').stat().st_size)
        self.shapes=Counter()

    def __call__(self,images,car_only):
        import torch
        rgb=[cv.cvtColor(x,cv.COLOR_BGR2RGB) for x in images]
        batch=self.proc(images=rgb,size={'height':self.s,'width':self.s},return_tensors='pt').to('cuda')
        self.shapes[str(list(batch.pixel_values.shape))]+=1
        with torch.autocast('cuda',dtype=torch.float16):
            out=self.model(**batch)
        out.logits=out.logits.float()
        out.pred_boxes=out.pred_boxes.float()
        if not torch.isfinite(out.logits).all() or not torch.isfinite(out.pred_boxes).all():
            raise FloatingPointError('Invalid transformer output')
        sizes=[x.shape[:2] for x in images]
        got=self.proc.post_process_object_detection(out,threshold=.25,top_k=300,target_sizes=sizes)
        results=[]
        for (h,w),r in zip(sizes,got,strict=True):
            data=torch.cat([r['boxes'],r['scores'][:,None],r['labels'][:,None]],dim=1).cpu().numpy()
            det=data[np.isin(data[:,5],[3] if car_only else [3,4,6,8])].astype(float)
            det[:,:4]=np.clip(det[:,:4],0,[w,h,w,h])
            results.append(det)
        return results


def validate(det,sz):
    w,h=sz
    assert det.ndim==2 and det.shape[1]==6 and len(det)<=300 and np.isfinite(det).all()
    assert (det[:,4]>=.25).all() and (det[:,4]<=1).all()
    assert (det[:,:2]>=-.01).all() and (det[:,2:4]<=[w+.01,h+.01]).all()
    assert (det[:,2:4]>=det[:,:2]).all()


def paths(method,name):
    stem=method+'-'+name
    return PRED/(stem+'-private.jsonl'),PRED/(stem+'-seal.json')


def restore(method,name):
    file,stamp=paths(method,name)
    lock=read(stamp)
    assert lock['config']['inputs']==sha(files(name)[3]) and lock['config']['code']==hashes(*DEPS)
    assert lock['config']['method']==method and lock['config']['source']==name
    checked(file,lock['predictions'])
    return lock


def run(method,blank=False):
    import torch
    if not blank and all(paths(method,n)[1].exists() for n in SOURCES):
        for n in SOURCES:restore(method,n)
        print('Verified both runs',method)
        return
    PRED.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    with torch.inference_mode():
        boot=perf_counter()
        detector=(RFDirect if method in ('C','C960') else YOLODirect)(method)
        versions=env()
        for name in SOURCES:
            file,stamp=paths(method,name)
            if not blank and stamp.exists():
                restore(method,name)
                continue
            count=3 if name=='site' else 1
            dummy=np.zeros((486,864,3) if count==3 else (750,1000,3),np.uint8)
            for _ in range(4):
                z=detector([dummy]*count,False)
                assert len(z)==count
                for a in z:validate(a,dummy.shape[1::-1])
            torch.cuda.synchronize()
            if not detector.shapes:
                raise RuntimeError('Model input shape not recorded')
            print('Ready',method,name,round(perf_counter()-boot,1),detector.shapes,flush=True)
            if blank:
                continue
            detector.shapes.clear()
            config=dict(method=method,source=name,inputs=sha(files(name)[3]),batch=count,
                        code=hashes(*DEPS),versions=versions,model=detector.spec)
            elapsed=[]
            usage=Usage()
            tmp=file.with_suffix('.writing')
            with tmp.open('w',encoding='utf8',newline='\n') as dst:
                for i,(row,ims) in enumerate(batches(name),1):
                    assert len(ims)==count
                    torch.cuda.synchronize()
                    t0=perf_counter()
                    det=detector(ims,row['source']=='epfl')
                    torch.cuda.synchronize()
                    ms=1000*(perf_counter()-t0)
                    elapsed.append(ms)
                    assert len(det)==count
                    for a in det:validate(a,row['size'])
                    if i%10==1:usage.sample()
                    dst.write(encode(dict(key=row['key'],source=row['source'],det=det,ms=ms))+'\n')
                    if i%500==0 or i==1:
                        print('Processed',method,name,i,round(perf_counter()-usage.start,1),flush=True)
            costs=usage.finish()
            assert len(elapsed)==read(files(name)[3])['n']
            tmp.replace(file)
            assert sum(detector.shapes.values())==len(elapsed)
            costs.update(n_batches=len(elapsed),panels=len(elapsed)*count,detector_ms_p50_p95_p99=np.percentile(elapsed,[50,95,99]),
                         panels_s=1000*count/np.mean(elapsed),mean_batch_ms=np.mean(elapsed),input_nchw=detector.shapes)
            save(stamp,dict(config=config,cost=costs,predictions=sha(file)),True)
            print('Sealed',method,name,len(elapsed),round(costs['seconds'],2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('method',choices=METHODS)
    parser.add_argument('--blank',action='store_true')
    args=parser.parse_args()
    run(args.method,args.blank)
