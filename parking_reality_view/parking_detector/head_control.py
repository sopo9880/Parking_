"""One diagnostic execution of the COCO YOLO26m one-to-many head. Does not enter ranking."""
from settings_local import (PRED,METHODS,NEW,Usage,checked,sha,hashes,env,encode,save,read,np)
from direct import (DEPS,SOURCES,YOLO_PARAMS,VEHICLES,validate,paths,restore)
from capture import files,batches
from weights import ITEMS
from collections import Counter
from time import perf_counter

HEAD='B_NMS'
PANEL=(*METHODS,HEAD)
AUX=('HEAD_ko.md','head_control.py')


def verify_head():
    for name in SOURCES:
        config=restore(HEAD,name)['config']
        assert config['head_control']==hashes(*AUX) and config['model']['weight_sha']==ITEMS['yolo26m.pt'][1]
        assert not config['model']['end_to_end']


def run():
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    PRED.mkdir(exist_ok=True,parents=True)
    model=YOLO(str(checked(NEW,ITEMS['yolo26m.pt'][1])))
    assert hasattr(model.model.model[-1],'one2one_cv2') and model.model.model[-1].cv2 is not None
    model.model.end2end=False
    shapes=Counter()
    def record(_,args):
        shapes[str(list(args[0].shape))]+=1
    hook=model.model.model[0].register_forward_pre_hook(record)
    spec=dict(names=[model.names[k] for k in VEHICLES],parameters=YOLO_PARAMS,classes=VEHICLES,
              n_params=sum(p.numel() for p in model.model.parameters()),end_to_end=False,weight_sha=sha(NEW),
              bytes=NEW.stat().st_size,precision='fp16')
    def infer(images,only):
        results=model.predict(images if len(images)>1 else images[0],classes=VEHICLES,**YOLO_PARAMS)
        runtime=model.predictor.model
        assert runtime.fp16 and not runtime.end2end and model.predictor.args.nms is None
        a=[r.boxes.data.cpu().numpy().astype(float) for r in results]
        return [x[x[:,5]==2] if only else x for x in a]
    with torch.inference_mode():
        for name in SOURCES:
            file,stamp=paths(HEAD,name)
            if stamp.exists():
                restore(HEAD,name)
                continue
            count=3 if name=='site' else 1
            for _ in range(4):
                infer([np.zeros((486,864,3) if count==3 else (750,1000,3),np.uint8)]*count,False)
            shapes.clear()
            config=dict(method=HEAD,source=name,inputs=sha(files(name)[3]),batch=count,code=hashes(*DEPS),
                        versions=env(),model=spec,head_control=hashes(*AUX))
            usage=Usage()
            times=[]
            tmp=file.with_suffix('.writing')
            with tmp.open('w',encoding='utf8',newline='\n') as dst:
                for i,(row,images) in enumerate(batches(name),1):
                    torch.cuda.synchronize()
                    t=perf_counter()
                    det=infer(images,row['source']=='epfl')
                    torch.cuda.synchronize()
                    ms=(perf_counter()-t)*1000
                    assert len(det)==count
                    for a in det:validate(a,row['size'])
                    times.append(ms)
                    if i%10==1:usage.sample()
                    dst.write(encode(dict(key=row['key'],source=row['source'],det=det,ms=ms))+'\n')
                    if i%500==0 or i==1:print(HEAD,name,i,flush=True)
            cost=usage.finish()
            assert sum(shapes.values())==len(times)==read(files(name)[3])['n']
            tmp.replace(file)
            cost.update(n_batches=len(times),panels=len(times)*count,detector_ms_p50_p95_p99=np.percentile(times,[50,95,99]),
                        panels_s=1000*count/np.mean(times),mean_batch_ms=np.mean(times),input_nchw=shapes)
            save(stamp,dict(config=config,cost=cost,predictions=sha(file)),True)
            print('Sealed',HEAD,name,len(times),round(cost['seconds'],2),flush=True)
    hook.remove()
    verify_head()


if __name__=='__main__':
    run()
