"""Native detector interventions only, one original input per frame. No annotations are read here."""
from settings_local import (V8,V8_SHA,STORE,METHODS,STUDY,PRED,Usage,env,np,hashes,save,read,sha,
                            checked,pixel_id,pixels,encode)
from capture import files,batches
from adapt_scale import METHODS2
from pklot import SPLIT
from direct import YOLO_PARAMS,VEHICLES,validate,adapted,restore,paths
from weights import ITEMS
from download_holdout import FILE,EXPECTED
from copy import deepcopy
from time import perf_counter
from collections import Counter
from hashlib import sha256
from pathlib import Path
import zipfile
import sys
import argparse
import json

AERIAL=('A','B_NMS','E','F',*METHODS2)
SCALES=STORE/'scale'
EXTERNAL=STORE/FILE
CODE=('SCALE_ko.md','settings_local.py','adapt.py','adapt_scale.py','capture.py','direct.py','scale_predict.py')


def aerial():
    """Open only the 548 JPEG entries. Annotation members are read by the separate scorer."""
    seen=set()
    skip={r['pixel'] for r in read(SPLIT)}|{r['pixel'] for r in read(files('public')[1])}
    with zipfile.ZipFile(checked(EXTERNAL,EXPECTED)) as z:
        names=sorted(n for n in z.namelist() if n.startswith('VisDrone2019-DET-val/images/') and n.endswith('.jpg'))
        assert len(names)==len(set(names))==548
        for file in names:
            image=pixels(z.read(file))
            sig=pixel_id(image)
            assert sig not in skip
            seen.add(sig)
            yield dict(source='aerial',key=Path(file).stem,size=list(image.shape[1::-1]),pixel=sig),[image]


def install(model,m,state):
    import torch
    from torch import nn

    class PreserveOtherClasses(nn.Module):
        def __init__(self,all_classes,new_car):
            super().__init__()
            self.original=all_classes
            self.car=new_car

        def forward(self,x):
            y=self.original(x)
            return torch.cat([y[:,:2],self.car(x),y[:,3:]],1)

    def branch(section):
        key='model.22.'+section+'.0.'
        return {name[len(key):]:val for name,val in state.items() if name.startswith(key)}
    head=model.model[-1]
    assert model.names[2]=='car' and head.stride.tolist()==[8,16,32] and not model.end2end
    one=deepcopy(head.cv3[0])
    assert tuple(one[-1].weight.shape)==(80,192,1,1)
    one[-1]=nn.Conv2d(192,1,1)
    one.load_state_dict(branch('cv3'),strict=True)
    head.cv3[0]=PreserveOtherClasses(head.cv3[0],one)
    if m=='H':
        head.cv2[0].load_state_dict(branch('cv2'),strict=True)
    assert len(state)==len(branch('cv3'))+(len(branch('cv2')) if m=='H' else 0)


def check_layers(model,m,state):
    """Verify the raw logits before casting to FP16, backend fusion, proposal selection or NMS."""
    import torch
    inp=torch.rand((1,3,544,960),generator=torch.Generator().manual_seed(20261215))
    model.float().eval()
    before=model(inp)[1]
    install(model,m,state)
    after=model.eval()(inp)[1]
    cells=(544//8)*(960//8)
    changes={}
    for name in ['scores','boxes']:
        gap=before[name]!=after[name]
        assert not gap[:,:,cells:].any()
        if name=='scores':
            assert not gap[:,:2].any() and not gap[:,3:].any() and gap[:,2].any()
        else:
            assert bool(gap.any())==(m=='H')
        changes[name]=int(gap.sum().item())
    assert all(torch.equal(a,b) for a,b in zip(before['feats'],after['feats'],strict=True))
    return dict(input='seeded_tensor',p3_cells=cells,changed=changes,other_scales_changed=0,
                feature_changes=0,other_class_scores_changed=0)


def detector(m):
    import torch
    from ultralytics import YOLO
    test=None
    if m in ('E','F','I'):
        model,weight=adapted(m)
        codes=[0]
        total_bytes=weight.stat().st_size
    elif m=='B_NMS':
        from settings_local import NEW
        weight=checked(NEW,ITEMS['yolo26m.pt'][1])
        model=YOLO(str(weight))
        model.model.end2end=False
        codes=VEHICLES
        total_bytes=weight.stat().st_size
    else:
        weight=checked(V8,V8_SHA)
        model=YOLO(str(weight))
        codes=VEHICLES
        total_bytes=weight.stat().st_size
        if m in ('G','H'):
            cfg=read(STUDY/m/'result.json')
            assert cfg['config']['code']==hashes(*cfg['config']['code'])
            weight=checked(STUDY/m/'weights.pt',cfg['sha'])
            test=check_layers(model.model,m,torch.load(weight,weights_only=True,map_location='cpu'))
            total_bytes+=weight.stat().st_size
    spec=dict(n_params=sum(p.numel() for p in model.model.parameters()),sha=sha(weight),classes=codes,
              bytes=total_bytes,base=V8_SHA if m in ('G','H') else None,params=YOLO_PARAMS,
              fixed_check=test)
    if m not in METHODS2:
        assert spec['sha']==restore(m,'public')['config']['model']['weight_sha']
    return model,spec


def store(m,scope):
    base=m+'-'+scope
    return SCALES/(base+'-private.jsonl'),SCALES/(base+'-seal.json')


def parent(scope):
    return EXPECTED if scope=='aerial' else sha(files(scope)[3])


def check(m,scope):
    f,receipt=store(m,scope)
    s=read(receipt)
    assert s['code']==hashes(*CODE) and s['inputs']==parent(scope) and (s['m'],s['scope'])==(m,scope)
    checked(f,s['outputs'])
    return s


def run(m):
    import torch
    torch.set_num_threads(2)
    SCALES.mkdir(exist_ok=True,parents=True)
    streams=['public','site','aerial'] if m in METHODS2 else ['aerial']
    with torch.inference_mode():
        model,spec=detector(m)
        print('Loaded',m,spec['fixed_check'],flush=True)
        def predict(images,ep):
            results=model.predict(images if len(images)>1 else images[0],classes=spec['classes'],**YOLO_PARAMS)
            assert model.predictor.model.fp16 and not model.predictor.model.end2end
            out=[r.boxes.data.cpu().numpy().astype(float) for r in results]
            return [d[d[:,5]==spec['classes'][0]] if ep else d for d in out]
        for name in streams:
            dst,lock=store(m,name)
            if lock.exists():
                check(m,name)
                continue
            count=3 if name=='site' else 1
            shape=(486,864,3) if count==3 else (750,1000,3)
            for _ in range(4):predict([np.zeros(shape,np.uint8)]*count,False)
            usage=Usage()
            elapsed=[]
            digest=sha256()
            tmp=dst.with_suffix('.partial')
            with tmp.open('w',encoding='utf8',newline='\n') as out:
                iterator=aerial() if name=='aerial' else batches(name)
                for i,(meta,images) in enumerate(iterator,1):
                    digest.update(encode([meta['source'],meta['key'],meta['pixel']]).encode())
                    torch.cuda.synchronize()
                    t=perf_counter()
                    boxes=predict(images,meta['source']=='epfl')
                    torch.cuda.synchronize()
                    ms=(perf_counter()-t)*1000
                    elapsed.append(ms)
                    assert len(boxes)==count
                    for obj in boxes:validate(obj,meta['size'])
                    if i%10==1:usage.sample()
                    out.write(encode(dict(source=meta['source'],key=meta['key'],det=boxes,ms=ms,size=meta['size']))+'\n')
                    if i%500==0 or i==1:print(m,name,i,flush=True)
            cost=usage.finish()
            assert len(elapsed)==dict(public=2789,site=166,aerial=548)[name]
            tmp.replace(dst)
            cost.update(n_batches=len(elapsed),panels=len(elapsed)*count,detector_ms_p50_p95_p99=np.percentile(elapsed,[50,95,99]),
                        panels_s=1000*count/np.mean(elapsed),mean_batch_ms=np.mean(elapsed))
            stamp=dict(inputs=parent(name),pixels=digest.hexdigest(),outputs=sha(dst),code=hashes(*CODE),m=m,
                       scope=name,spec=spec,version=env(),cost=cost)
            print('Sealed',m,name,save(lock,stamp,True),flush=True)


def rows(m,name):
    if m not in METHODS2 and name!='aerial':
        restore(m,name)
        source=paths(m,name)[0]
    else:
        check(m,name)
        source=store(m,name)[0]
    with source.open('rb') as f:
        for s in f:yield json.loads(s)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=AERIAL)
    run(p.parse_args().model)
