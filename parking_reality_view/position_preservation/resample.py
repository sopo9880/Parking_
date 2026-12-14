"""Post-study paired sensitivity, not a new selected system. No imports of labels here."""
from hashlib import sha256
from time import perf_counter
import os
import cv2 as cv
import numpy as np
import psutil

from project import (EXPECTED, LAB, PARAMS, WEIGHTS, check, decode, digest, hashes, panels,
                     prepare, read_json, write_json)
from preserve import proposals
from acquire import cnr, detect, LOCK

DEST = LAB/'resolution'
MARK = DEST/'seal.json'
CODE = ('resample.py','preserve.py','RESOLUTION_ko.md','acquire.py','project.py',
        '../vehicle_evidence/inputs.py','../vehicle_evidence/fuse.py')


def files():
    lock = read_json(MARK)
    if (lock['settings']['code'] != hashes(*CODE) or lock['settings']['parent'] != digest(LOCK)
            or len(lock['records']) != 1420):
        raise ValueError('Resolution run changed')
    for name, value in lock['records'].items():
        yield read_json(check(DEST/name, value))


def run():
    prepare()
    DEST.mkdir(exist_ok=True)
    if MARK.exists():
        print('Preserved',len(list(files())),digest(MARK))
        return
    check(WEIGHTS, EXPECTED)
    config = dict(code=hashes(*CODE), parent=digest(LOCK), size=[360,270], params=PARAMS,
                  weight_sha=EXPECTED)
    setup = DEST/'inputs.json'
    if setup.exists() and read_json(setup) != config:
        raise ValueError('Existing run belongs to a different configuration')
    write_json(setup,config)
    os.environ['YOLO_OFFLINE']='true'
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['YOLO_CONFIG_DIR']=str(LAB/'yolo')
    import torch
    import ultralytics
    cv.setNumThreads(2)
    model = ultralytics.YOLO(str(WEIGHTS))
    for _ in range(4):
        detect(model,np.zeros((750,1000,3),np.uint8),False)
    if not model.predictor.model.fp16:
        raise RuntimeError('Expected FP16')
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    records = {}
    proc = psutil.Process()
    for i,(dataset,key,before,_) in enumerate(cnr(),1):
        ref = dataset+'/'+key
        path = DEST/(sha256(ref.encode()).hexdigest()+'.json')
        file_hash = sha256(before).hexdigest()
        if path.exists():
            r = read_json(path)
            if r['key']!=key or r['source']!=file_hash:
                raise ValueError('Unexpected image')
        else:
            raw = decode(before)
            tic = perf_counter()
            image = cv.resize(raw,(360,270),interpolation=cv.INTER_AREA)
            frame,_ = detect(model,image,False)
            views,layers = panels(image,ref)
            crops = [detect(model,im,False)[0] for im in views]
            out = proposals([360,270],frame,crops,layers)
            record = dict(key=key, dataset=dataset, source=file_hash, frame=frame, evidence=out,
                           ms=(perf_counter()-tic)*1000, rss=proc.memory_info().rss,
                           vram_alloc=torch.cuda.max_memory_allocated(),
                           vram_reserved=torch.cuda.max_memory_reserved())
            write_json(path,record)
        records[path.name] = digest(path)
        if i%300 == 0 or i==1420:
            print(i,'/ 1420',round(perf_counter()-start,2),'s',flush=True)
    if len(records)!=1420 or config['code']!=hashes(*CODE):
        raise ValueError('Incomplete or changed run')
    write_json(MARK,dict(settings=config,records=records))
    print('Paired control sealed',digest(MARK))


if __name__ == '__main__':
    run()
