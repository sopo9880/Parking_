"""Frozen detector + image registration, no annotation loader. Resumable per image."""
import hashlib
import os
import platform
from time import perf_counter

import cv2 as cv
import numpy as np
import psutil

from fuse import triplet
from inputs import (EXPECTED, NAMES, PARAMS, ROOT, WEIGHTS, ZIP, digest, panels, photos,
                    read_json, resize, source_hashes, write_json)
from registration import register


def latency(values):
    return dict(mean_ms=float(np.mean(values)), p50_p95_p99_ms=np.percentile(values, [50, 95, 99]),
                total_s=sum(values)/1000)


def run():
    cv.setNumThreads(3)
    check = read_json(ROOT/'inventory.json')
    if check['archive_sha256'] != digest(ZIP) or digest(WEIGHTS) != EXPECTED:
        raise ValueError('Verify public ZIP and frozen weights')
    os.environ['YOLO_CONFIG_DIR'] = str(ROOT/'yolo')
    os.environ['YOLO_OFFLINE'] = 'true'
    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    import ultralytics
    work = ROOT/'predictions'
    work.mkdir(exist_ok=True)
    config = dict(code=source_hashes(), versions=dict(opencv=cv.__version__, numpy=np.__version__,
                  torch=str(torch.__version__), ultralytics=ultralytics.__version__,
                  python=platform.python_version()), params=PARAMS, weight_sha256=EXPECTED,
                  weight_bytes=WEIGHTS.stat().st_size, archive=check['archive_sha256'],
                  gpu=torch.cuda.get_device_name(0))
    if (ROOT/'inputs.json').exists() and read_json(ROOT/'inputs.json') != config:
        raise ValueError('Configure an empty lab for a different run')
    write_json(ROOT/'inputs.json', config)
    if (ROOT/'seal.json').exists():
        print('Existing seal retained. Run verify.py to check it.')
        return
    proc = psutil.Process()
    model = ultralytics.YOLO(str(WEIGHTS))
    for _ in range(4):
        model.predict(np.zeros((750, 1000, 3), np.uint8), **PARAMS)
    if not model.predictor.model.fp16:
        raise RuntimeError('FP16 required')
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = perf_counter()

    def detect(img):
        t = perf_counter()
        det = model.predict(img, **PARAMS)[0].boxes.data[:, :6].cpu().numpy().astype(float)
        return dict(coords=det[:, :4], scores=det[:, 4], types=det[:, 5],
                    size=[img.shape[1], img.shape[0]], ms=1000*(perf_counter()-t))

    manifest = {}
    times = []
    for i, (key, raw, im) in enumerate(photos(), 1):
        f = work/(hashlib.sha256(key.encode()).hexdigest()+'.json')
        if f.exists():
            record = read_json(f)
            if record['key'] != key or record['source'] != hashlib.sha256(raw).hexdigest():
                raise ValueError('Invalid source in checkpoint')
        else:
            started = perf_counter()
            refs = {k: detect(image) for k, image in
                    zip(NAMES[:3], (im, resize(im, 864), resize(im, 480)))}
            t = perf_counter()
            views, _ = panels(im, key)
            crops = [detect(v) for v in views]
            d = perf_counter()
            reg, policies = triplet(views, [v['coords'] for v in crops])
            e = perf_counter()
            null = register(panels(im, key, separate=True)[0])
            end = perf_counter()
            cost = dict(**{k: row['ms'] for k, row in refs.items()},
                        detect3=sum(v['ms'] for v in crops),
                        alignment_and_fusion=1000*(e-d), triple_with_crops=1000*(e-t),
                        null=1000*(end-e), all=1000*(end-started))
            record = dict(key=key, source=hashlib.sha256(raw).hexdigest(),
                          references=refs, cameras=crops, registration=reg, policies=policies,
                          control=null, timing=cost, rss_bytes=proc.memory_info().rss,
                          allocated_bytes=torch.cuda.max_memory_allocated(),
                          reserved_bytes=torch.cuda.max_memory_reserved())
            write_json(f, record)
        manifest[f.name] = digest(f)
        times.append((record['timing'], record['rss_bytes'], record['allocated_bytes'],
                      record['reserved_bytes']))
        if i == 1 or i % 25 == 0 or i == 259:
            print(i, '/ 259 |', round(perf_counter()-t0, 2), 's |',
                  'median triplet ms', round(np.median([x[0]['triple_with_crops'] for x in times]), 2),
                  flush=True)
    if len(manifest) != 259 or source_hashes() != config['code']:
        raise ValueError('Missing checkpoint or inference code changed during run')
    perf = dict(rss_sampled_max_bytes=max(x[1] for x in times),
                cuda_peak_allocated_bytes=max(x[2] for x in times),
                cuda_peak_reserved_bytes=max(x[3] for x in times),
                observations=len(times), calls=6*len(times), warmup_calls_excluded=4,
                timing={k: latency([x[0][k] for x in times]) for k in times[0][0]})
    write_json(ROOT/'seal.json', dict(input_hash=digest(ROOT/'inputs.json'),
               inventory_hash=digest(ROOT/'inventory.json'), config=config, resources=perf, records=manifest))
    print('sealed', digest(ROOT/'seal.json'))


if __name__ == '__main__':
    run()
