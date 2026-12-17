"""Freeze predictions before opening any study labels. This command never reads scoring files."""
import os
import hashlib
import json
import platform
import sys
import time

from data import LAB, HERE, PREV, WEIGHTS, RAW, code, source, fetch, load, save, sha, require, cv2, np

os.environ.update(YOLO_CONFIG_DIR=str(LAB/'settings'), YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false',
                  YOLO_VERBOSE='false', ULTRALYTICS_HUB='false')
cv2.setNumThreads(1)


def start():
    import torch
    import ultralytics
    import importlib.metadata as md
    from inference import Pipeline
    require(torch.cuda.is_available(), 'CUDA required')
    require(not LAB.is_relative_to(HERE.parent.parent), 'Keep research records outside the repository')
    torch.set_num_threads(2)
    torch.manual_seed(33157)
    torch.backends.cudnn.benchmark = False
    versions = dict(python=platform.python_version(), gpu=torch.cuda.get_device_name(0),
                    torch=str(torch.__version__), cuda=torch.version.cuda, numpy=np.__version__,
                    opencv=cv2.__version__, ultralytics=ultralytics.__version__,
                    coco=md.version('pycocotools'))
    print(versions, flush=True)
    return Pipeline(), versions


def smoke(pipe):
    import torch
    binary = PREV/'public-private.bin'
    r = next(r for r in load(PREV/'public-private.json') if r['source'] == 'pk_time')
    with binary.open('rb') as f:
        frame = next(fetch(f, r))
    result = pipe(frame)
    require(result['boxes']['Y'] and result['ncrops'], 'incomplete smoke')
    print('outside evaluation:', {k: len(v) for k, v in result['boxes'].items()},
          'crops', result['ncrops'], 'neg', len(result['neg']), 'MiB',
          round(torch.cuda.max_memory_allocated()/2**20), flush=True)
    # Include an explicit empty-frame check, without assuming it yields zero predictions.
    t = pipe(np.zeros((486, 864, 3), np.uint8))
    print('black control:', len(t['boxes']['Y']), flush=True)


def run():
    import torch
    begin = time.perf_counter()
    model, versions = start()
    meta = dict(raw=RAW, models={k:v[1] for k, v in WEIGHTS.items()}, code=code(), versions=versions)
    save(LAB/'plan.json', meta, True)
    smoke(model)
    for kind in ['public', 'site']:
        binary, rows = source(kind)
        digest = hashlib.sha256()
        counter = 0
        stamps = time.perf_counter()
        with binary.open('rb') as f:
            for i, r in enumerate(rows):
                for j, frame in enumerate(fetch(f, r)):
                    dst = LAB/kind/f'{i:04d}-{j}.json'
                    key = dict(index=i, part=j, pixel=hashlib.sha256(frame).hexdigest())
                    if not dst.exists():
                        pred = model(frame)
                        save(dst, dict(**key, out=pred))
                    obj = load(dst)
                    require(all(obj[k] == v for k, v in key.items()), 'row mismatch on resume')
                    digest.update(bytes.fromhex(sha(dst)))
                    counter += 1
                if (i+1) % 25 == 0 or i+1 == len(rows):
                    print(kind, i+1, '/', len(rows), 'panels', counter, 's',
                          round(time.perf_counter()-stamps, 2), 'maxMiB',
                          round(torch.cuda.max_memory_allocated()/2**20), flush=True)
        require(code() == meta['code'], 'source changed while predicting')
        save(LAB/(kind+'-lock.json'), dict(n=counter, rows=digest.hexdigest(), plan=sha(LAB/'plan.json')), True)
    seal = {k:load(LAB/(k+'-lock.json')) for k in RAW}
    save(LAB/'lock.json', seal, True)
    print('prediction seal', sha(LAB/'lock.json'), 'elapsed', round(time.perf_counter()-begin, 2), flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['--smoke']:
        smoke(start()[0])
    elif not sys.argv[1:]:
        run()
    else:
        raise SystemExit('usage: run.py [--smoke]')
