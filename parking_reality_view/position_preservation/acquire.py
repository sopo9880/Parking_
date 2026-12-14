"""Run the extra crops on two public sets. Original counts and images come from earlier caches."""
from hashlib import sha256
from time import perf_counter as timer
import os
import platform
import zipfile

import cv2 as cv
import numpy as np
import psutil

from project import (CNR, EXPECTED, WEIGHTS, LAB, PARAMS, CACHED, check, decode, digest,
                     epfl_assets, hashes, panels, parent_detector, prepare, read_json, write_json)

DETECTOR = ('acquire.py', 'project.py', '../vehicle_evidence/inputs.py', 'PROTOCOL_ko.md')
LOCK = LAB/'detector-seal.json'


def cnr():
    info = parent_detector()
    original = read_json(check(CACHED/'parking-boxes-local.json', info['sha_cache']))
    files = []
    for cam in range(1, 10):
        for img in sorted((CNR/f'camera{cam}').rglob('*.jpg')):
            day, h, m, s = img.stem.split('_')
            if int(s):
                raise ValueError('Unexpected timestamp')
            files.append((day, 60*int(h)+int(m), cam, img))
    files.sort()
    days = sorted({d for d, _, _, _ in files})
    if len(files) != len(original) or len(days) != 23:
        raise ValueError('CNR source size changed')
    archive = sha256()
    for (day, minute, cam, img), record in zip(files, original, strict=True):
        if (record['day'], record['minute'], record['cam']) != (day, minute, cam):
            raise ValueError('Original detector row/filename mismatch')
        raw = img.read_bytes()
        archive.update(str((day, minute, cam)).encode()+sha256(raw).digest())
        if day not in days[15:]:
            continue
        source = np.array(record['boxes'], float).reshape(-1, 6)
        source[:, :4] *= [1000., 750., 1000., 750.]
        yield 'cnr', f'{cam}/{day}/{minute}', raw, source
    if archive.hexdigest() != info['sha_inputs']:
        raise ValueError('CNR input bytes changed')


def epfl():
    images, cache = epfl_assets()
    original = read_json(cache)
    with zipfile.ZipFile(images) as z:
        for cam in range(6):
            for k in range(121):
                before = np.array(original[f'{cam}:{k}:-1'], float).reshape(-1, 6)
                if np.any(before[:, 5] != 2):
                    raise ValueError('Original EPFL car-only convention changed')
                yield 'epfl', f'{cam}/{k+122}', z.read(f'c{cam}/{k+122:08}.jpg'), before


def detect(model, image, car_only):
    before = timer()
    pred = model.predict(image, **PARAMS)[0].boxes.data.cpu().numpy().astype(float)
    if car_only:
        pred = pred[pred[:, 5] == 2]
    return pred, 1000*(timer()-before)


def run():
    prepare()
    if LOCK.exists():
        print('Observation seal already present. Checking the existing run')
        print(len(load()))
        return
    check(WEIGHTS, EXPECTED)
    image_file, old = epfl_assets()
    cv.setNumThreads(2)
    os.environ['YOLO_CONFIG_DIR'] = str(LAB/'yolo')
    os.environ['YOLO_OFFLINE'] = 'true'
    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    import ultralytics
    meta = dict(versions=[platform.python_version(), cv.__version__, np.__version__, ultralytics.__version__,
                          str(torch.__version__)], code=hashes(*DETECTOR), model=EXPECTED,
                cnr_cache=parent_detector()['sha_cache'], cnr_photos=parent_detector()['sha_inputs'],
                epfl_cache=digest(old), epfl_zip=digest(image_file), params=PARAMS,
                gpu=torch.cuda.get_device_name(0))
    setup = LAB/'inputs.json'
    if setup.exists() and read_json(setup) != meta:
        raise ValueError('Archive setup differs. Use another output folder')
    write_json(setup, meta)
    model = ultralytics.YOLO(str(WEIGHTS))
    for _ in range(4):
        detect(model, np.zeros((750, 1000, 3), np.uint8), False)
    if not model.predictor.model.fp16:
        raise RuntimeError('Expected FP16')
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    proc = psutil.Process()
    saved = {}
    elapsed = timer()
    directory = LAB/'boxes'
    directory.mkdir(exist_ok=True)
    for source, expected in ((cnr, 1420), (epfl, 726)):
        seen = 0
        for dataset, key, raw, before in source():
            seen += 1
            index = dataset+'/'+key
            file = directory/(sha256(index.encode()).hexdigest()+'.json')
            if file.name in saved:
                raise ValueError('Duplicated source')
            code = sha256(raw).hexdigest()
            if file.exists():
                prior = read_json(file)
                if not (prior['key'] == key and prior['sha'] == code and prior['native'] == before.tolist()):
                    raise ValueError('Source changed')
            else:
                im = decode(raw)
                h, w = im.shape[:2]
                if [w, h] != ([1000, 750] if dataset == 'cnr' else [360, 288]):
                    raise ValueError('Source geometry changed')
                start = timer()
                views, layout = panels(im, index)
                parts, costs = zip(*(detect(model, piece, dataset == 'epfl') for piece in views))
                write_json(file, dict(dataset=dataset, key=key, sha=code, size=[w, h],
                           native=before, crops=parts, layout=layout, timings=costs,
                           including_crops_ms=1000*(timer()-start), rss=proc.memory_info().rss,
                           allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved()))
            saved[file.name] = digest(file)
            if seen % 200 == 0 or seen in (1, expected):
                print(dataset, seen, '/', expected, 'wall', round(timer()-elapsed, 2), flush=True)
        if seen != expected:
            raise ValueError('Missing public photo')
    if meta['code'] != hashes(*DETECTOR):
        raise RuntimeError('Code changed')
    write_json(LOCK, dict(meta=meta, files=saved))
    print('sealed', digest(LOCK))


def load():
    lock = read_json(LOCK)
    if (lock['meta'] != read_json(LAB/'inputs.json') or lock['meta']['code'] != hashes(*DETECTOR)
            or len(lock['files']) != 2146):
        raise ValueError('Incomplete crop collection')
    return [read_json(check(LAB/'boxes'/name, value)) for name, value in lock['files'].items()]


if __name__ == '__main__':
    run()
