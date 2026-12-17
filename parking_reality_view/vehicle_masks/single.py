"""Single-arm image entry point and optional local three-panel latency check.

The command has no network route for images, no raw video export, and no integration with production.
"""
import argparse
import hashlib
import os
from time import perf_counter
from pathlib import Path
from collections import Counter, defaultdict

from data import HERE, LAB, WEIGHTS, save, sha, require, fixed, pack, cv2, np, fetch

os.environ.update(YOLO_OFFLINE='true', YOLO_CONFIG_DIR=str(LAB/'settings'),
                  YOLO_AUTOINSTALL='false', ULTRALYTICS_HUB='false')
import torch
from inference import Reader, Pipeline, prompts

METHODS = 'YHC'


class Single:
    detect = Pipeline.detect

    def __init__(self, guided):
        from ultralytics import YOLO
        model = YOLO(str(fixed(*WEIGHTS['Y'])))
        require(model.model.yaml.get('end2end') is True, 'need one-to-one weights')
        model.model.end2end = True
        self.yolo = dict(Y=model)
        self.reader = Reader() if guided else None

    @torch.inference_mode()
    def __call__(self, frame, method='C'):
        require(method in tuple(METHODS), 'Y, H or C required')
        boxes, masks = self.detect(frame, 'H' if method == 'H' else 'Y')
        if method != 'C' or not len(boxes):
            return boxes.tolist(), [pack(mask) for mask in masks]
        ps, zoom = prompts(boxes, masks)
        used = {i for indices in zoom.values() for i in indices}
        others = [i for i in range(len(ps)) if i not in used]
        if others:
            h, w = frame.shape[:2]
            zoom[(0,0,w,h)] = others
        results = [None]*len(ps)
        for win, indices in zoom.items():
            l, t, r, b = win
            feat = self.reader.encode(frame[t:b, l:r])
            for n in (3, 4):
                selected = [i for i in indices if len(ps[i]) == n]
                self.reader.decode(feat, ps, win, selected, n, results)
        require(None not in results, 'missing proposal')
        return boxes.tolist(), results


def check_image(path, output, method):
    require(not output.resolve().is_relative_to(HERE.parent.parent), 'keep individual outputs outside Git')
    require(not output.exists(), 'choose a new output file')
    require(path.is_file(), 'local image required')
    raw = path.read_bytes()
    frame = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    require(frame is not None, 'image decode failed')
    model = Single(method == 'C')
    boxes, masks = model(frame, method)
    save(output, dict(method=method, image_sha256=hashlib.sha256(raw).hexdigest(),
                      width=frame.shape[1], height=frame.shape[0],
                      boxes=boxes, masks=masks))
    print('private output:', len(boxes), 'observations,', sum(k[2]==0 for k in masks), 'empty masks')


def benchmark():
    from registry import open_packet, locked
    from geometry import blob, overlaps
    from data import source
    store = locked()
    require('site' in store, 'local benchmark requires private 3-panel archive')
    rows = store['site']
    binary, _ = source('site')
    model = Single(True)
    record = defaultdict(list)
    parity = defaultdict(Counter)
    sample = [(2*j+1)*len(rows)//48 for j in range(24)]
    require(len(set(sample)) == 24, 'sample')
    with binary.open('rb') as f:
        for m in METHODS:
            for frame in fetch(f, rows[0]):
                model(frame, m)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for rep, i in enumerate(sample):
            frames = list(fetch(f, rows[i]))
            cached = [open_packet(i, j, rows[i], LAB/'site'/f'{i:04d}-{j}.json') for j in range(3)]
            shift = rep % 3
            for m in METHODS[shift:]+METHODS[:shift]:
                torch.cuda.synchronize()
                start = perf_counter()
                outputs = [model(frame, m) for frame in frames]
                torch.cuda.synchronize()
                record[m].append((perf_counter()-start)*1000)
                for (boxes, masks), old in zip(outputs, cached, strict=True):
                    oldboxes = old['boxes']['H' if m == 'H' else 'Y']
                    parity[m].update(panels=1, identical_boxes=int(boxes == oldboxes))
                    if boxes != oldboxes:
                        continue
                    for a, b in zip(masks, old['masks'][m], strict=True):
                        parity[m].update(observations=1, identical_masks=int(a == b))
                        if a != b:
                            x, y = [blob(t, (486,864)) for t in (a,b)]
                            parity[m]['changed_below_99'] += int(overlaps([x], [y])[0, 0] < .99)
            if (rep+1) % 6 == 0:
                print(rep+1, 'triplets', flush=True)
    measured = {m:dict(n=len(s), p50_ms=float(np.median(s)), p95_ms=float(np.percentile(s,95)),
                       below_500_ms=sum(t<=500 for t in s), parity=parity[m]) for m,s in record.items()}
    receipt = dict(results=measured, allocated_peak_B=torch.cuda.max_memory_allocated(),
                   source=sha(LAB/'lock.json'), cli=sha(__file__))
    save(LAB/'timing-private.json', record, True)
    save(LAB/'runtime.json', receipt, True)
    print(receipt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--method', choices=list(METHODS), default='C')
    parser.add_argument('--benchmark', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if args.benchmark and args.input is None and args.output is None:
        benchmark()
    elif not args.benchmark and args.input and args.output:
        check_image(args.input, args.output, args.method)
    else:
        parser.error('--input IMAGE --output PRIVATE_JSON [--method Y|H|C] or --benchmark')
