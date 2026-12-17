"""Image-only VM01 inference. No timestamps, manual regions, labels, matching or slot metadata."""
from collections import defaultdict
from time import perf_counter

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from data import WEIGHTS, ARMS, fixed, require, pack, unpack


def deepest(m, fallback):
    if not m.any():
        return fallback
    # Explicit zero border gives boundary points the same treatment in cropped and full arrays.
    d = cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    y, x = np.unravel_index(d.argmax(), d.shape)
    return int(x-1), int(y-1)


def prompts(boxes, masks):
    h, w = masks.shape[1:]
    n = masks.sum(axis=0, dtype=np.uint16)
    points, windows = [], defaultdict(list)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        cx, cy = (x1+x2)/2, (y1+y2)/2
        dx, dy = (x2-x1)*.15, (y2-y1)*.15
        x, y = max(0, int(x1-dx)), max(0, int(y1-dy))
        r, b = min(w, int(np.ceil(x2+dx))), min(h, int(np.ceil(y2+dy)))
        m = masks[i, y:b, x:r]
        unique = n[y:b, x:r] == 1
        a = m & unique
        own = deepest(a if a.any() else m, (cx-x, cy-y))
        other = deepest(unique & (m == 0), None)
        p = [(x1, y1), (x2, y2), (x+own[0], y+own[1])]
        if other is not None:
            p.append((x+other[0], y+other[1]))
        points.append(p)
        l, t = (w*3//8 if cx >= w/2 else 0), (h*3//8 if cy >= h/2 else 0)
        u, v = (w if l else w-w*3//8), (h if t else h-h*3//8)
        if all(l <= xx <= u and t <= yy <= v for xx, yy in p):
            windows[l, t, u, v].append(i)
    return points, windows


def vote(items):
    valid = [a for a in items if a[2]]
    if len(valid) < 2:
        return [0, 0, 0, 0, '']
    x, y = min(a[0] for a in valid), min(a[1] for a in valid)
    r, b = max(a[0]+a[2] for a in valid), max(a[1]+a[3] for a in valid)
    m = np.zeros((b-y, r-x), np.uint8)
    for a in valid:
        u, v, w, h = a[:4]
        m[v-y:v-y+h, u-x:u-x+w] += unpack(a)
    return pack(m >= 2, (x, y))


class Reader:
    """Single image SAM2.1 encoder; normalized XY prompt tokens; single mask per prompt."""
    def __init__(self):
        from ultralytics.models.sam.build import build_sam2_t
        self.net = build_sam2_t(str(fixed(*WEIGHTS['SAM']))).eval().cuda()
        self.mean = torch.tensor([.485, .456, .406], device='cuda').view(1, 3, 1, 1)
        self.std = torch.tensor([.229, .224, .225], device='cuda').view(1, 3, 1, 1)

    def encode(self, frame):
        t = torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).cuda().permute(2, 0, 1)
        t = F.interpolate(t[None].float()/255, (1024, 1024), mode='bilinear',
                          align_corners=False, antialias=True)
        out = self.net.forward_image((t-self.mean)/self.std)
        _, features, _, sizes = self.net._prepare_backbone_features(out)
        if self.net.directly_add_no_mem_embed:
            features[-1] = features[-1] + self.net.no_mem_embed
        feats = [f.permute(1, 2, 0).reshape(1, -1, *size)
                 for f, size in zip(features, sizes, strict=True)]
        return feats[-1], feats[:-1]

    def decode(self, features, prompts_xy, window, ids, count, results):
        x, y, r, b = window
        for start in range(0, len(ids), 12):
            indices = ids[start:start+12]
            xy = np.array([prompts_xy[i][:count] for i in indices], np.float32)
            require(xy.shape == (len(indices), count, 2), 'prompt shape')
            xy = (xy - np.float32([x, y])) * np.float32([1024/(r-x), 1024/(b-y)])
            labels = torch.tensor([2, 3, 1, 0][:count], device='cuda', dtype=torch.int32)
            pe = self.net.sam_prompt_encoder
            sparse, dense = pe(points=(torch.from_numpy(xy).cuda(), labels.expand(len(indices), -1)),
                               boxes=None, masks=None)
            masks = self.net.sam_mask_decoder(image_embeddings=features[0], image_pe=pe.get_dense_pe(),
                    sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                    multimask_output=False, repeat_image=len(indices) > 1, high_res_features=features[1])[0]
            require(masks.shape == (len(indices), 1, 256, 256), 'SAM shape')
            large = F.interpolate(masks.float(), (b-y, r-x), mode='bilinear', align_corners=False)
            binary = (large[:, 0] > 0).byte().cpu().numpy()
            for i, m in zip(indices, binary, strict=True):
                results[i] = pack(m, (x, y))


class Pipeline:
    def __init__(self):
        from ultralytics import YOLO
        self.yolo = {}
        for k in 'YV':
            net = YOLO(str(fixed(*WEIGHTS[k])))
            if k == 'Y':
                require(net.model.yaml.get('end2end') is True, 'need one-to-one weights')
                net.model.end2end = True
            require([net.names[i] for i in (2, 3, 5, 7)] == ['car', 'motorcycle', 'bus', 'truck'], 'classes')
            self.yolo[k] = net
        self.reader = Reader()

    def detect(self, frame, k):
        net = self.yolo['Y' if k == 'H' else k]
        ret = net.predict(frame, imgsz=1536 if k == 'H' else 960, conf=.25, iou=.60,
                          classes=[2, 3, 5, 7], device=0, batch=1, quantize=16, rect=True,
                          verbose=False, save=False, retina_masks=True, nms=False)[0]
        require(bool(net.predictor.model.end2end) == (k != 'V') and net.predictor.model.fp16, 'head, dtype')
        boxes = ret.boxes.xyxy.cpu().numpy().astype(float)
        masks = ret.masks.data.byte().cpu().numpy() if len(boxes) else np.zeros((0, *frame.shape[:2]), np.uint8)
        require(masks.shape == (len(boxes), *frame.shape[:2]), 'mask shape')
        return boxes, masks

    @torch.inference_mode()
    def __call__(self, frame):
        require(frame.ndim == 3 and frame.shape[2] == 3 and frame.dtype == np.uint8, 'BGR input')
        h, w = frame.shape[:2]
        masks, boxes, times = {}, {}, {}
        total = perf_counter()
        for key in 'VHY':
            tick = perf_counter()
            det, native = self.detect(frame, key)
            times[key] = (perf_counter()-tick)*1000
            boxes[key] = det.tolist()
            masks[key] = [pack(m) for m in native]
        # Every following mask refers to exactly the same Y proposal index.
        tick = perf_counter()
        ps, windows = prompts(det, native)
        times['prompts'] = (perf_counter()-tick)*1000
        ids = list(range(len(det)))
        neg = [i for i in ids if len(ps[i]) == 4]
        whole = (0, 0, w, h)
        tick = perf_counter()
        features = self.reader.encode(frame) if ids else None
        torch.cuda.synchronize()
        times['encoder'] = (perf_counter()-tick)*1000
        for key, n in zip('SFN', [2, 3, 4]):
            tick = perf_counter()
            masks[key] = masks['F'].copy() if key == 'N' else [None]*len(ids)
            self.reader.decode(features, ps, whole, neg if n == 4 else ids, n, masks[key])
            times[key] = (perf_counter()-tick)*1000
        tick = perf_counter()
        masks['Z'] = masks['S'].copy()
        masks['C'] = masks['N'].copy()
        for win, selected in windows.items():
            x, y, r, b = win
            feats = self.reader.encode(frame[y:b, x:r])
            self.reader.decode(feats, ps, win, selected, 2, masks['Z'])
            for n in (3, 4):
                picks = [i for i in selected if len(ps[i]) == n]
                self.reader.decode(feats, ps, win, picks, n, masks['C'])
        times['zoom_both'] = (perf_counter()-tick)*1000
        masks['G'] = [vote(a) for a in zip(masks['Y'], masks['N'], masks['C'], strict=True)]
        require(set(masks) == set(ARMS)-{'R'}, 'methods')
        require(all(len(masks[m]) == len(boxes[m if m in boxes else 'Y'])
                    and all(a is not None for a in masks[m]) for m in masks), 'proposal alignment')
        times['all'] = (perf_counter()-total)*1000
        return dict(boxes=boxes, masks=masks, neg=neg, zoom=sorted(i for g in windows.values() for i in g),
                    ncrops=len(windows), ms=times)
