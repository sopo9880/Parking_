"""Read NDISPark official labels only from a post-seal evaluation process."""
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from io import StringIO
import json
from pathlib import PurePosixPath
import zipfile

import cv2 as cv
import numpy as np

from inputs import ZIP
from measure import match


def mask_crop(polygons, width, height):
    # Rasterize half-pixel contours at their actual source size, without rescaling.
    pts = [np.asarray(points, float).reshape(-1, 2) for points in polygons]
    joined = np.concatenate(pts)
    x, y = np.maximum(0, np.floor(joined.min(0)).astype(int))
    x2, y2 = np.minimum([width, height], np.ceil(joined.max(0)).astype(int)+1)
    mask = np.zeros((y2-y, x2-x), np.uint8)
    for p in pts:
        cv.fillPoly(mask, [np.rint((p-[x, y])*2).astype(np.int32)], 1, shift=1)
    if not cv.countNonZero(mask):
        raise ValueError('Empty annotated contour')
    return x, y, x2, mask


def exposed_polygons(annotations, receipt, width, height):
    shown = [[] for _ in receipt]
    for k, ann in enumerate(annotations):
        x, y, x2, mask = mask_crop(ann['segmentation'], width, height)
        for i, (left, right, cw, ch) in enumerate(receipt):
            lo, hi = max(x, left), min(x2, right)
            if lo >= hi:
                continue
            dx, dy, w, h = cv.boundingRect(mask[:, lo-x:hi-x])
            if w == 0 or h == 0:
                continue
            u, v = int(lo+dx-left), int(y+dy)
            box = np.array([u, v, u+w, v+h])*([cw/(right-left), ch/height]*2)
            shown[i].append((k, box))
    return shown


@dataclass
class Truth:
    count: int
    items: list | None

    @property
    def has_instances(self):
        return self.items is not None

    @property
    def boxes(self):
        return [[x, y, x+w, y+h] for x, y, w, h in (a['bbox'] for a in self.items)]

    def assignments(self, row, receipt):
        size = row['references']['native']['size']
        exposed = exposed_polygons(self.items, receipt, *size)
        if {idx for view in exposed for idx, _ in view} != set(range(self.count)):
            raise ValueError('View union did not cover all label polygons')
        out = []
        for part, cam in zip(exposed, row['cameras'], strict=True):
            links = match(cam['coords'], [v for k, v in part])
            out.append({i: part[j][0] for i, j in links.items()})
        return out


def release(rows):
    photos = {r['key']: r['references']['native']['size'] for r in rows}
    truth, audit = {}, {}
    with zipfile.ZipFile(ZIP) as archive:
        def read_csv(name):
            return list(csv.DictReader(StringIO(archive.read(name).decode('utf-8-sig'))))
        for split, tag in (('train', 'train'), ('validation', 'val')):
            code = split+'/'+tag
            a = json.loads(archive.read(code+'_coco_annotations.json'))
            dots = Counter(k['imgName'] for k in read_csv(code+'_dot_annotations.csv'))
            labels = defaultdict(list)
            for obj in a['annotations']:
                if obj['category_id'] != 3 or obj['iscrowd'] or not obj['segmentation']:
                    raise ValueError('Unexpected NDISPark annotation')
                labels[obj['image_id']].append(obj)
            images = a['images']
            if (len(set(o['id'] for o in a['annotations'])) != len(a['annotations']) or
                    not set(labels) <= {im['id'] for im in images} or
                    not set(dots) <= {im['file_name'] for im in images}):
                raise ValueError('Unexpected key or ID duplication')
            empty = 0
            for im in images:
                key = split+'/imgs/'+im['file_name']
                items = labels[im['id']]
                if (key in truth or photos.get(key) != [im['width'], im['height']] or
                        len(items) != dots[im['file_name']]):
                    raise ValueError('Official dot count/COCO/dimension inconsistency')
                truth[key] = Truth(len(items), items)
                empty += not items
            audit[split] = dict(photos=len(images), official_boxes=len(a['annotations']),
                                 dots=sum(dots.values()), empty=empty, inconsistent=0)
        counts = read_csv('test/ground_truth_test_counting.csv')
        for row in counts:
            k = 'test/imgs/'+PurePosixPath(row['imgName']).stem+'.jpg'
            if k in truth or k not in photos:
                raise ValueError('Unknown or duplicate counting image')
            truth[k] = Truth(int(row['numVehicles']), None)
        audit['test'] = dict(photos=len(counts), reference=sum(int(d['numVehicles']) for d in counts),
                              has_instance_labels=False)
    if set(photos) != set(truth):
        raise ValueError('Incomplete ground truth')
    return truth, audit
