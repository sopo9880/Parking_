"""After sealing: score anonymous transfer on unseen IDs and an independent calibrated grid."""
from collections import defaultdict
import struct
from xml.etree import ElementTree as ET
import zipfile
import zlib

import cv2 as cv
import numpy as np
from align import errors, inside, HEIGHT, valid, TOL
from base import OUT, read, dump, sha
from observations import datasets, scenes, anonymous, ids_for_evaluation


def calibration():
    index = datasets.asset('wt-index')
    head = datasets.asset('wt-head').read_bytes()
    result = []
    with zipfile.ZipFile(index) as z:
        def xml(name):
            f = z.getinfo('Wildtrack_dataset/calibrations/' + name + '.xml')
            start = f.header_offset + 6807496358 - index.stat().st_size - 2**32
            n, e = struct.unpack_from('<HH', head, start + 26)
            pos = start + 30 + n + e
            raw = zlib.decompress(head[pos:pos+f.compress_size], -15)
            if zlib.crc32(raw) != f.CRC:
                raise ValueError('Calibration XML mismatch')
            return ET.fromstring(raw)
        for c in ['CVLab1','CVLab2','CVLab3','CVLab4','IDIAP1','IDIAP2','IDIAP3']:
            K = np.fromstring(xml('intrinsic_zero/intr_' + c).findtext('camera_matrix/data'),
                              sep=' ').reshape(3, 3)
            pose = xml('extrinsic/extr_' + c)
            R = cv.Rodrigues(np.fromstring(pose.findtext('rvec'), sep=' '))[0]
            t = np.fromstring(pose.findtext('tvec'), sep=' ')
            result.append(np.diag([1/1920, 1/1920, 1.]) @ K @ np.c_[R[:, :2], t])
    return result


def sample_ground(cal):
    """20 cm lattice in the supplied ground plane, restricted to positive camera depth."""
    xy = np.mgrid[0:480:8, 0:1440:8].reshape(2, -1).T * 2.5 - [300., 900.]
    raw = xy @ cal[:, :2].T + cal[:, 2]
    projection = raw[:, :2] / np.maximum(raw[:, 2:], 1e-9)
    ok = (raw[:, 2] > 0) & ((projection >= 0) & (projection < [1., HEIGHT])).all(1)
    return projection, ok


def distribution(d):
    if d is None or not len(d):
        return None
    return dict(n=len(d), median=np.median(d), p95=np.quantile(d, .95),
                within_tolerance=int((d<TOL).sum()))


def matched_xy(a, b, x, y):
    pairs = []
    for p, q, u, v in zip(a, b, x, y, strict=True):
        _, i, j = np.intersect1d(u, v, assume_unique=True, return_indices=True)
        if len(i):
            pairs.extend(np.c_[p[i], q[j]])
    out = np.array(pairs, float).reshape(-1, 4)
    return out[:, :2], out[:, 2:]


def score():
    seal = read('public-seal.json')
    gt = calibration()
    grid = [sample_ground(g) for g in gt]
    details = {}
    groups = defaultdict(list)
    for name, frames, _, first in scenes():
        key = name + '.json'
        path = OUT / 'pairs-private' / key
        if sha(path) != seal['digests'][key]:
            raise ValueError('Score sealed estimates only')
        model = read('pairs-private/' + key)
        ids = ids_for_evaluation(frames[first:])
        positions = anonymous(frames[first:])
        records = {}
        for label, item in model['pairs'].items():
            if not item['delay_test']:
                continue
            a, b = map(int, label.split('-'))
            fit = item['train']
            H = None if fit['H'] is None else np.asarray(fit['H'])
            u, v = matched_xy(positions[a], positions[b], ids[a], ids[b])
            delay = item['delay_test']
            r = dict(shared=len(u), available=bool(valid(H)), passed=fit['ok'],
                     delay_recovered=delay['selected']==2 and delay['gap']>0 and delay['peak']>0,
                     ambiguous=delay['gap']==0, supported_grid=None, full_grid=None,
                     true_pair_boxes=None, calibration_on_boxes=None)
            if valid(H):
                r['true_pair_boxes'] = distribution(errors(u, v, H))
            if name == 'wildtrack':
                r['calibration_on_boxes'] = distribution(errors(u, v, gt[b] @ np.linalg.inv(gt[a])))
                p, q = grid[a], grid[b]
                both = p[1] & q[1]
                x, y = p[0][both], q[0][both]
                r['visible_grid_count'] = len(x)
                if valid(H):
                    err = errors(x, y, H)
                    supports = list(map(np.asarray, fit['supports']))
                    keep = inside(supports[0], x) & inside(supports[1], y)
                    r['full_grid'] = distribution(err)
                    r['supported_grid'] = distribution(err[keep])
            records[label] = r
            groups['pedestrian' if name=='wildtrack' else name.split('-')[1]].append(r)
        details[name] = records
    summaries = {}
    for key, rows in groups.items():
        summary = dict(pairs=len(rows), with_shared=sum(x['shared']>0 for x in rows),
                       delayed_exact_with_shared=sum(x['delay_recovered'] and x['shared']>0 for x in rows),
                       delay_selected_without_shared=sum(x['delay_recovered'] and x['shared']==0 for x in rows),
                       ambiguous=sum(x['ambiguous'] for x in rows), maps=sum(x['available'] for x in rows),
                       dev_pass=sum(x['passed'] for x in rows))
        for metric in ('supported_grid', 'full_grid', 'true_pair_boxes', 'calibration_on_boxes'):
            valid_rows = [r[metric] for r in rows if r[metric] is not None]
            if valid_rows:
                summary[metric] = dict(computable=len(valid_rows),
                     pairs_p95_le_05=sum(v['p95']<=.05 for v in valid_rows),
                     median_across_pair_p95=np.median([v['p95'] for v in valid_rows]),
                     samples=sum(v['n'] for v in valid_rows),
                     inside_tolerance=sum(v['within_tolerance'] for v in valid_rows))
        print(key, summary)
        summaries[key] = summary
    dump('position.json', dict(sets=summaries, primary=details, units='image width in both axes'))


if __name__ == '__main__':
    score()
