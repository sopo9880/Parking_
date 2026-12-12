"""Independent real vehicle negative control. Read only a public text member, never video."""
from hashlib import sha256
import struct
import sys
import zlib
from collections import Counter
from itertools import combinations
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen

import numpy as np

from base import OUT, dump, read, sha
from observations import anonymous, sorted_view
from public_infer import predict
from public_score import load_predictions, reduce_triplets, report

URL = 'https://researchdata.bath.ac.uk/1574/1/RoundaboutHD.zip'
SHA = 'bc6bb7926c84e700d53784bda9909a4764b7ba70e1cacdc440463540816017c7'
PATH = OUT / 'public-rhd' / 'boxes'
NAME = 'RoundaboutHD'
STOP, START = 540, 660


def download():
    if not PATH.exists():
        req = Request(URL, headers={'Range': 'bytes=160948-2803898'})
        with urlopen(req, timeout=90) as stream:
            if stream.status != 206 or stream.headers['Content-Range'] != 'bytes 160948-2803898/8075314494':
                raise OSError('Public archive byte range changed')
            buf = stream.read(2803899 - 160948)
        n, e = struct.unpack_from('<HH', buf, 26)
        if buf[30:30+n] != b'RoundaboutHD/Multi_CAM_Ground_Turth.txt':
            raise ValueError('Unexpected ZIP layout')
        raw = zlib.decompress(buf[30+n+e:], -15)
        if zlib.crc32(raw) != 0xb574d4b0 or sha256(raw).hexdigest() != SHA:
            raise ValueError('Unexpected text member')
        PATH.parent.mkdir(exist_ok=True, parents=True)
        PATH.write_bytes(raw)
    if sha(PATH) != SHA:
        raise ValueError('Check public text member checksum')


def annotations(evaluate=False):
    if sha(PATH) != SHA:
        raise ValueError('Public member mismatch')
    # Only the evaluator asks the parser to load column 1.
    a = np.loadtxt(PATH, usecols=(0, 2, 3, 4, 5, 6) + ((1,) if evaluate else ()))
    index = {1 + (15 * x + 1) // 2: x for x in range(1200)}
    frames = [[[] for _ in range(4)] for _ in index]
    for cam, frame, x, y, w, h, *label in a:
        if frame not in index or w <= 0 or h <= 0:
            continue
        frames[index[frame]][int(cam)-1].append([(x+w/2)/3840, (y+h)/2160, label[0] if label else -1])
    return frames


def infer():
    start = perf_counter()
    cameras = anonymous(annotations())
    pairs = {}
    for i, j in combinations(range(4), 2):
        pairs[str(i)+'-'+str(j)] = predict((cameras[i], cameras[j], STOP, START, False))
    key = NAME + '.json'
    folder = OUT / 'pairs-private'
    folder.mkdir(exist_ok=True)
    dump(key, dict(views=4, pairs=pairs), folder)
    dump('road-seal.json', dict(digests={key: sha(folder/key)}, gt_file=SHA, seconds=perf_counter()-start,
         code={f: sha(Path(__file__).with_name(f)) for f in ['align.py', 'public_infer.py', 'road.py']}))
    print('separate real-vehicle proposals sealed')


def score():
    seal = read('road-seal.json')
    # Published annotations have repeated same-view IDs at some timestamps.
    # Do not guess which row is correct or use this fact during fitting.
    frames = annotations(True)[START:]
    labels = [[sorted_view(f[c])[:, 2].astype(int) for f in frames] for c in range(4)]
    edges, _ = load_predictions(NAME, labels, seal)
    # The primary evaluation keeps all supplied rows, treating labels literally.
    # Report a second estimate removing full instants with any ID collision.
    valid = [t for t in range(len(frames))
             if all(len(view[t]) == len(set(view[t])) for view in labels)]
    subset = [[view[t] for t in valid] for view in labels]
    restricted = {ij: {m: {i: rows[t] for i, t in enumerate(valid) if t in rows}
                       for m, rows in group.items()} for ij, group in edges.items()}
    clean = reduce_triplets(subset, restricted)
    stats = reduce_triplets(labels, edges)
    summary = {m: report(s) for m, s in stats.items()}
    observations = [set().union(*[set(p) for p in view]) for view in labels]
    views = Counter(sum(v in cam for cam in observations) for v in set.union(*observations))
    pairs = {}
    for (i, j), table in edges.items():
        overlap = sum(len(set(u) & set(v)) for u, v in zip(labels[i], labels[j], strict=True))
        pairs[f'{i}-{j}'] = dict(same_id_simultaneous=overlap,
                             common_over_clip=len(observations[i] & observations[j]),
                             proposals={m: sum(map(len, rows.values())) for m, rows in table.items()})
    dump('road.json', dict(sets=summary, views_per_id=dict(views), pairs=pairs, seal=seal,
         evaluator=sha(Path(__file__)), repeated_id_ticks=len(frames)-len(valid),
         sensitivity={m: report(s) for m, s in clean.items()}))
    print('real control', views)
    for m, s in summary.items():
        print(m, round(s['mae'], 5), round(s['exact'], 4), s['observations']['actual_pairs'],
              s['observations']['kept'], s['observations']['wrong'])


if __name__ == '__main__':
    for mode in sys.argv[1:]:
        {'download': download, 'infer': infer, 'score': score}[mode]()
