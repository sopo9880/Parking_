"""Create blinded multi-view inputs and separate held-out scoring files from DLP."""
from collections import Counter
import gzip
import json
import os
import time
import numpy as np
import psutil
from optics import sample, MODES, projection
from storage import private_dir, ROOT, DLP, DYNAMIC, sha, read, save, code

VEHICLES = ('Car','Medium Vehicle','Bus')
SEED = 817041
IMAGES = ROOT/'anonymous.json.gz'
REFERENCE = ROOT/'targets-private.json.gz'


def compress(path, data):
    tmp = path.with_suffix('.partial')
    with tmp.open('wb') as f, gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0,compresslevel=3) as h:
        h.write(json.dumps(data,separators=(',',':'),allow_nan=False).encode())
    os.replace(tmp,path)
    return sha(path)


def load(path):
    with gzip.open(path,'rb') as h:
        return json.load(h)


def vehicle_row(state, obj):
    return [*state['coords'],state['heading'],*obj['size']]


def static(i):
    archive = read(DLP/f'DJI_{i:04d}_obstacles.json')
    return [(token,vehicle_row(row,row),False) for token,row in archive.items()
            if row['type'] in VEHICLES]


def active(i):
    """Read true motion histories in the generator only. No outside-the-frame interpolation."""
    f = lambda k: read(DLP/f'DJI_{i:04d}_{k}.json')
    meta, agents, frames, states = [f(name) for name in ('scene','agents','frames','instances')]
    keys, stamps = [], []
    key = meta['first_frame']
    while key:
        v = frames[key]
        assert v['frame_token']==key and v['scene_token']==meta['scene_token']
        keys.append(key)
        stamps.append(v['timestamp'])
        key = v['next']
    assert keys[-1]==meta['last_frame'] and len(frames)==len(keys)==len(set(keys))
    assert stamps[0]==0. and np.min(np.diff(stamps))>0
    for tick in [0,*range(30,int(stamps[-1])+1)]:
        n = int(np.searchsorted(stamps,tick,side='right'))-1
        key = keys[n]
        assert stamps[n] <= tick
        cars = []
        for item in frames[key]['instances']:
            state = states[item]
            assert state['frame_token']==key
            token = state['agent_token']
            obj = agents[token]
            if obj['type'] in VEHICLES:
                cars.append((token,vehicle_row(state,obj),bool(abs(state['speed'])>0)))
        assert len(set(row[0] for row in cars)) == len(cars)
        yield tick, stamps[n], cars


def create():
    private_dir()
    started = time.perf_counter()
    catalog = read(ROOT/'source.json')
    assert len(catalog['files'])==43 and all(sha(DLP/x['file'])==x['sha256'] for x in catalog['files'])
    offsets = {}
    counts = Counter()
    cases,truth = {},{}
    for i in range(1,31):
        source_static = static(i)
        parked = [r for r in source_static if min(r[1][3:])>0 and np.isfinite(r[1]).all()]
        counts['static_before_filter'] += len(source_static)
        counts['invalid_static_dimensions'] += len(source_static)-len(parked)
        counts['static_source_rows']+=len(parked)
        matrices = [projection(i,c)[:,[0,1,3]].tolist() for c in range(3)]
        for dynamic in ([False,True] if i in DYNAMIC else [False]):
            modes = MODES[:-1] if dynamic else MODES
            scenarios = {m:str(len(cases)+t) for t,m in enumerate(modes)}
            pack = {m:[] for m in modes}
            refs = {m:[] for m in modes}
            identities = {}
            initial = set()
            movers = set()
            source = active(i) if dynamic else [(0,0.,[])]
            for tick, timestamp, extra in source:
                rows = [*parked,*extra]
                b = np.array([u[1] for u in rows],float)
                assert np.isfinite(b).all() and (b[:,3:]>0).all()
                codes = [identities.setdefault(u[0],len(identities)) for u in rows]
                assert len(rows)==len(set(codes))
                if not tick:
                    initial.update(codes)
                moving = [u for u,r in zip(codes,rows) if r[2]]
                movers.update(moving)
                rng = np.random.default_rng([SEED, i, int(dynamic), tick])
                xs,ys = sample(i,b,rng,modes)
                for m in modes:
                    pack[m].append(xs[m])
                    ids = [[codes[ix] for ix in ids] for ids in ys[m]]
                    if m=='disjoint':
                        assert len(set().union(*ids)) == sum(map(len,ids))
                    refs[m].append(dict(time=tick,pts=timestamp,ids=ids,count=len(rows),moving=moving,
                                        active_codes=codes[len(parked):]))
                if dynamic:
                    counts['subsequent_time_points'] += int(tick>0)
            if dynamic:
                offsets[str(i)] = dict(moving_clip_source_rows=len(identities)-len(parked),
                         available_from_start=len(initial), seen_moving=len(movers),
                         later_timestamps=len(pack['ideal'])-1, end_second=tick)
            for m,s in scenarios.items():
                cases[s] = pack[m]
                truth[s] = dict(mode=m,clip=i,dynamic=dynamic,frames=refs[m],matrices=matrices)
            print('Prepared',i,'dynamic' if dynamic else 'static','records',len(pack['ideal']),flush=True)
    manifest = dict(file_sha256=compress(IMAGES,cases), evaluation_sha256=compress(REFERENCE,truth),
             code=code('storage.py','make_views.py','optics.py'),catalog_sha256=sha(ROOT/'source.json'),
             inputs=len(cases), scenarios=offsets, counts=counts, seed=SEED,
             mode_definitions=list(MODES), source_locations='DLP', camera_observations='simulated',
             seconds=time.perf_counter()-started, peak_mib=psutil.Process().memory_info().peak_wset/2**20)
    save(ROOT/'views.json',manifest)
    print(manifest)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Do not disable assertions')
    create()
