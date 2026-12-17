"""VM01 follow-up B. Predictions first, then a separately invoked evaluator.

Uses the public image inventory only. No manual points, labels or per-camera rules.
The development benchmark is optional and never loads a ground-truth mask.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
from time import perf_counter

from data import LAB, HERE, META, load, save, sha, require, fixed, fetch, source, pack, cv2, np
from registry import locked, open_packet, PHOTO_DIGEST
from public_replay import decode

OUT = LAB/'bridge'
SETS = {
    'pucpr': (4156, '1a08a39c53e2c8eed19a54edd4e2d91135e8632e859786b5c26b829774127f4c'),
    'ufpr04': (2754, '6a3831bb5af85685942cd4a018e3dcef1ccca2043f870f8f7d6f2b571308e977')}
SCOPE = ('bridge.py', 'BRIDGE_ko.md', 'single.py', 'data.py', 'inference.py', 'public_replay.py',
         'registry.py')


def arch(name):
    return fixed(META/f'annotations/original/cars/PKLot/{name}_cars.tar.xz', SETS[name][1])


def private_ok():
    require(not LAB.is_relative_to(HERE.parent.parent), 'private storage only')


def picture_list(name):
    with tarfile.open(arch(name)) as t:
        member, = [m for m in t if m.isfile() and m.name.endswith('.json')]
        txt = t.extractfile(member).read().decode('utf-8')
    start = txt.index('[', txt.index('"images"'))
    rows, _ = json.JSONDecoder().raw_decode(txt, start)
    require(len(rows) == len({r['id'] for r in rows}) == SETS[name][0], 'unexpected pool')
    rows.sort(key=lambda r:(r['date'], r['time'], r['id']))
    return [rows[(2*i+1)*len(rows)//512] for i in range(256)]


def read(r):
    p = (META/r['file_name']).resolve()
    require(p.is_relative_to(META.resolve()), 'unexpected path')
    raw = p.read_bytes()
    frame = decode(raw)
    require(frame.shape == (720,1280,3), 'wrong dimensions')
    return hashlib.sha256(raw).hexdigest(), hashlib.sha256(frame).hexdigest(), frame


def inventory():
    earlier = locked()['public']
    seen = {r['sha'] for r in earlier}
    pixels = {r['pixel'] for r in earlier}
    rows = []
    for ds in SETS:
        for r in picture_list(ds):
            checksum, pixel, _ = read(r)
            require(checksum not in seen and pixel not in pixels, 'overlap with earlier or current image')
            seen.add(checksum)
            pixels.add(pixel)
            rows.append(dict(source=ds, key=r['id'], date=r['date'], sha=checksum, pixel=pixel))
    return rows


def flag_nearby(boxes):
    b = np.asarray(boxes, dtype=np.float64).reshape(-1,4)
    wh = np.maximum(np.minimum(b[:,None,2:],b[None,:,2:])-np.maximum(b[:,None,:2],b[None,:,:2]),0.)
    area = (b[:,2:]-b[:,:2]).prod(axis=1)
    require(np.all(area > 0), 'nonpositive detection')
    hit = wh.prod(axis=-1)*10 >= np.minimum(area[:,None],area[None,:])
    np.fill_diagonal(hit,False)
    return np.flatnonzero(hit.any(axis=1)).tolist()


def combine(net, image):
    boxes, high = net(image, 'H')
    enriched = [None]*len(boxes)
    if boxes:
        window = (0,0,image.shape[1],image.shape[0])
        features = net.reader.encode(image)
        prompts = [[(x,y),(r,b)] for x,y,r,b in boxes]
        net.reader.decode(features,prompts,window,list(range(len(boxes))),2,enriched)
    require(all(m is not None for m in enriched), 'lost a proposal')
    return dict(boxes=boxes,H=high,E=enriched,near=flag_nearby(boxes))


def init():
    from single import Single
    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(33157)
    torch.backends.cudnn.benchmark = False
    return Single(True)


def signature():
    return {k:sha(HERE/k) for k in SCOPE}


def packet(i):
    return OUT/'records'/f'{i:04d}.json'


def seal(rows):
    d = hashlib.sha256()
    for i,r in enumerate(rows):
        path = packet(i)
        record = load(path)
        require((r['pixel'],i)==(record['pixel'],record['index']), 'frame mismatch')
        data = record['result']
        require(len(data['H']) == len(data['E']) == len(data['boxes']), 'proposal count')
        require(data['near'] == flag_nearby(data['boxes']), 'trigger drift')
        d.update(bytes.fromhex(sha(path)))
    return dict(rows=d.hexdigest(), images=sha(OUT/'images.json'), code=signature(), n=len(rows),
                originals={key:val[1] for key,val in SETS.items()}, previous=PHOTO_DIGEST,
                duplicates=0, previous_overlap=0, plan=sha(LAB/'plan.json'))


def predict():
    import torch
    start = perf_counter()
    rows = inventory()
    save(OUT/'images.json',rows)
    sig = signature()
    save(OUT/'code.json',sig)
    require(len(rows) == 512, 'wrong sample')
    print(len(rows),'new frames; zero file and pixel overlaps',flush=True)
    net = init()
    handles = [r for ds in SETS for r in picture_list(ds)]
    with torch.inference_mode():
        for i,(item,r) in enumerate(zip(rows,handles,strict=True)):
            key,pixel,x = read(r)
            require((item['key'],item['sha'],item['pixel']) == (r['id'],key,pixel), 'moved frame')
            if not packet(i).exists():
                save(packet(i),dict(index=i,pixel=pixel,result=combine(net,x)))
            if not (i+1)%32:
                print(i+1,'/ 512', round(perf_counter()-start,2),'s',flush=True)
    require(signature()==sig,'source changed')
    result = seal(rows)
    save(OUT/'bridge-lock.json',result,True)
    print('B seal',sha(OUT/'bridge-lock.json'),flush=True)


def benchmark():
    import torch
    require(seal(load(OUT/'images.json'))==load(OUT/'bridge-lock.json'),'invalid B seal')
    archived = locked()
    require('site' in archived,'requires the original local-only development inputs')
    binary, rows = source('site')
    net = init()
    ms = []
    hb = hm = total = 0
    with torch.inference_mode(), binary.open('rb') as f:
        for x in fetch(f,rows[0]):
            combine(net,x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for j in range(24):
            i = (2*j+1)*len(rows)//48
            frames = list(fetch(f,rows[i]))
            torch.cuda.synchronize()
            start = perf_counter()
            outputs = [combine(net,x) for x in frames]
            torch.cuda.synchronize()
            ms.append((perf_counter()-start)*1000)
            for part,o in enumerate(outputs):
                orig = open_packet(i,part,rows[i],LAB/'site'/f'{i:04d}-{part}.json')
                hb += int(o['boxes']==orig['boxes']['H'])
                hm += int(o['H']==orig['masks']['H'])
                total += len(o['H'])
    result = dict(n=len(ms),p50_ms=float(np.median(ms)),p95_ms=float(np.percentile(ms,95)),
                  below_500_ms=sum(v<=500 for v in ms),peak_B=int(torch.cuda.max_memory_allocated()),
                  panels=3*len(ms),same_boxes=hb,same_H_masks=hm,observations=total,
                  main=sha(LAB/'lock.json'),followup=sha(OUT/'bridge-lock.json'),code=sha(__file__))
    save(OUT/'time-private.json',ms,True)
    save(OUT/'bridge-speed.json',result,True)
    print(result,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    for option in ['--predict','--benchmark','--check-inputs']:
        group.add_argument(option,action='store_true')
    args = parser.parse_args()
    private_ok()
    if args.predict:
        predict()
    elif args.benchmark:
        benchmark()
    else:
        print('distinct inputs',len(inventory()))
