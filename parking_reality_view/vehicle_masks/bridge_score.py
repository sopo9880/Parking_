"""Check the VM01-B seal, then compare all masks by two independent encodings."""
from collections import Counter, defaultdict
from itertools import combinations
from time import perf_counter

from pycocotools import mask as coco
import numpy as np

import audit
from aggregate import resample, scores
from bridge import OUT, arch, inventory, packet, private_ok, seal, SETS
from data import load, save, sha, require, cv2
from registry import meta_doc
from geometry import allowed, boxes_xyxy, bb, match, blob, polygon, compare, overlaps, summarize


def selected(out):
    h,e = out['H'],out['E']
    keep = set(out['near'])
    return {'H':h,'E':e,'M':[q if i in keep else p for i,(p,q) in enumerate(zip(h,e,strict=True))]}


def calculate(out, items, zone, shape):
    pb = np.asarray(out['boxes'],float).reshape(-1,4)
    gb = boxes_xyxy(items)
    ps, gs = (np.flatnonzero(allowed(q,zone,False)) for q in (pb,gb))
    pb,gb = pb[ps],gb[gs]
    gt = [polygon(items[i]['segmentation'],shape) for i in gs]
    require(all(g.area>0 for g in gt),'empty ground truth')
    pairs = list(zip(*np.where(np.triu(bb(gb,gb,True)>=.10,1)),strict=True))
    tiny = {i for i,g in enumerate(gt) if g.area<1024}
    fixed = match(bb(pb,gb),.5)
    rows, hits, paired = {},{},{}
    for k,raw in selected(out).items():
        pred = [blob(raw[i],shape) for i in ps]
        mat = overlaps(pred,gt)
        rows[k],hits[k],_,paired[k] = summarize(pred,gt,pairs,tiny,fixed,mat)
    changes = {}
    for k in 'EM':
        changes[k] = compare(hits['H'],hits[k])
        changes[k].update(pairs_new=len(paired[k]-paired['H']),pairs_lost=len(paired['H']-paired[k]))
    return rows, changes, len(set(ps)&set(out['near']))


def verify(out, items, zone, shape, rows, n):
    h,w = shape
    raw = out['boxes']
    near = set()
    for i,j in combinations(range(len(raw)),2):
        a,b,r,s = raw[i]
        c,d,x,y = raw[j]
        if audit.close((a,b,r-a,s-b),(c,d,x-c,y-d)):
            near.update((i,j))
    require(sorted(near)==out['near'],'incorrect neighbor selection')
    chosen = [j for j,b in enumerate(raw) if audit.inside(b,zone,False)]
    require(len(near.intersection(chosen))==n,'wrong trigger count')
    targets = []
    for t in items:
        x,y,u,v = t['bbox']
        if audit.inside([x,y,x+u,y+v],zone,False):
            targets.append(t)
    truth = [coco.merge(coco.frPyObjects(t['segmentation'],h,w)) for t in targets]
    refs = [t['bbox'] for t in targets]
    anchors = audit.assignment(audit.box_ratings([raw[i] for i in chosen],refs),.50)
    pairs = [(i,j) for i,j in combinations(range(len(truth)),2) if audit.close(refs[i],refs[j])]
    tiny = {i for i,t in enumerate(truth) if int(coco.area(t))<1024}
    pix = {k:[audit.encode(out[k][i],h,w) for i in chosen] for k in 'HE'}
    pix['M'] = [pix['E' if index in near else 'H'][q] for q,index in enumerate(chosen)]
    mapped = {j:i for i,j in anchors}
    for k,mask in pix.items():
        area = [int(coco.area(q)) for q in mask]
        mat = audit.official_iou(mask,truth)
        found = {b for a,b in audit.assignment(mat,.75)}
        result = dict(gt=len(truth),pred=len(mask),images=1,blank=area.count(0),tp75=len(found),
                      tp50=audit.maxcard(mat,.50),anchors=len(anchors),
                      fixed75=sum(int(mat[x,y]>=.75) for x,y in anchors),
                      fixed_iou_1e6=sum(round(float(mat[x,y])*1e6) for x,y in anchors),
                      small=len(tiny),small75=len(tiny&found),pairs=len(pairs),
                      pair75=sum(i in found and j in found for i,j in pairs),
                      directed=0,directed_blank=0,leak5=0)
        for i,j in pairs:
            for a,b in ((i,j),(j,i)):
                if a not in mapped:
                    continue
                u = mapped[a]
                if not area[u]:
                    result['directed_blank']+=1
                    continue
                ab = coco.merge([mask[u],truth[b]],intersect=True)
                own = coco.merge([ab,truth[a]],intersect=True)
                leak = int(coco.area(ab))-int(coco.area(own))
                result['directed']+=1
                result['leak5']+=int(20*leak>=area[u])
        require(rows[k] == result,'RLE mismatch: '+k)
    return sum(map(len,rows.values()))


def block_ci(values,k):
    # The existing function consumes columns Y and C. Here they mean H and k.
    return resample({str(i).zfill(4):{'Y':v['H'],'C':v[k]} for i,v in enumerate(values)})


def passes(g,ci):
    h,e=scores(g['H']),scores(g['E'])
    return (e['f50']-h['f50']>=-.01 and
            all(e[k]>h[k] and ci[k]['interval'][0]>0 for k in ('f75','pair')))


def main():
    private_ok()
    cv2.setNumThreads(1)
    begin = perf_counter()
    rows = inventory()
    require(load(OUT/'images.json')==rows and seal(rows)==load(OUT/'bridge-lock.json'),'B seal changed')
    print('B verified, reading score fields now',flush=True)
    summary = {}
    checks = 0
    for ds in SETS:
        info = meta_doc(arch(ds))
        ann = defaultdict(list)
        for a in info['annotations']:
            require(not a.get('iscrowd'),'crowd masks')
            ann[a['image_id']].append(a)
        images = {r['id']:r for r in info['images']}
        groups = defaultdict(Counter)
        diffs = defaultdict(Counter)
        bins = defaultdict(lambda:defaultdict(Counter))
        total = 0
        for i,r in enumerate(rows):
            if r['source']!=ds:
                continue
            meta=images[r['key']]
            item=ann[r['key']]
            out=load(packet(i))['result']
            params=(out,item,meta['annotationsRectangle'],(meta['height'],meta['width']))
            one, shifts, count = calculate(*params)
            checks+=verify(*params,one,count)
            total+=count
            for key,stats in one.items():
                groups[key].update(stats)
                bins[tuple(r['date'])][key].update(stats)
            for key,c in shifts.items():
                diffs[key].update(c)
            if not (i+1)%64:
                print(i+1,'/ 512',round(perf_counter()-begin,2),'s',flush=True)
        blocks = [v for _,v in sorted(bins.items())]
        ci = {k:block_ci(blocks,k) for k in 'EM'}
        summary[ds] = dict(groups=groups,transitions=diffs,blocks=blocks,uncertainty=ci,near=total,
                           candidate=passes(groups,ci['E']))
    result = dict(summary=summary,candidate=all(q['candidate'] for q in summary.values()),
                  audit_values=checks,mismatches=0,code=sha(__file__),seal=sha(OUT/'bridge-lock.json'))
    save(OUT/'bridge.json',result,True)
    print('B',result['candidate'],checks,'values verified; seconds',round(perf_counter()-begin,1))


if __name__=='__main__':
    main()
