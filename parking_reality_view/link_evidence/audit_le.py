"""Independent score reconstruction: metadata, sparse graphs, and scalar classifications.

Only the input adapter is shared. No import of observer, trial, diagnosis or learner.
This verifies the stored predictions and annotations, not physical vehicle identity.
"""
from collections import Counter, defaultdict
from types import SimpleNamespace
import re
import json
import tarfile

from records import need, LAB, PRIOR, save, read, fixed, original, pairlist, boxes, group, code, sha, archive
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

T = Counter()


def ground():
    """Rebuild every selected frame from the raw archive, not the primary label loader."""
    wanted = defaultdict(dict)
    for stage in ('train', 'dev', 'test', 'x', 'extra'):
        vals = read(LAB/(stage+'-reference-private.json'))
        for key, frame in original(stage)['frames'].items():
            need(int(key) not in wanted[frame['cam']], 'overlap')
            wanted[frame['cam']][int(key)] = vals[key]
    for cam, target in wanted.items():
        assigned = defaultdict(list)
        zones = {}
        archive_path = fixed(archive(cam), read(PRIOR/'split.json')['hash'][cam])
        with tarfile.open(archive_path) as tar:
            item, = [f for f in tar if f.isfile() and f.name.endswith('.json')]
            raw = tar.extractfile(item).read()
        for hit in re.finditer(rb'"(?:annotationsRectangle|image_id)"\s*:', raw):
            pos = hit.start()
            rec = json.loads(raw[raw.rfind(b'{', 0, pos):raw.index(b'}', pos)+1])
            if 'image_id' in rec:
                i = rec['image_id']
                if i in target:
                    assigned[i].append([*rec['bbox'], rec.get('car_id'), rec['area']])
            elif rec['id'] in target:
                zones[rec['id']] = rec['annotationsRectangle']
        del raw
        for i, record in target.items():
            need(record == dict(zone=zones[i], cars=assigned[i]), 'raw annotation differs')
            T['labels'] += len(assigned[i])
            T['frames'] += 1


def xy(values):
    return np.array(values, dtype=np.float64).reshape((-1, 4))


def inside(z, item):
    x, y, w, h = z
    return 2*x <= item[0]+item[2] <= 2*(x+w) and 2*y <= item[1]+item[3] <= 2*(y+h)


def iou(a, b, inner=False):
    x, y, w, h = a.T
    u, v, r, s = b.T
    iw = np.minimum.outer(w,r) - np.maximum.outer(x,u)
    ih = np.minimum.outer(h,s) - np.maximum.outer(y,v)
    ism = iw.clip(min=0.) * ih.clip(min=0.)
    aa, bb = (w-x)*(h-y), (r-u)*(s-v)
    base = np.minimum.outer(aa,bb) if inner else np.add.outer(aa,bb)-ism
    return ism / base


def size(matrix):
    T['sparse_graphs'] += 1
    if matrix.size == 0:
        return 0
    choice = maximum_bipartite_matching(csr_matrix(matrix), perm_type='column')
    return int(np.count_nonzero(choice != -1))


def align(a, b, cut=.5):
    g = iou(a, b)
    # Sparse calculation for maximum cardinality, dense cost only for resolving assignments.
    eligible = g >= cut
    cost = np.where(eligible, -((min(g.shape)+1)+g), 0.)
    rr, cc = linear_sum_assignment(cost)
    mapping = {int(i):int(j) for i, j in zip(rr, cc) if eligible[i,j]}
    need(len(mapping) == size(eligible), 'cardinality disagreement')
    return mapping


def side(pred, label):
    z = label['zone']
    ids, gt, vis = [], [], []
    all_ids = []
    for x, y, w, h, tag, area in label['cars']:
        all_ids.append(tag)
        box = [x, y, x+w, y+h]
        if inside(z, box):
            gt.append(box)
            ids.append(tag)
            vis.append(area)
    legit = len(all_ids) == len(set(all_ids)) and all(type(k) == int and k > 0 for k in all_ids)
    ii = [k for k, row in enumerate(pred) if inside(z,row)]
    truth = xy(gt)
    assignments = align(truth, pred[ii])
    ratios = iou(truth, pred[ii])
    miss = ratios.max(axis=1, initial=0.)
    all_gt = xy([[a,b,a+c,b+d] for a,b,c,d,_,_ in label['cars']])
    close = (iou(truth, all_gt, True) >= .10).sum(axis=1) > 1
    lookup = {ids[i]:ii[j] for i,j in assignments.items()}
    return SimpleNamespace(ok=legit, z=z, idx=ii, pred=pred, gt=truth, vis=vis,
             id_to_gt={tag:n for n,tag in enumerate(ids)}, visible=set(ids), all=set(all_ids),
             f=lookup, r={v:k for k,v in lookup.items()}, near=close, miss=miss)


def size_class(x, tag):
    l,t,r,b = x.gt[x.id_to_gt[tag]]
    return (r-l)*(b-t) < 1024


def props(x, y, tag):
    a, b = x.id_to_gt[tag], y.id_to_gt[tag]
    return dict(small=int(size_class(x, tag) or size_class(y, tag)),
                near=int(x.near[a] or y.near[b]),
                reveal=int(x.near[a] and y.vis[b] >= 1.25*x.vis[a] and y.vis[b]-x.vis[a] >= 128))


def classify(x,y,links,inv):
    stats = Counter()
    opportunity = {}
    for t in x.visible & y.visible:
        stats['same'] += 1
        old, now = x.f.get(t), y.f.get(t)
        if old is not None and now is not None:
            stats['both'] += 1
            if links.get(now) == old:
                stats['hit'] += 1
            elif now not in links and old not in inv:
                stats['broken'] += 1
            elif x.r.get(links.get(now)) is not None or y.r.get(inv.get(old)) is not None:
                stats['wrong'] += 1
            else:
                stats['unknown'] += 1
        else:
            if now is None and old is None:
                stats['neither'] += 1
            elif now is None:
                stats['old_only'] += 1
                if old not in inv:
                    stats['old_free'] += 1
                    opportunity['old',old] = t
            else:
                stats['now_only'] += 1
                if now not in links:
                    stats['now_free'] += 1
                    opportunity['now',now] = t
            for obs in (x,y):
                if t not in obs.f:
                    value = obs.miss[obs.id_to_gt[t]]
                    stats['no_box' if value < .1 else 'low_overlap' if value < .5 else 'conflict'] += 1
    return stats, opportunity


def queries(first, second):
    result = []
    eligible = np.nonzero((iou(first, second) >= .3).sum(1) == 0)[0]
    self_iou = iou(first, first)
    for i in eligible:
        if all(self_iou[i,j] < .50 for j in result):
            result.append(int(i))
    return result


def good(anchor, dst, tag):
    if tag not in dst.visible:
        return False
    i = dst.id_to_gt[tag]
    return iou(xy([anchor]), dst.gt[i:i+1])[0,0] >= .50


def category(ref, other, k):
    if k not in ref.r:
        return 'bad_anchor'
    t = ref.r[k]
    if t not in other.all:
        return 'changed'
    if t not in other.visible:
        return 'outside'
    if t in other.f:
        return 'redundant'
    return 'hit' if good(ref.pred[k], other, t) else 'misplaced'


def history(z, x, y, k):
    if k not in z.r:
        return 'history_bad'
    t = z.r[k]
    if t not in x.all or t not in y.all:
        return 'history_stale'
    if t in x.f or t in y.f or not all(good(z.pred[k], q, t) for q in (x,y)):
        return 'history_other'
    return 'history_hit'


def support(side, h):
    linked = align(side, h)
    occupied = set(linked.values())
    return set(linked), h[[i for i in range(len(h)) if i not in occupied]]


def compare(bank, row, keys, name):
    for k in keys:
        need(int(row.get(k, 0)) == int(bank.get(k, 0)), name+':'+k)
        T[name] += 1

def audit(stage):
    test = stage == 'test'
    cal = read(LAB / 'calibration.json')
    cut = cal['cut']
    proof = read(LAB / (stage + '-seal.json'))
    pred = read(fixed(LAB / (stage+'-answers-private.json'), proof['answers']))
    results = read(LAB / ('transfer.json' if test else 'counts.json'))
    detector = read(LAB / ('transfer-seal.json' if test else 'H-seal.json'))
    h = read(fixed(LAB / ('transfer-H-private.json' if test else 'H-private.json'), detector['private']))
    refhash = read(LAB / 'diagnosis.json')['reference'] if test else results['private'][stage]['reference']
    ref = read(fixed(LAB / (stage+'-reference-private.json'), refhash))
    ledger = read(fixed(LAB / (('transfer' if test else stage)+'-trials-private.json'),
                        results['private'] if test else results['private'][stage]['rows']))
    previous = None
    witness = defaultdict(Counter)
    diagnostic = defaultdict(Counter)
    arms = ('B','P','H','W','L') if test else ('B','K','N','S','P','A','D','J','H')
    for (u, v), (a, b), guesses, primary in zip(pairlist(stage), boxes(stage), pred, ledger, strict=True):
        k = group(v['cam']) if test else 'X' if stage == 'x' else 'U' if v['cam']=='ufpr05' else 'C1'
        z = previous[1] if previous and previous[0] == u['pixel'] else None
        x, y = [side(xy(q), ref[str(r['uid'])]) for q,r in ((a,u),(b,v))]
        expected_key = [u['pixel'], v['pixel']] + ([previous[2]] if z is not None else [])
        need(guesses['key'] == expected_key, 'candidate key')
        previous = (v['pixel'], x, u['pixel'])
        T['input_pairs'] += 1
        if not x.ok or not y.ok:
            need(primary.get('skip') == 1, 'invalid ID policy')
            T['excluded'] += 1
            continue
        link = align(y.pred, x.pred, .30)
        back = {j:i for i,j in link.items()}
        d, lost = classify(x, y, link, back)
        diagnostic[v['cam']].update(d)
        out = Counter(same=d['same'], existing=d['hit'], both_missing=d['neither'],
                      gt=len(lost), pairs=1)
        for (direction, i), t in lost.items():
            out.update(props(x, y, t))
            out[direction] += 1
        ax, fx = support(x.pred, xy(h[u['pixel']]))
        ay, fy = support(y.pred, xy(h[v['pixel']]))
        for direction, event, source, dest, used, confirmed, available in [
                ('old','out',x,y,back,ax,fy), ('now','in',y,x,link,ay,fx)]:
            ids = queries(source.pred, dest.pred)
            proposals = guesses['result'][direction]
            need(ids == [q[0] for q in proposals], 'unpaired mask')
            h_other = {ids[j] for j in align(source.pred[ids], available)}
            held = defaultdict(set)
            true_gt = xy([source.gt[idx] for t,idx in source.id_to_gt.items() if t not in dest.all])
            out[event+'_gt'] = len(true_gt)
            unpaired = set(source.idx)-set(used)
            for i, n, s, p in proposals:
                T['independent_questions'] += 1
                good_p = p >= cut['P']
                source_h, dest_h = i in confirmed, i in h_other
                flags = dict(B=False, K=True, N=n >= cut['N'], S=s >= cut['S'], P=good_p,
                             A=good_p and source_h, D=good_p and dest_h,
                             J=good_p and source_h and dest_h, H=dest_h, W=dest_h or good_p,
                             L=dest_h or (good_p and source_h))
                if i not in unpaired:
                    continue
                for arm in arms:
                    if flags[arm]:
                        held[arm].add(i)
                if not inside(dest.z, source.pred[i]):
                    continue
                result = category(source,dest,i)
                out['ask'] += 1
                out['reachable'] += int(result == 'hit')
                for arm in arms:
                    if not flags[arm]:
                        continue
                    out[arm+'_pred'] += 1
                    out[arm+'_'+result] += 1
                    if result == 'hit':
                        attrs = props(x,y,lost[direction,i])
                        for key, amount in attrs.items():
                            out[arm+'_'+key] += amount
                        out[arm+'_'+direction] += 1
            for arm in arms:
                rem = sorted(unpaired - held[arm])
                out[arm+'_'+event+'_pred'] += len(rem)
                out[arm+'_'+event+'_hit'] += size(iou(source.pred[rem], true_gt) >= .50)
                T['event_tables'] += 1
        if not test and z is not None and z.ok:
            out['history_pairs'] = 1
            out['history_gt'] = len((set(z.f) & x.visible & y.visible) - (set(x.f)|set(y.f)))
            past = guesses['result']['past']
            eligible = queries(z.pred, np.concatenate([x.pred,y.pred]))
            need([q[0] for q in past] == eligible, 'history geometry')
            for i, n, s, p in past:
                if not all(inside(obs.z,z.pred[i]) for obs in (z,x,y)):
                    continue
                out['history_ask'] += 1
                result = history(z,x,y,i)
                out['history_reachable'] += int(result == 'history_hit')
                for arm, valid in [('K',True),('N',n>=cut['N']),('S',s>=cut['S']),('P',p>=cut['P'])]:
                    if valid:
                        out[arm+'_history_pred'] += 1
                        out[arm+'_'+result] += 1
        witness[k].update(out)
        compare(primary,out,[name for name in primary if name != 'ambiguous'],
                'transfer_fields' if test else 'primary_fields')
        T['valid_pairs'] += 1
    if test:
        keys = 'same neither old_only now_only old_free now_free both hit broken wrong unknown low_overlap no_box conflict'.split()
        for cam, rec in read(LAB/'diagnosis.json')['cameras'].items():
            compare(rec['all'], diagnostic[cam], keys, 'diagnostic_fields')
    else:
        official = read(LAB/'witness.json')['rows']
        for g, c in witness.items():
            compare(official[g], c, [name for name in official[g] if name.rsplit('_',1)[-1]
                    not in ('agrees','remote','imprecise','conflict')], 'witness_fields')
    print('audit', stage, T, flush=True)


if __name__ == '__main__':
    ground()
    print('original archives', T, flush=True)
    for stage in ('x','extra','test'):
        audit(stage)
    save('audit.json', dict(counters=T, code=code('audit_le.py'), differences=0,
         proofs={n:sha(LAB/(n+'.json')) for n in ('diagnosis','counts','witness','transfer')}))
