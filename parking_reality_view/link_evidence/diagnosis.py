"""Where did the same annotated car lose its link? Count endpoints separately."""
from collections import defaultdict
from records import (need, boxes, labels, pairlist, save, code, sha, PRIOR, LAB,
                     group, blank, BASE)
import numpy as np
from associate import rects, area, overlap, match, truth, window

FAIL = 'no_box low_overlap conflict'
SUB = ('same both old_only now_only neither hit broken wrong unknown ambiguous '
       'old_free now_free old_covered now_covered ' + FAIL)
EVENT = 'in_gt in_pred in_hit out_gt out_pred out_hit'
MAIN = 'pairs skip proposed correct different unresolved ' + EVENT
LEVELS = ('all', 'small', 'regular', 'near', 'isolated', 'reveal')


def init():
    return {'main': blank(MAIN), **{name: blank(SUB) for name in LEVELS}}


def endpoint(pred, record):
    gt, ids, valid, visible = truth(record)
    keep = window(gt, record['zone'])
    pidx = np.flatnonzero(window(pred, record['zone']))
    k = np.flatnonzero(keep)
    g = gt[k]
    tags = [ids[i] for i in k]
    near = overlap(gt, gt, True)
    np.fill_diagonal(near, 0.)
    near = (near >= .10).any(1)[k]
    iou = overlap(g, pred[pidx])
    assignments = {tags[i]: int(pidx[j]) for i, j in match(iou, .5).items()}
    ok = iou >= .5
    ambiguous = (ok.sum(1) > 1) | ((ok & (ok.sum(0) > 1)).any(1))
    return dict(valid=valid, ids=set(ids), boxes=g, index={t: j for j, t in enumerate(tags)},
                tags=tags, pred=pidx, anchor=assignments, reverse={j: t for t, j in assignments.items()},
                ambiguous=ambiguous, small=area(g) < 1024, near=near, visible=visible[k],
                best=iou.max(1, initial=0))


def unpaired(c, other, ps, lookup):
    truth_mask = [i for i, t in enumerate(c['tags']) if t not in other['ids']]
    gt = c['boxes'][truth_mask]
    proposal = ps[[j for j in c['pred'] if j not in lookup]]
    return len(gt), len(proposal), len(match(overlap(gt, proposal), .5))


def loss(state, index):
    v = state['best'][index]
    return 'no_box' if v < .1 else 'low_overlap' if v < .5 else 'conflict'


def score(old, now, records, pools):
    a, b = map(rects, (old, now))
    link = match(overlap(b, a), .30)
    back = {j: i for i, j in link.items()}
    x, y = [endpoint(p, q) for p, q in zip((a, b), records)]
    main = blank(MAIN)
    if not (x['valid'] and y['valid']):
        for q in pools:
            q['main']['skip'] += 1
        return
    main['pairs'] += 1
    region_x, region_y = set(x['pred']), set(y['pred'])
    for i, j in link.items():
        if j not in region_x or i not in region_y:
            continue
        main['proposed'] += 1
        t, u = x['reverse'].get(j), y['reverse'].get(i)
        main['unresolved' if None in (t, u) else 'correct' if t == u else 'different'] += 1
    for op, args in [('in', (y, x, b, link)), ('out', (x, y, a, back))]:
        for k, v in zip(('gt', 'pred', 'hit'), unpaired(*args)):
            main[op + '_' + k] = v
    for q in pools:
        q['main'].update(main)
    for t, r in x['index'].items():
        s = y['index'].get(t)
        if s is None:
            continue
        j = x['anchor'].get(t)
        i = y['anchor'].get(t)
        inc = ['same']
        if x['ambiguous'][r] or y['ambiguous'][s]:
            inc.append('ambiguous')
        if i is not None and j is not None:
            inc.append('both')
            if link.get(i) == j:
                inc.append('hit')
            elif i not in link and j not in back:
                inc.append('broken')
            elif link.get(i) in x['reverse'] or back.get(j) in y['reverse']:
                inc.append('wrong')
            else:
                inc.append('unknown')
        else:
            if i is None:
                inc.append(loss(y, s))
            if j is None:
                inc.append(loss(x, r))
            if i is None and j is None:
                inc.append('neither')
            elif j is not None:
                inc.append('old_only')
                if j not in back:
                    inc.append('old_free')
                    if overlap(a[j:j+1], y['boxes'][s:s+1])[0, 0] >= .5:
                        inc.append('old_covered')
            else:
                inc.append('now_only')
                if i not in link:
                    inc.append('now_free')
                    if overlap(b[i:i+1], x['boxes'][r:r+1])[0, 0] >= .5:
                        inc.append('now_covered')
        keys = ['all', 'small' if x['small'][r] or y['small'][s] else 'regular',
                'near' if x['near'][r] or y['near'][s] else 'isolated']
        if x['near'][r] and y['visible'][s] - x['visible'][r] >= max(128, .25*x['visible'][r]):
            keys.append('reveal')
        for q in pools:
            for k in keys:
                q[k].update(inc)


def check(q):
    m, c = q['main'], q['all']
    need(c['hit'] == m['correct'] and m['proposed'] == m['correct'] + m['different'] + m['unresolved'],
         'proposed link partition')
    for k in SUB.split():
        need(c[k] == q['small'][k] + q['regular'][k] == q['near'][k] + q['isolated'][k], 'strata')
    for k in LEVELS:
        a = q[k]
        need(a['same'] == a['both'] + a['old_only'] + a['now_only'] + a['neither'], 'opportunities')
        need(a['both'] == a['hit'] + a['broken'] + a['wrong'] + a['unknown'], 'association')
        need(sum(a[t] for t in FAIL.split()) == a['old_only'] + a['now_only'] + 2*a['neither'],
             'endpoint categories')
        need(all(a[u+'_covered'] <= a[u+'_free'] <= a[u+'_only'] for u in ('old', 'now')), 'free')


def diagnosis(stage):
    values = boxes(stage)
    ref = labels(stage)
    groups, by_cam = defaultdict(init), defaultdict(init)
    total = init()
    for (x, y), (a, b) in zip(pairlist(stage), values, strict=True):
        data = [ref[str(v['uid'])] for v in (x, y)]
        c = y['cam']
        score(a, b, data, (total, groups[group(c)], by_cam[c]))
    for q in [total, *groups.values(), *by_cam.values()]:
        check(q)
    z = total['all']
    return dict(base=BASE, frames=len(ref), labels=sum(len(r['cars']) for r in ref.values()),
                reference=sha(LAB / (stage + '-reference-private.json')),
                seal=sha(PRIOR / (stage + '-seal.json')) if stage != 'extra' else sha(LAB / 'base-extra.json'),
                code=code('diagnosis.py', 'records.py', 'DIAGNOSIS_ko.md'),
                total=total, groups=groups, cameras=by_cam,
                prioritize_endpoints=2*(z['same'] - z['both']) >= z['same'] - z['hit'])


if __name__ == '__main__':
    result = diagnosis('test')
    save('diagnosis.json', result)
    print('total', result['total']['main'], result['total']['all'])
    for g, q in result['groups'].items():
        print(g, q['all'], 'small:', q['small']['same'], q['small']['both'], 'near:',
              q['near']['same'], q['near']['both'])
