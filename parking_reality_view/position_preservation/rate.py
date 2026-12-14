"""Per-photo checks. The original allocation to real cars is protected, not just its length."""
from collections import Counter, defaultdict
from io import BytesIO
import zipfile

import numpy as np

from project import CNR, EPFL, METHODS, LAB, check, write_json
from preserve import matrix, selected
from measure import match, count_metrics, frac
from fuse import iou
from decisions import tick


def public_labels():
    from cars import instances
    refs = instances(CNR.parent)
    archive = check(EPFL/'public'/'multiclass_ground_truth.zip',
                    '3cf3ebe9c40762f69071110dffd8b63102fa7ba4254730af3ef66be45c45021d')
    epfl = {}
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            code = 'bounding_boxes_EPFL_cross/gt_files242_car/visible_frame/det_frame'
            if not member.startswith(code) or not member.endswith('.txt'):
                continue
            f, v = member[len(code):-4].split('_cam')
            key = f'{int(v)}/{int(f)}'
            if key in epfl:
                raise ValueError('Repeated EPFL label file')
            epfl[key] = np.loadtxt(BytesIO(z.read(member)), ndmin=2).reshape(-1, 4)
    return refs, epfl


def protected(native, extras, gt):
    # Positions in each input's own source-image coordinates.
    primary = match(native, gt)
    free = sorted(set(range(len(gt)))-set(primary.values()))
    new = match(extras, gt[free])
    err = sorted(set(range(len(extras)))-set(new))
    sims = iou(extras[err], gt)
    duplicate = int((sims >= .50).any(1).sum())
    hits = len(primary)+len(new)
    updated = np.vstack([native, extras])
    again = match(updated, gt)
    if len(again) < hits or hits < len(primary):
        raise AssertionError('Maximum matching or retention failure')
    return dict(n_pred=len(updated), truth=len(gt), tp=hits, maximum_tp=len(again),
                added=len(extras), correct_add=len(new), duplicate=duplicate, unmatched_add=len(err)-duplicate,
                joint=int(hits == len(gt) == len(updated)),
                joint_free_assignment=int(len(again) == len(gt) == len(updated)),
                exact_but_mismatch=int(len(gt) == len(updated) and hits < len(gt)))


def report(rows):
    out = {}
    for k in METHODS:
        seq = [r[k] for r in rows]
        c = Counter()
        for r in seq:
            c.update(r)
        p, y, t = c['n_pred'], c['truth'], c['tp']
        correct = c['correct_add']
        rates = count_metrics([r['n_pred'] for r in seq], [r['truth'] for r in seq])
        base = np.asarray([r['A']['n_pred']-r['A']['truth'] for r in rows])
        e = np.asarray([r['n_pred']-r['truth'] for r in seq])
        rec = dict(rates, absorbed=sum(r[k]['added'] > 0 for r in rows),
                   better=int((np.abs(e) < np.abs(base)).sum()),
                   worse=int((np.abs(e) > np.abs(base)).sum()),
                   gained_exact=int(((e == 0) & (base != 0)).sum()),
                   lost_exact=int(((e != 0) & (base == 0)).sum()))
        if 'tp' in seq[0]:
            assert c['added'] == c['correct_add']+c['duplicate']+c['unmatched_add']
            rec.update(positions=dict(tp=t, fp=p-t, fn=y-t, precision=frac(t,p),
                       recall=frac(t,y), f1=frac(2*t,y+p), joint=c['joint'],
                       gained_joint=sum(r[k]['joint'] and not r['A']['joint'] for r in rows),
                       lost_joint=sum(r['A']['joint'] and not r[k]['joint'] for r in rows),
                       exact_but_mismatch=c['exact_but_mismatch'],
                       free_tp=c['maximum_tp'], free_joint=c['joint_free_assignment'],
                       extra=c['added'], extra_hit=correct, extra_precision=frac(correct, c['added']),
                       outside_evaluation=c['outside'], repeated=c['duplicate'],
                       no_assignment=c['unmatched_add'], fp_growth=c['added']-correct))
        out[k] = rec
    return out


def compare(row, gt, mask=None, rule=None):
    base = matrix(row['native'])[:, :4]
    if mask is not None:
        base = base[mask(base, rule)]
        gt = gt[mask(gt, rule)]
    results = {}
    for m in METHODS:
        extras = selected(row['evidence'], m)[:, :4]
        n = len(extras)
        if mask is not None:
            extras = extras[mask(extras, rule)]
        entry = protected(base, extras, gt)
        entry['outside'] = n-len(extras)
        results[m] = entry
    return results


def evaluate(rows):
    from instance_audit import allowed
    from annotations import release
    from verify import open_seal
    cnr, epfl = public_labels()
    ndis, _ = release(open_seal()[2])
    classes, subjects = defaultdict(list), defaultdict(list)
    for row in rows:
        key = row['key']
        src = row['dataset']
        if src == 'cnr':
            a = tick(key)
            if a not in cnr:
                continue
            window, labels = cnr[a]
            factors = np.array([1000,750,1000,750])
            def inside(x, rule):
                return allowed(x/factors, window, rule)
            points = compare(row, labels*factors, inside, 'center')
            classes['cnr_center'].append(points)
            classes['cnr_full'].append(compare(row, labels*factors, inside, 'full'))
            subjects['cnr_cam_'+str(a[0])].append(points)
            subjects['cnr_day_'+a[1]].append(points)
        elif src == 'epfl':
            pts = compare(row, epfl.get(key, np.empty((0,4))))
            classes['epfl_all'].append(pts)
            if key in epfl:
                classes['epfl_file'].append(pts)
            subjects['epfl_cam_'+key.split('/')[0]].append(pts)
        elif src == 'ndis':
            lab = ndis[key]
            q = {m:dict(n_pred=len(row['native'])+len(row['evidence']['methods'][m]),
                        truth=lab.count, added=len(row['evidence']['methods'][m])) for m in METHODS}
            classes['ndis_all'].append(q)
            if lab.has_instances:
                pts = compare(row, np.array(lab.boxes).reshape(-1,4))
                classes['ndis_position'].append(pts)
                subjects['ndis_prefix_'+key.split('/')[-1].split('_')[0]].append(pts)
            else:
                classes['ndis_count_only'].append(q)
        else:
            raise ValueError(src)
    write_json(LAB/'post-score-local.json', classes)
    totals = {k:report(v) for k,v in classes.items()}
    anchor = totals['cnr_center']['A']
    assert (anchor['n'], anchor['reference'], anchor['displayed'], anchor['positions']['tp']) == (
        1407, 35999, 33368, 32015)
    assert totals['epfl_all']['A']['reference'] == 1874
    assert totals['ndis_position']['A']['positions']['tp'] == 2284
    return totals, {k:report(v) for k,v in subjects.items()}
