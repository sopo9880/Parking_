"""Private research adapter: report counterpart support, never mark arrival or departure."""
import numpy as np
from records import REPORT, LAB, need, read, fixed, sha
from observer import init, compare, accept, rects, match, overlap


def prepare():
    """Load the original frozen readers for an offline diagnostic, not a new training run."""
    from learner import load
    from common import I_SHA, I_CFG, V8_SHA
    from network import Extractor, initialize
    initialize()
    init()
    proof = read(REPORT/'x-seal.json')['config']
    for key, digest in proof['models'].items():
        fixed(LAB/('fit-'+key+'.json'),digest)
    info = read(REPORT/'base-extra.json')
    need([I_SHA,I_CFG,V8_SHA] == [info[k] for k in ('weights','recipe','init')], 'wrong detector')
    cut = read(fixed(LAB/'calibration.json',proof['dev']))['cut']
    return Extractor(), {k:load(k) for k in ('S','P')}, cut


def review(old, now, a, b, gap_seconds, models, cut):
    """One fixed camera and date, with its own decoded BGR arrays and ordered I boxes."""
    need(old.ndim == 3 and old.shape == now.shape and old.shape[-1] == 3
         and min(old.shape)>0 and now.dtype == old.dtype == np.uint8, 'incompatible photos')
    need(0 < gap_seconds <= 1860, 'invalid clock or observation gap')
    a, b = rects(a), rects(b)
    h, w = old.shape[:2]
    for boxes in (a,b):
        need((boxes[:,:2]>=0).all() and (boxes[:,2:]<=[w,h]).all(), 'outside frame')
    links = match(overlap(b,a),.30)
    paired = {'now':links, 'old':{v:k for k,v in links.items()}}
    predictions = compare(old,now,None,a,b,None,models)
    out = {}
    for label, boxes in (('old',a),('now',b)):
        tested = {row[0] for row in predictions[label]}
        held = accept(predictions[label], 'P', cut)
        states = []
        for i in range(len(boxes)):
            if i in paired[label]:
                states.append(dict(counterpart='geometry_only', peer=paired[label][i]))
            elif i in held:
                states.append(dict(counterpart='estimated_support'))
            else:
                states.append(dict(counterpart='unknown', queried=i in tested))
        out[label] = dict(observed=boxes.tolist(), review=states)
    return out


def local_pair(old, now, gap_seconds, engine):
    """Two locally decoded pictures. No automatic history, external output or event callback."""
    detector, models, cut = engine
    need(old.shape == now.shape and old.ndim == 3 and old.shape[-1] == 3 and min(old.shape)>0
         and now.dtype == old.dtype == np.uint8 and 0 < gap_seconds <= 1860, 'incompatible inputs')
    a, b = detector(old)[1], detector(now)[1]
    return review(old, now, a, b, gap_seconds, models, cut)


def replay():
    """Test the adapter, not accuracy. First and last pair per camera and cohort, no labels."""
    from records import code, save
    from run_le import trials, frozen
    from common import image
    detector, models, cut = prepare()
    stats = dict(pairs=0,observed=0,held=0,geometric=0,unknown=0)
    for stage in ('x','extra'):
        answers = frozen(stage)
        batch = list(trials(stage))
        cams = {}
        for i, (photos, _) in enumerate(batch):
            cams.setdefault(photos[0]['cam'],[]).append(i)
        for indices in cams.values():
            for i in sorted({indices[0],indices[-1]}):
                (x,y,_),(a,b,_) = batch[i]
                need(answers[i]['key'][:2] == [x['pixel'],y['pixel']], 'wrong frame')
                old, now = [image(t)[1] for t in (x,y)]
                obj = review(old, now, a, b, y['sec']-x['sec'], models, cut)
                stats['pairs'] += 1
                for name, boxes in [('old',a),('now',b)]:
                    part = obj[name]
                    need(part['observed'] == boxes.tolist(), 'observation mutated')
                    marks = [r['counterpart'] for r in part['review']]
                    held = {j for j, status in enumerate(marks) if status == 'estimated_support'}
                    need(held == accept(answers[i]['result'][name], 'P', cut), 'support disagrees')
                    need(len(marks) == len(boxes),'dropped observation')
                    stats['observed'] += len(marks)
                    stats['geometric'] += marks.count('geometry_only')
                    stats['held'] += len(held)
                    stats['unknown'] += marks.count('unknown')
    # Check both ends of the callable interface on a synthetic constant pair, with real I.
    frame = np.zeros((480,640,3),np.uint8)
    probe = local_pair(frame,frame.copy(),1,(detector,models,cut))
    need(probe['old'] == probe['now'],'synthetic repeat')
    save('adapter.json',dict(stats=stats, mismatch=0, code=code('review_pair.py'),
         config=sha(REPORT/'x-seal.json'), synthetic_shape=list(frame.shape), synthetic=True))
    print('adapter',stats)


if __name__ == '__main__':
    replay()
