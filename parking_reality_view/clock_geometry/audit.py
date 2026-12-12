"""Decompose unavailable evidence. Neither retrains nor alters the sealed projection."""
import numpy as np
from align import grid, area, inside, valid, link
from base import CAMS, PAIRS, read, dump, OUT, sha
from site_trial import restore, field


def opportunity(a, b, index, lag, fps, model):
    """Optimistic bound: every simultaneous motion can belong to a common target."""
    lower = int(index[0])
    times = [i for i in index if len(a[i]) and len(b[i+lag])]
    blocks = sorted(set((i-lower)//(20*fps) for i in times))
    possible = sum(min(len(a[i]),len(b[i+lag])) for i in times)
    areas = [area(np.vstack([v[t+d] for t in times])) if times else 0.
             for v,d in ((a,0),(b,lag))]
    basic = dict(ticks=len(index), coactive=len(times), blocks=len(blocks),
                 upper_pairs=possible, hull_fraction=areas,
                 active=[sum(bool(len(s[t+d])) for t in index) for s,d in ((a,0),(b,lag))])
    if not valid(model['H']):
        return {**basic, 'inside_both':None, 'matching_times':None}
    count=hit=0
    for t in times:
        p, q = a[t], b[t+lag]
        u, v = model['supports']
        x, y = p[inside(u,p)], q[inside(v,q)]
        if len(x) and len(y):
            count += 1
            hit += int(len(link(x,y,model['H'])[0])>0)
    return {**basic, 'inside_both':count, 'matching_times':hit}


def run():
    seal=read('seal.json')
    earlier=read('geometry.json')
    out={}
    for fps in [2,5]:
        file=f'geometry-{fps}-local.json'
        if sha(OUT/file)!=seal['outputs'][file]:
            raise ValueError('Use frozen fit')
        fits=restore(file)['fits']
        train=field('fit',fps)
        test=field('test',fps)
        rows={}
        for i,j in PAIRS:
            key=CAMS[i]+'__'+CAMS[j]
            model=fits[key]
            trials={}
            for label,seq,sl in [('fold1',train,slice(None,295*fps)),
                                 ('fold2',train,slice(295*fps,None)),('holdout',test,slice(None))]:
                p,q=seq[i][sl],seq[j][sl]
                idx=grid(len(p),fps)
                counts=[sum(int(len(p[t])>0 and len(q[t+d])>0) for t in idx)
                        for d in range(-2*fps,2*fps+1)]
                record=opportunity(p,q,idx,model['lag'],fps,model)
                # A full-prefix H is descriptive on the two halves, never a validation result there.
                if label!='holdout':
                    record.pop('inside_both');record.pop('matching_times')
                elif record['matching_times'] is not None:
                    assert record['matching_times']==earlier['frequencies'][str(fps)][key]['movement']['matched_frames']
                record.update(zero_lag=counts[2*fps],min_all_lags=min(counts),max_all_lags=max(counts))
                trials[label]=record
            rows[key]=trials
            h=trials['holdout']
            print(fps, key,model['lag_s'], [r['coactive'] for r in trials.values()],
                  h['blocks'],h['inside_both'],h['matching_times'],h['max_all_lags'])
        out[str(fps)]=rows
    dump('opportunity.json',dict(frequencies=out))


if __name__=='__main__':
    run()
