"""Localize shifts after release. Same-location GT overlap is a proxy, never true vehicle identity."""
from temporal_score import validated,ARMS,MODES,LOCK,seal
from settings_local import sha,hashes,save,read,REPORT,STORE,np
from scoring import match_iou,difference,paired,rate
from collections import Counter,defaultdict


def epfl(m,refs,original):
    from fuse import iou
    result=defaultdict(lambda:defaultdict(Counter))
    prev=[]
    for row in validated(m,'epfl'):
        key=row['key']
        if not row['past']:prev=[]
        gt=refs.get(key,np.empty((0,4)))
        conditions=defaultdict(set)
        for j in range(len(gt)):
            if len(prev)<2:
                label='startup'
            elif any(v is None for v in prev):
                label='prior_file_absent'
            else:
                both=[iou(r,gt[j:j+1]).max(initial=0)>=.50 for r in prev]
                label=['no_prior_overlap','one_prior_overlap','two_prior_overlaps'][sum(both)]
            conditions[label].add(j)
        for mode in MODES:
            det=np.array(row[mode][0],float).reshape(-1,6)[:,:4]
            ids=set(match_iou(iou(det,gt),.5).values())
            if mode=='S':frozen=ids
            for key2,g in conditions.items():
                a=g&frozen
                b=g&ids
                result[key2][mode].update(n=len(g),previous_hit=len(a),tp=len(b),
                                          lost=len(a-b),gained=len(b-a))
        prev=(prev+[refs.get(key)])[-2:]
    for s in MODES:
        for label in result:
            x=result[label][s]
            x['recall']=rate(x['tp'],x['n'])
            x['loss_fraction']=rate(x['lost'],x['previous_hit'])
        b=original[s]
        for k,target in [('tp','tp'),('lost','lost'),('gained','gained'),('n','reference')]:
            assert sum(result[a][s][k] for a in result)==b[target]
    return result


def site(runs):
    y=np.asarray(read(STORE/'field-counts-private.json')['truth'])
    current={}
    for m in ARMS:
        rows=[r for r in validated(m,'site') if r['grid'] is not None and r['grid']%20==0]
        for s in MODES:
            current[m,s]=np.array([[len(d) for d in r[s]] for r in rows])
            assert current[m,s].shape==y.shape==(124,3)
    out={}
    for m,s in current:
        pred=current[m,s]
        b=runs[m]['site'][s]['grid']
        assert b['absolute']==abs(pred-y).sum()
        d=np.diff(pred-y,axis=0)
        changed=np.diff(y,axis=0)!=0
        # Non-overlapping time blocks. Each observation keeps all three views together.
        splits=np.array_split(np.arange(len(y)),4)
        values=[difference(pred[i].ravel(),y[i].ravel())['absolute'] for i in splits]
        result=dict(absolute_quarters=values,changed_abs=int(abs(d[changed]).sum()),
                    unchanged_abs=int(abs(d[~changed]).sum()),
                    delta_absolute=int(abs(d).sum()),spurious_by_cam=(
                         (~changed)&(d!=0)).sum(axis=0),
                    changed_sign_by_cam=((np.diff(pred,axis=0)*np.diff(y,axis=0))>0).sum(axis=0))
        for label,a in [('before',current[m,'S']),('v8',current['A','S'])]:
            gain=abs(a-y)-abs(pred-y)
            result[label]=dict(quarters_saved=[int(gain[i].sum()) for i in splits],views_saved=gain.sum(axis=0),
                               paired=paired(pred,a,y),
                               mae_gain_dropping_one_view=[np.delete(gain,i,axis=1).mean() for i in range(3)])
        out[m+'_'+s]=result
    return out


if __name__=='__main__':
    assert LOCK.exists()
    stamps=seal()
    tests=read(REPORT/'temporal.json')
    assert stamps==tests['seal']
    runs=tests['results']
    from rate import public_labels
    _,refs=public_labels()
    payload=dict(seal=stamps,code=hashes('temporal_audit.py'),
                 epfl={m:epfl(m,refs,runs[m]['public']['epfl']) for m in ARMS},site=site(runs))
    print(save(REPORT/'temporal-diagnostics.json',payload,True))
