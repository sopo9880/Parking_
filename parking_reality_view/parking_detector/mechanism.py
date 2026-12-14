"""Post-hoc diagnostics only. All models, count changes and scale strata are fixed at prediction time.
No labels, baseline outputs, or time-series residuals are passed back into detection.
"""
from settings_local import STORE,REPORT,read,save,sha,np,hashes
from scale_predict import rows,files,METHODS2
from scale_freeze import verify,LOCK
from scoring import match_iou
from detector_score import references,references_for
from collections import Counter,defaultdict
from head_control import PANEL

MODELS=(*PANEL,*METHODS2)


def field():
    # Total MSE = between-camera persistent biases + within-camera variation of the errors.
    truth=np.asarray(read(STORE/'field-counts-private.json')['truth'])
    reference=read(REPORT/'scale.json')['site']['results']
    info=read(files('site')[1])
    out={}
    for m in MODELS:
        pairs=[]
        for meta,row in zip(info,rows(m,'site'),strict=True):
            assert meta['key']==row['key']
            if meta['tick'] is not None:pairs.append((meta['tick'],[len(a) for a in row['det']]))
        assert len(pairs)==len(truth)==124
        counts=np.array([x for t,x in sorted(pairs)])
        err=counts-truth
        sq=np.mean(err**2)
        bias=np.mean(err,axis=0)
        dispersion=np.var(err,axis=0)
        assert np.isclose(sq,(bias**2+dispersion).mean())
        assert np.isclose(reference[m]['pooled']['rmse']**2,sq)
        diff=np.diff(err,axis=0)
        assert np.count_nonzero(np.diff(truth,axis=0))==31
        stable=np.diff(truth,axis=0)==0
        out[m]=dict(n=int(truth.size),mae=float(abs(err).mean()),mse=sq,camera_bias=bias,
                    camera_scatter=np.sqrt(dispersion),bias_squared=np.mean(bias**2),
                    residual_variance=dispersion.mean(),delta_mae=np.abs(diff).mean(),
                    changed_delta_mae=np.abs(diff[~stable]).mean(),stable_delta_mae=np.abs(diff[stable]).mean(),
                    delta_rmse=np.sqrt(np.mean(diff**2)),delta_max=int(abs(diff).max()),
                    unique_registered=None,independent_event_accuracy=None)
    return out


def category(peak):
    # "far" means no returned box reaches IoU .10. It cannot distinguish low logits from NMS.
    return 'no_nearby_output' if peak<.1 else 'overlap_below_half' if peak<.5 else 'assignment_conflict'


def replacement():
    from instance_audit import allowed
    from fuse import iou
    refs=references()
    extra=read(REPORT/'scale.json')
    main=read(REPORT/'metrics.json')
    summaries={k:defaultdict(lambda:defaultdict(Counter)) for k in ('cnr','ndis','epfl','pk_camera')}
    shared=defaultdict(Counter)
    camera_group=defaultdict(lambda:defaultdict(Counter))
    missing={r['key']:set(r['blind']) for r in read(STORE/'blind-private.json')}
    for meta,*runs in zip(read(files('public')[1]),*(rows(m,'public') for m in MODELS),strict=True):
        assert all((v['key'],v['source'])==(meta['key'],meta['source']) for v in runs)
        for ds,unit,day,gt,rc,rule,_ in references_for(meta,refs):
            if ds not in summaries:continue
            if rc is not None:gt=gt[allowed(gt,rc,rule)]
            w,h=meta['size']
            size=np.sqrt(np.prod(gt[:,2:]-gt[:,:2],axis=1))*(864/max(w,h))
            s={k:set(np.flatnonzero(mask)) for k,mask in (
                ('small',size<32),('medium',(size>=32)&(size<96)),('large',size>=96))}
            s['all']=set(range(len(gt)))
            assigned={}
            peaks={}
            for m,r in zip(MODELS,runs,strict=True):
                box=np.array(r['det'][0],float).reshape(-1,6)[:,:4]
                if rc is not None:box=box[allowed(box,rc,rule)]
                values=iou(box,gt)
                peak=values.max(0,initial=0)
                ids=set(match_iou(values,.50).values())
                assigned[m]=ids
                peaks[m]=peak
                if ds=='cnr':camera_group[unit][m].update(abs_error=abs(len(box)-len(gt)),images=1)
                for k,index in s.items():
                    table=summaries[ds][m][k]
                    base=assigned['A']&index
                    now=ids&index
                    table.update(ref=len(index),retained=len(now&base),lost=len(base-now),
                                 new=len(now-base),missed=len(index-now))
                    for idx in base-now:
                        table['lost_'+category(peak[idx])]+=1
                    for idx in now-base:
                        table['gain_from_'+category(peaks['A'][idx])]+=1
            if ds=='ndis':
                union=set().union(*assigned.values())
                for k,ref_ids in s.items():
                    group=missing[meta['key']]&ref_ids
                    stats=shared[k]
                    stats.update(n=len(group),any_found=len(group&union),missed=len(group-union))
                    for i in group-union:
                        stats[category(max(o[i] for o in peaks.values()))]+=1
    for ds,tn in summaries.items():
        for m,r in tn.items():
            check=(extra if m in METHODS2 else main)['public'][ds][m]
            assert r['all']['new']==check['gained'] and r['all']['lost']==check['lost']
            assert r['all']['missed']==check['fn']
            for k,t in r.items():
                assert sum(n for a,n in t.items() if a.startswith('lost_'))==t['lost']
                assert sum(n for a,n in t.items() if a.startswith('gain_from_'))==t['new']
    assert shared['all']['n']==667 and shared['all']['missed']==extra['blind']['remaining']
    drop={}
    for m in MODELS:
        x=[]
        y=[]
        for index in camera_group:
            o=camera_group[index]
            x.append((o[m]['abs_error']-o['A']['abs_error'])/o[m]['images'])
            rest=[v for k,v in camera_group.items() if k!=index]
            y.append(sum(v[m]['abs_error']-v['A']['abs_error'] for v in rest)/sum(v[m]['images'] for v in rest))
        drop[m]=dict(n=len(x),better=sum(t<0 for t in x),worse=sum(t>0 for t in x),tie=sum(t==0 for t in x),
                     one_camera_out_mae_difference=[min(y),max(y)],macro_mae_difference=np.mean(x))
    return dict(scale=summaries,missed_in_all=shared,cnr_cameras=drop)


def size_audit():
    from pklot import load
    source=[r for r in load()[0] if r['split']=='train']
    def counts(rows):
        values=np.array(rows)
        return dict(n=len(rows),small=int((values<32).sum()),large=int((values>=96).sum()),
                    median=float(np.median(values)))
    all_sizes=[]
    for row in source:
        box=np.asarray(row['boxes'],float).reshape(-1,4)
        all_sizes.extend(np.sqrt(np.prod(box[:,2:]-box[:,:2],axis=1))*864/1280  # pklot.py requires 1280x720)
    return counts(all_sizes)


if __name__=='__main__':
    verify()
    assert sha(LOCK)==read(REPORT/'scale.json')['observations']
    s=dict(secondary_sha=sha(LOCK),code=hashes('mechanism.py'),site=field(),training=size_audit(),
           **replacement())
    print('Mechanisms',save(REPORT/'diagnostic.json',s,True))
