"""Post-lock evaluation only. No score is used to build, filter or choose a detector."""
from settings_local import BASE,REPORT,STORE,STUDY,read,checked,sha,save,encode,hashes,np
from scale_predict import rows,check,EXTERNAL,EXPECTED,AERIAL,METHODS2,SCALES,files
import scale_freeze as lock
import freeze
from detector_score import references,references_for
from scoring import audit,report,difference,paired,match_iou
from transfer_score import transitions
from recount import counts
from collections import Counter,defaultdict
import sys
import csv
import zipfile

METHODS=('A',*METHODS2)


def score_row(pred,gt,size,base=None,blind=None):
    row,ids=audit(pred,gt,size,base,blind)
    assert (row['tp'],row['tp75'])==counts(pred,gt)
    return row,ids


def public():
    from instance_audit import allowed
    old=read(STORE/'public-result.json')['metrics']
    ref=references()
    joint={r['key']:r for r in read(STORE/'blind-private.json')}
    stats=defaultdict(list)
    found=Counter()
    for meta,*runs in zip(read(files('public')[1]),*(rows(m,'public') for m in METHODS),strict=True):
        key=meta['key']
        assert all((r['key'],r['source'])==(key,meta['source']) for r in runs)
        for ds,cam,day,gt,rc,rule,missing in references_for(meta,ref):
            detail={}
            if rc is not None:gt=gt[allowed(gt,rc,rule)]
            blind=None if missing is None else set(joint[key]['blind'])
            baseline=None
            recovered=set()
            if blind is not None:
                for ids in joint[key]['hits'].values():recovered.update(blind.intersection(ids))
                found['primary_union']+=len(recovered)
            for m,r in zip(METHODS,runs,strict=True):
                det=np.asarray(r['det'][0],float).reshape(-1,6)[:,:4]
                pred=det if rc is None else det[allowed(det,rc,rule)]
                if isinstance(gt,(int,np.integer)):
                    detail[m]=dict(pred=len(pred),gt=int(gt))
                    continue
                row,ids=score_row(pred,gt,meta['size'],baseline,blind)
                if m=='A':baseline=ids
                row['outside']=len(det)-len(pred)
                detail[m]=row
                if blind is not None:
                    if m=='A':assert baseline==set(joint[key]['hits'][m])
                    else:found[m+'_unique_vs_prior']+=len((ids&blind)-recovered)
            if blind is not None:
                for m,r in zip(METHODS,runs,strict=True):
                    det=np.asarray(r['det'][0],float).reshape(-1,6)[:,:4]
                    recovered.update(blind&audit(det,gt,meta['size'],baseline,blind)[1])
                found['all_union']+=len(recovered)
            stats[ds].append(detail)
    result={ds:{m:report(rr,m) for m in METHODS} for ds,rr in stats.items()}
    assert all(result[k]['A']==old[k]['A'] for k in old)
    found['remaining']=result['ndis']['A']['blind']-found['all_union']
    return result,found


def gates(pub):
    answer={}
    def small(m):
        return sum(pub[k][m]['small_tp'] for k in ('cnr','ndis'))/sum(pub[k][m]['small_n'] for k in ('cnr','ndis'))
    for m in METHODS2:
        checks={}
        keep={}
        portable={}
        for k in ('cnr','ndis'):
            a,b=pub[k]['A'],pub[k][m]
            checks[k+'_mae']=b['mae']<=.90*a['mae']
            checks[k+'_f1']=b['f1']>a['f1']
            checks[k+'_precision']=b['precision']>=a['precision']-.02
            keep[k+'_small']=b['small_recall']>a['small_recall']
            keep[k+'_large']=b['large_recall']>=a['large_recall']-.02
        checks['small_recall']=small(m)>small('A')
        checks['blind_minus_loss']=pub['ndis'][m]['blind_recovered']>pub['ndis'][m]['lost']
        for k in ('epfl','pk_camera'):
            a,b=pub[k]['A'],pub[k][m]
            portable[k+'_mae']=b['mae']<=a['mae']*1.05
            portable[k+'_f1']=b['f1']>=a['f1']-.01
        answer[m]=dict(checks=checks,retention=keep,robustness=portable,detection=all(checks.values()),
                       preserves_scale=all(keep.values()),portable=all(portable.values()))
    return answer


def mask(entities,ignore):
    if not len(ignore):return np.ones(len(entities),dtype=bool)
    center=(entities[:,:2]+entities[:,2:])/2
    test=((center[:,None,:]>=ignore[None,:,:2])&(center[:,None,:]<ignore[None,:,2:])).all(axis=2)
    return ~test.any(axis=1)


def aerial():
    sets=defaultdict(list)
    summary=Counter()
    label_counts=Counter()
    with zipfile.ZipFile(checked(EXTERNAL,EXPECTED)) as z:
        assert sum(key.endswith('.txt') and '/annotations/' in key for key in z.namelist())==548
        for records in zip(*(rows(m,'aerial') for m in AERIAL),strict=True):
            first=records[0]
            assert all((r['key'],r['size'])==(first['key'],first['size']) for r in records)
            lines=z.read('VisDrone2019-DET-val/annotations/'+first['key']+'.txt').decode('utf-8-sig')
            items=[list(map(int,l.rstrip(',').split(',')[:8])) for l in lines.splitlines() if l.strip()]
            labels=np.asarray(items,dtype=int).reshape(-1,8)
            ignore=labels[labels[:,5]==0,:4].copy()
            ignore[:,2:]+=ignore[:,:2]
            use=(labels[:,4]>0)&np.isin(labels[:,5],[4,5,6,9,10])
            label_counts.update(map(int,labels[use,5]))
            all_gt=labels[use,:4].copy()
            all_gt[:,2:]+=all_gt[:,:2]
            assert (all_gt[:,:2]<all_gt[:,2:]).all()
            summary.update(images=1,ignored_regions=len(ignore),gt=len(all_gt),
                           gt_in_ignore=int((~mask(all_gt,ignore)).sum()))
            for mode in ['all','center_ignore']:
                gt=all_gt if mode=='all' else all_gt[mask(all_gt,ignore)]
                detail={}
                base=None
                for m,r in zip(AERIAL,records,strict=True):
                    det=np.asarray(r['det'][0],float).reshape(-1,6)[:,:4]
                    if mode!='all':det=det[mask(det,ignore)]
                    detail[m],hits=score_row(det,gt,r['size'],base)
                    if m=='A':base=hits
                sets[mode].append(detail)
    assert summary['images']==548
    return dict(summary=summary,labels_by_code=label_counts,
                scores={k:{m:report(v,m) for m in AERIAL} for k,v in sets.items()})


def triples():
    from decomposition import split
    from parking_refs import load,match
    _,prior,loc,_,_,table,_=freeze.archives()
    assert prior==read(freeze.LOCK)['prior']
    patches,labels=load()
    mapping={v:match(x,patches[v])[0] for v,x in loc.items()}
    runs=read(lock.TRIPLE)
    runs['A']=read(freeze.BUNDLE)['A']
    records=[]
    for i,r in enumerate(table):
        keys=freeze.lookup(r)
        if set(keys.values())-labels.keys():continue
        refs=[labels[k] for k in keys.values()]
        record={'group':tuple(r['cameras'])}
        for m in METHODS:
            z=split(runs[m][i],refs,mapping,'graph')
            assert z['known_count']-z['truth']==(z['remaining_duplicates']+z['seen_on_free']
                                                   -z['missed_occupied']-z['collapsed_different'])
            record[m]=z
        records.append(record)
    assert len(records)==4571
    results={}
    base=[r['A']['known_count'] for r in records]
    y=[r['A']['truth'] for r in records]
    for m in METHODS:
        pred=[r[m]['known_count'] for r in records]
        raw=[r[m]['total'] for r in records]
        account=Counter()
        delta=Counter()
        for row,x,b,t in zip(records,pred,base,y,strict=True):
            account.update(row[m])
            delta[row['group']]+=abs(b-t)-abs(x-t)
        results[m]=dict(mapped=difference(pred,y),raw=difference(raw,y),**paired(pred,base,y),
                        account=account,joint_won=sum(r[m]['exact_locations'] and not r['A']['exact_locations'] for r in records),
                        joint_lost=sum(r['A']['exact_locations'] and not r[m]['exact_locations'] for r in records))
        results[m]['combinations']={'better':sum(v>0 for v in delta.values()),'same':sum(v==0 for v in delta.values()),
                                    'worse':sum(v<0 for v in delta.values())}
    a=read(STORE/'transfer-result.json')['cnr']['results']['A']
    assert all(results['A'][k]==v for k,v in a.items())
    return results


def field():
    from fuse import iou
    sys.path.insert(0,str(BASE/'overlap_evidence'))
    from points import assignments,evaluations,references as reference_points,archive
    previous=read(STORE/'transfer-result.json')['site']
    old=read(files('site')[2])
    manifest=read(files('site')[1])
    cams=('1','2','3')
    times=sorted((v['tick'],v['key']) for v in manifest if v['tick'] is not None)
    truth=np.array(read(STORE/'field-counts-private.json')['truth'])
    assert [t for t,k in times]==list(range(0,12301,100)) and truth.shape==(124,3)
    tests=list(evaluations(archive()))
    refs=reference_points()
    camera={p:c for c,t in refs.items() for p in t['all']}
    norms=[864,486,864,486]
    control=Counter()
    forecasts={}
    boxes={}
    arms=('A','B','B_NMS','C','C960','D','E','F',*METHODS2)
    for m in arms:
        boxes[m]={}
        for meta,r in zip(manifest,rows(m,'site'),strict=True):
            key=meta['key']
            assert key==r['key']
            boxes[m][key]=arr={v:np.asarray(x,float).reshape(-1,6) for v,x in zip(cams,r['det'],strict=True)}
            if m=='A':
                for c,a in arr.items():
                    xy=a[:,:4]
                    b=np.asarray(old[key][c],float).reshape(-1,4)
                    assert len(xy)==len(b)
                    control['max_pixel_difference']=max(control['max_pixel_difference'],
                        float(np.abs(xy-b*norms).max(initial=0)))
                    control.update(n=1,boxes=len(xy),same_after_round=int(
                        np.allclose(xy.astype(np.float32).round(3)/norms,b,rtol=0,atol=1e-6)))
        forecasts[m]=np.array([[len(boxes[m][k][c]) for c in cams] for _,k in times])
    assert control['n']==control['same_after_round']==498
    positions=defaultdict(Counter)
    for p,f,t,_,label,_,_ in tests:
        c=camera[p]
        key=str(f)
        for m in arms:
            positions[m][label]+=1
            if label!='OCCUPIED':continue
            for d in (12,20,30):
                a=(boxes[m][key][c][:,:4]/norms).tolist()
                hits,_=assignments(a,refs[c]['points'],'bottom'+str(d))
                positions[m]['near'+str(d)]+=int(p in hits)
                if m=='A':
                    if d==20:original=p in hits
                elif d==20:
                    positions[m]['new']+=int(p in hits and not original)
                    positions[m]['lost']+=int(p not in hits and original)
    details={}
    base=forecasts['A']
    def measures(x,y,z):
        return dict(**difference(x.ravel(),z.ravel()),**paired(x.ravel(),y.ravel(),z.ravel()),
                    transitions=transitions(x,z))
    for m,x in forecasts.items():
        detail=dict(pooled=measures(x,base,truth),
                    cameras=[measures(p,b,t) for p,b,t in zip(x.T,base.T,truth.T,strict=True)],
                    exact_three=int((x==truth).all(1).sum()),
                    panel_sum=measures(x.sum(1),base.sum(1),truth.sum(1)),
                    sum_masks_errors=int(((x.sum(1)==truth.sum(1))&~(x==truth).all(1)).sum()))
        if m not in METHODS2:
            assert detail==previous['counts']['all'][m]
            assert all(v==previous['positions']['all'][m].get(k,0) for k,v in positions[m].items())
        changes=[]
        for i,c in enumerate(cams):
            s=Counter()
            for j,(_,key) in enumerate(times):
                a=boxes['A'][key][c]
                b=boxes[m][key][c]
                hit=match_iou(iou(a[:,:4],b[:,:4]),.5)
                s.update(a=len(a),b=len(b),matched=len(hit),not_repeated=len(a)-len(hit),
                         different_from_a=len(b)-len(hit),baseline_car=int((a[:,5]==2).sum()),
                         car=int((b[:,5]==(0 if m in ('D','E','F','I') else 3 if m in ('C','C960') else 2)).sum()))
                before=len(a)-truth[j,i]
                after=len(b)-truth[j,i]
                side='below' if before<0 else 'above' if before>0 else 'equal'
                s[side+'_absolute_saving']+=int(abs(before)-abs(after))
                s[side+'_exact']+=int(after==0)
                s['changed_side']+=int(before*after<0)
            assert sum(s[k+'_absolute_saving'] for k in ('above','below','equal'))==int(
                abs(base[:,i]-truth[:,i]).sum()-detail['cameras'][i]['absolute'])
            changes.append(s)
        detail['positions']=positions[m]
        detail['a_overlap']=changes
        detail['time_quarters']=[difference(p.ravel(),q.ravel()) for p,q in
                                   zip(np.split(x,4),np.split(truth,4),strict=True)]
        detail['absolute_saving_by_camera']=[int(abs(b-y).sum()-abs(p-y).sum())
                    for b,p,y in zip(base.T,x.T,truth.T,strict=True)]
        details[m]=detail
    return dict(results=details,rounding=control)


def costs():
    fits={}
    for m in METHODS2:
        info=read(STUDY/m/'result.json')
        assert info['sha']==check(m,'public')['spec']['sha']
        c=Counter()
        for e in info['epochs']:c.update(e['counts'])
        assert c['images']==4608
        fits[m]=dict(info,counts=c,seconds=sum(e['cost']['seconds'] for e in info['epochs']),
                peak_torch_mib=max(e['cost']['peak_torch_mib'] for e in info['epochs']))
    return dict(fits=fits,detectors={m:dict(model=check(m,'aerial')['spec'],
                   **{s:check(m,s)['cost'] for s in (lock.SOURCES if m in METHODS2 else ['aerial'])})
                   for m in AERIAL})


def main():
    from aggregate import tabular
    seal=lock.verify()
    assert read(REPORT/'metrics.json')['observation_sha256']==seal['bindings']['primary']
    print('Locked',sha(lock.LOCK),flush=True)
    extra=aerial()
    print('Checked public aerial evaluation, including separate ignored-region policy',flush=True)
    tests,blind=public()
    print('Cross-checked matching and original results',flush=True)
    three=triples()
    site=field()
    report=dict(parent=seal['bindings']['primary'],protocol='18753e1',observations=sha(lock.LOCK),
                score_code=hashes('scale_score.py','detector_score.py','scoring.py','recount.py',
                                  'transfer_score.py','aggregate.py'),seal=seal,public=tests,
                blind=blind,site=site,cnr_three=three,gates=gates(tests),aerial=extra,compute=costs())
    save(SCALES/'extension-result.json',report,True)
    print('Reported',save(REPORT/'scale.json',report,True))
    combined={**tests,**{'visdrone_'+k:r for k,r in extra['scores'].items()}}
    tabular('scale.csv',[dict(scope=d,method=m,**v) for d,t in combined.items() for m,v in t.items()])
    tabular('scale-site.csv',[dict(method=m,camera=cam,**{k:v for k,v in t.items() if k!='transitions'},
                                **{'delta_'+k:v for k,v in t['transitions'].items()})
             for m,x in site['results'].items()
             for cam,t in zip(['top_left','bottom_left','bottom_right','pooled'],[*x['cameras'],x['pooled']],strict=True)])
    tabular('scale-triples.csv',[dict(method=m,**s['account'],
                        **{part+'_'+f:a for part in ('raw','mapped') for f,a in s[part].items()}) for m,s in three.items()])


if __name__=='__main__':
    main()
