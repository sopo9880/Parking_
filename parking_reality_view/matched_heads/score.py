"""Local scoring. No archive with target values opened until the multi-source seal has passed."""
from collections import Counter,defaultdict
import csv
import json
import sys
from zipfile import ZipFile
from lab import (ARMS, HOME, LAB, NAMES, REPORT, ROOT, STORE, fixed, np, public_rows,
                 read, sha, vm)
from metrics import add_photo, cube, gates, paired, public_score, site, timing
from sealed import Sealed
import geometry as g


def historical():
    field=read(fixed(STORE/'field-counts-private.json',
        '1f58ece03307cb39b58b3a7e855dbc93b031fc240bf14635210cf14a0278d7e1'))
    ieo=read(fixed(HOME/'ParkingIntegratedObserverIEO01/private-site.json',
        '3b48b4b7b9915c0e335c2d32449b757b3eff6d85990e0a9eb0f20f392cf12f8a'))
    d=read(fixed(HOME/'ParkingPersistenceAudit20261217/temporal/site.json',
        '7c3bd23ea3e521017dd8210a94b32b0ace065151f1f39c3f744fe51d54788171'))
    y=np.asarray(field['truth'],int)
    bn=np.asarray(field['pred']['B_NMS'],int).reshape(124,3)
    rows=sorted((v for v in d if v['main']),key=lambda r:(r['grid'],r['index']))
    x=np.array([len(r['arms']['D']) for r in rows]).reshape(124,3)
    assert y.shape==(124,3) and len({(r['grid'],r['index'])for r in rows})==372
    return y,np.asarray(ieo['ticks'],int),dict(prior_D=x,prior_BN3=bn)


def boxes(v):
    return np.asarray(v['b'],float).reshape(-1,6)[:,:4]


def local_inputs(s):
    y,old,x=historical()
    speeds={}
    raw={}
    per_box={}
    for source in ('P','R','Q'):
        perf={a:defaultdict(list) for a in ARMS}
        for a in ARMS:
            per_box[source+a]=[]
        for row in s.rows(source):
            for a in ARMS:
                p=row['arms'][a]
                per_box[source+a].append([boxes(v) for v in p])
                if source=='Q':
                    continue
                q=perf[a]
                q['decode_ms'].append(row['decode_ms'])
                q['bundle_ms'].append(row['bundle_ms'][a])
                q['engine_ms'].append(row['engine_ms'][a])
                q['sensor_ms'].append(sum(v['ms'][0] for v in p))
                q['mask_ms'].append(sum(v['ms'][1] for v in p))
                q['all_observed'].append(row['joint'][a]=='observed')
                q['bytes'].append(sum(v.get('bytes',0) for v in p))
        for arm in ARMS:
            k=source+arm
            raw[k]=np.array([[len(b) for b in tick] for tick in per_box[k]])
            x[k]=raw[k] if source=='Q' else raw[k][::20]
            if source=='Q':
                continue
            q=perf[arm]
            perf[arm]={key:timing(v) for key,v in q.items() if key.endswith('_ms')}
            perf[arm].update(mask_bytes=sum(q['bytes']),observed_triplets=sum(q['all_observed']),
                             bundle_hz=1000/perf[arm]['bundle_ms']['mean'])
            listed=s.summaries[source][arm]
            assert [p['observations'] for p in listed]==raw[k].sum(axis=0).tolist()
        if source!='Q':
            speeds[source]=perf
    assert raw['PSE'].shape==old.shape==(2461,3)
    replay=dict(checked=old.size,mismatch=int((raw['PSE']!=old).sum()))
    summary={k:site(v,y,NAMES) for k,v in x.items()}
    assert summary['prior_D']['all']['ae']==226 and summary['prior_BN3']['all']['ae']==337
    assert summary['PSE']['all']['changes']==31
    diff={}
    for arm in ARMS:
        for src in 'PQ':
            k='R'+arm
            l=src+arm
            alt=per_box[l] if src=='Q' else per_box[l][::20]
            acc=Counter()
            for one,two in zip(per_box[k][::20],alt,strict=True):
                for a,b in zip(one,two,strict=True):
                    hits=g.match(g.bb(a,b),.5)
                    acc.update(panels=1,reference=len(a),alternate=len(b),matched=len(hits),
                               identical_count=int(len(a)==len(b)),
                               all_paired=int(len(a)==len(b)==len(hits)),
                               equal_count_incomplete=int(len(a)==len(b)>len(hits)))
            diff[l]=dict(acc,counts=paired(x[k],x[l],y))
    diff['BN3_vs_BN1']=paired(x['prior_BN3'],x['RBN'],y)
    for arm in ARMS:
        diff['full_P_to_R_'+arm]=dict(panel_counts_changed=int((raw['P'+arm]!=raw['R'+arm]).sum()),
                                       panels=int(old.size))
    return dict(scores=summary,speed=speeds,replay=replay,cube=cube(x,y,NAMES),perturbation=diff)


def points_eval(s):
    sys.path.insert(0,str(ROOT/'overlap_evidence'))
    import points
    refs=points.references()
    camera={p:int(c)-1 for c,q in refs.items() for p in q['all']}
    samples=[r for r in vm.source('site')[1] if r['review_key']]
    lookup={str(r['key']):o for r,o in zip(samples,s.rows('points'),strict=True)}
    assert len(lookup)==42
    scores={a:Counter() for a in ARMS}
    used=set()
    for point,frame,pts,_,label,*_ in points.evaluations(points.archive()):
        if label!='OCCUPIED':
            continue
        j=camera[point]
        row=lookup[str(frame)]
        used.add(frame)
        for a in ARMS:
            norm=(boxes(row['arms'][a][j])/[864,486,864,486]).tolist()
            scores[a]['positive']+=1
            for px in (12,20,30):
                hits,_=points.assignments(norm,refs[str(j+1)]['points'],'bottom'+str(px))
                scores[a]['near'+str(px)]+=int(point in hits)
    assert all(c['positive']==45 for c in scores.values())
    prior=read(ROOT/'reports/persistence-audit/metrics.json')['site']['points']['D']
    assert prior['near20']==38
    return dict(scores,frames_with_positive=len(used),prior_D={'near20':38,'positive':45})


def epfl_labels():
    pre='bounding_boxes_EPFL_cross/gt_files242_car/visible_frame/det_frame'
    result={}
    with ZipFile(fixed(HOME/'ParkingTemporalOverlap/public/multiclass_ground_truth.zip',
                 '3cf3ebe9c40762f69071110dffd8b63102fa7ba4254730af3ef66be45c45021d')) as z:
        for f in z.namelist():
            if f.startswith(pre) and f.endswith('.txt'):
                t,c=f[len(pre):-4].split('_cam')
                key=f'{int(c)}/{int(t)}'
                assert key not in result
                result[key]=np.array(z.read(f).split(),float).reshape(-1,4)
    return result


def labeled_records(s):
    sys.path.append(str(HOME/'ParkingVehicleMasks20261217/deps'))
    from registry import get_refs, photosig
    photos=public_rows()
    photosig(photos[:1818])
    refs=get_refs(photos[:1818])
    ep=epfl_labels()
    for photo,r in zip(photos,s.rows('public'),strict=True):
        name,key=photo['source'],photo['key']
        shape=photo['size'][::-1]
        ref=refs.get((name,key))
        if name=='epfl' and key in ep:
            yield name,r,shape,None,ep[key],None
        elif ref is not None:
            bounds=g.boxes_xyxy(ref['items'])
            keep=g.allowed(bounds,ref['zone'],False)
            labels=[item for item,ok in zip(ref['items'],keep,strict=True) if ok]
            yield name,r,shape,ref['zone'],bounds[keep],labels
        else:
            yield name,r,shape,None,None,None


def public_eval(s):
    totals=defaultdict(lambda:{a:Counter() for a in ARMS})
    missed=Counter()
    exchanged=defaultdict(Counter)
    for name,row,shape,zone,gt,labels in labeled_records(s):
        if gt is None:
            missed[name]+=1
            continue
        masks=None
        small=set()
        near=[]
        if labels is not None:
            masks=[g.polygon(it['segmentation'],shape) for it in labels]
            small={i for i,p in enumerate(masks) if p.area<32**2}
            near=np.argwhere(np.triu(g.bb(gt,gt,True)>=.10,1)).tolist()
        seen={}
        local={}
        for a in ARMS:
            pack=row['arms'][a][0]
            b=boxes(pack)
            keep=g.allowed(b,zone,False)
            pred=b[keep]
            local[a]=pred
            mm=None
            if a[0]=='S' and masks is not None:
                pred_masks=[g.blob(it,shape) for it,ok in zip(pack['m'],keep,strict=True) if ok]
                mm=g.overlaps(pred_masks,masks)
            seen[a]=add_photo(totals[name][a],len(pred),len(gt),g.bb(pred,gt),mm,small,near,g.match)
        diff=exchanged[name]
        for k,ea in seen['SE'].items():
            na=seen['SN'][k]
            diff[k+'_lost']+=len(ea-na)
            diff[k+'_gained']+=len(na-ea)
        d=abs(len(local['SN'])-len(gt))-abs(len(local['SE'])-len(gt))
        diff['ae_better']+=int(d<0)
        diff['ae_worse']+=int(d>0)
        # These are changes in one-to-one matches between prediction sets, not GT IDs.
        orig,alt=local['SE'],local['SN']
        joined=g.match(g.bb(orig,alt),.5)
        old_g=g.match(g.bb(orig,gt),.5)
        new_g=g.match(g.bb(alt,gt),.5)
        old_only=set(range(len(orig)))-set(joined)
        new_only=set(range(len(alt)))-set(joined.values())
        diff.update(se_only=len(old_only),se_only_annotated=len(old_only & set(old_g)),
                    sn_only=len(new_only),sn_only_annotated=len(new_only & set(new_g)))
    assert len(totals)==4
    ret={}
    for name,per in totals.items():
        ret[name]={k:public_score(acc) for k,acc in per.items()}
        ret[name]['not_scored']=missed[name]
        ret[name]['SE_to_SN']=exchanged[name]
        assert per['SE']['images']+missed[name]=={'cnr':1420,'pk_camera':256,'ndis':142,'epfl':726}[name]
    return ret


def save(doc):
    REPORT.mkdir(parents=True,exist_ok=True)
    (REPORT/'metrics.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False,
                                             default=lambda x:x.item())+'\n',encoding='utf8',newline='\n')
    for k,rows in {
        'field': [dict(source=key,split=part,**v) for key,res in doc['site'].items()
                  for part,v in {**res,**res['camera']}.items() if part!='camera'],
        'transfer': [dict(source=name,arm=a,**group[a]) for name,group in doc['public'].items() for a in ARMS],
    }.items():
        with (REPORT/(k+'.csv')).open('w',newline='',encoding='utf8') as f:
            out=csv.DictWriter(f,list(dict.fromkeys(key for row in rows for key in row)),lineterminator='\n')
            out.writeheader()
            out.writerows(rows)


def main():
    s=Sealed()
    print('lock validated',s.sha)
    info=local_inputs(s)
    print('paired field evaluation done')
    pts=points_eval(s)
    print('point evaluation done')
    public=public_eval(s)
    print('public evaluation done')
    gate=gates(info['scores'],pts,public,info['speed'],info['replay']['mismatch']==0)
    doc=dict(id='MHP01',prediction_sha256=s.sha,input_sha256=s.plan['inputs'],
             versions=s.plan['versions'],weights=s.plan['models'],settings=s.plan['params'],
             preparation={k:s.prep[k] for k in ('checked_anchor_panels','age_max_ms','difference','seconds')},
             costs={k:v for k,v in s.lock.items() if k.endswith(('_B','_s'))},
             site=info.pop('scores'),**info,points=pts,public=public,tracking=s.summaries,
             gates=gate,facility_unique=None,vehicle_id_accuracy=None,jetson=None)
    save(doc)
    print('aggregate SHA256',sha(REPORT/'metrics.json'))


if __name__=='__main__':
    main()
