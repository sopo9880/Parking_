"""Evaluate fixed detections against public references. Run only after freeze.py has sealed all methods."""
from settings_local import (STORE,BASE,METHODS,np,save,read,checked,sha,hashes)
from head_control import PANEL
from capture import files
from freeze import verify as verify_lock,records,LOCK,tick
from scoring import audit,report,rate
from collections import Counter,defaultdict
from pathlib import PurePosixPath
import json
from pklot import load as split_data,subset_targets,metadata

REF='old'
CONTROLS=(*PANEL,'car')
NAME='public-result.json'


def pklot_refs():
    wanted=defaultdict(set)
    for r in split_data()[0]:
        if r['split']!='train':
            wanted[r['source']].add(int(r['key']))
    result={}
    for name,ids in wanted.items():
        labels=subset_targets(name,ids)
        for r in metadata(name):
            if r['id'] in ids:
                x,y,w,h=r['annotationsRectangle']
                result[str(r['id'])]=(name,'-'.join(map(str,r['date'])),
                    np.array([x,y,x+w,y+h]),np.array(labels[r['id']],float).reshape(-1,4))
    assert len(result)==384
    return result


def references():
    from rate import public_labels
    from inputs import ROOT
    from annotations import release
    from verify import open_seal
    pk=pklot_refs()
    cnr,epfl=public_labels()
    ndis,_=release(open_seal()[2])
    after=read(checked(ROOT/'scored-local.json',read(ROOT/'metrics.json')['scored_sha256']))
    local={p['key']:p['parts']['local_labels'] for p in after if ndis[p['key']].has_instances}
    assert len(local)==142
    return pk,cnr,epfl,ndis,local


def references_for(row,refs):
    pk,cnr,epfl,ndis,local=refs
    key=row['key']
    name=row['source']
    if name=='cnr':
        cam,day,_=tick(key)
        if tick(key) not in cnr:
            return
        window,labels=cnr[tick(key)]
        size=[1000,750,1000,750]
        yield 'cnr',str(cam),day,labels*size,window*size,'center',None
        yield 'cnr_full',str(cam),day,labels*size,window*size,'full',None
    if name=='epfl':
        cam,frame=key.split('/')
        yield name,cam,frame,epfl.get(key,np.empty((0,4))),None,None,None
        if key in epfl:
            yield 'epfl_file',cam,frame,epfl[key],None,None,None
    if name.startswith('pk'):
        cam,day,window,labels=pk[key]
        yield name,cam,day,labels,window,'center',None
    if name=='ndis':
        entry=ndis[key]
        prefix=PurePosixPath(key).stem.split('_')[0]
        yield 'ndis_all',prefix,'-',entry.count,None,None,None
        if entry.has_instances:
            hits=set(v for part in local[key] for v in part.values())
            missing=set(range(entry.count))-hits
            yield name,prefix,'-',np.array(entry.boxes).reshape(-1,4),None,None,missing
        else:
            yield 'ndis_count_only',prefix,'-',entry.count,None,None,None


def data():
    from instance_audit import allowed
    from measure import match
    refs=references()
    archive=read(files('public')[2])
    audit_old=defaultdict(Counter)
    per_image=defaultdict(list)
    held=defaultdict(Counter)
    details=[]
    for pair in zip(*(records(m,'public') for m in PANEL),strict=True):
        meta=pair[0][0]
        assert all(r==meta for r,v in pair)
        ds=meta['source']
        key=meta['key']
        full={m:np.array(z['det'][0],float).reshape(-1,6) for m,(_,z) in zip(PANEL,pair,strict=True)}
        full['car']=full['A'][full['A'][:,5]==2]
        if not ds.startswith('pk'):
            a=full['A']
            full[REF]=old=np.array(archive[ds+'/'+key],float).reshape(-1,6)
            equal=len(a)==len(old)
            identical=equal and np.allclose(a,old,atol=1e-5,rtol=0)
            audit_old[ds].update(n=1,equal_counts=int(equal),ordered_equal=int(identical),
                                 old=len(old),rerun=len(a))
        for target,cam,day,gt,rect,rule,lost_pieces in references_for(meta,refs):
            result={}
            base=None
            if rect is not None:
                gt=gt[allowed(gt,rect,rule)]
            if lost_pieces is not None:
                old_ids=set(match(full[REF][:,:4],gt).values())
                blind=lost_pieces-old_ids
                held['ndis'].update(annotated=len(gt),lost_in_slices=len(lost_pieces),
                                     blind=len(blind),old_tp=len(old_ids))
            else:
                blind=None
            hit_sets={}
            for m,out in full.items():
                boxes=out[:,:4]
                if rect is not None:
                    boxes=boxes[allowed(boxes,rect,rule)]
                if isinstance(gt,(int,np.integer)):
                    result[m]=dict(pred=len(boxes),gt=int(gt))
                else:
                    row,ids=audit(boxes,gt,meta['size'],base,blind)
                    if m=='A':
                        base=ids
                    row['outside']=len(out)-len(boxes)
                    result[m]=row
                    hit_sets[m]=sorted(ids)
            if blind is not None:
                details.append(dict(key=key,blind=sorted(blind),hits=hit_sets))
            per_image[target].append(dict(unit=cam,block=day,**result))
    assert held['ndis']==dict(annotated=3302,lost_in_slices=826,blind=667,old_tp=2284)
    save(STORE/'blind-private.json',details)
    return per_image,audit_old,held


def gates(groups):
    def small(m):
        return sum(groups[n][m]['small_tp'] for n in ('cnr','ndis'))/sum(groups[n][m]['small_n'] for n in ('cnr','ndis'))
    pools={}
    for m in METHODS[1:]:
        checks={}
        portability={}
        for ds in ('cnr','ndis'):
            a,b=groups[ds]['A'],groups[ds][m]
            checks[ds+'_mae']=b['mae']<=a['mae']*.90
            checks[ds+'_f1']=b['f1']>a['f1']
            checks[ds+'_precision']=b['precision']>=a['precision']-.02
        checks['small_recall']=small(m)>small('A')
        checks['blind_minus_loss']=groups['ndis'][m]['blind_recovered']>groups['ndis'][m]['lost']
        for ds in ('epfl','pk_camera'):
            a,b=groups[ds]['A'],groups[ds][m]
            portability[ds+'_mae']=b['mae']<=a['mae']*1.05
            portability[ds+'_f1']=b['f1']>=a['f1']-.01
        pools[m]=dict(checks=checks,robustness=portability,detection=all(checks.values()),
                      portable=all(portability.values()),small_recall=small(m),
                      average_f1=np.mean([groups[k][m]['f1'] for k in ('cnr','ndis','pk_camera')]))
    accepted=[m for m,v in pools.items() if v['detection'] and v['portable']]
    return dict(by_method=pools,baseline_small_recall=small('A'),eligible=accepted,
                first=max(accepted,key=lambda m:pools[m]['average_f1']) if accepted else None)


def grade():
    verify_lock()
    rows,old,proof=data()
    grouped={}
    units={}
    for ds,samples in rows.items():
        modes=[k for k in (*CONTROLS,REF) if k in samples[0]]
        grouped[ds]={m:report(samples,m) for m in modes}
        if ds in ('cnr','epfl','pk_time','ndis'):
            subjects=defaultdict(list)
            for s in samples:subjects[s['unit']].append(s)
            units[ds]={c:{m:report(sub,m) for m in modes} for c,sub in subjects.items()}
    assert (grouped['cnr'][REF]['n'],grouped['cnr'][REF]['reference'],grouped['cnr'][REF]['tp'])==(1407,35999,32015)
    assert grouped['epfl'][REF]['reference']==1874 and grouped['ndis'][REF]['tp']==2284
    extras=save(STORE/'per-image-private.json',rows)
    score=dict(parent=sha(LOCK),code=hashes('detector_score.py','scoring.py'),metrics=grouped,
               public_units=units,archive_check=old,proof=proof,decisions=gates(grouped),private=extras)
    save(STORE/NAME,score,True)
    for k in ['pk_time','pk_camera','cnr','ndis','epfl']:
        print(k,[(m,round(s['mae'],3),round(s['f1'],4),s['joint']) for m,s in grouped[k].items()],flush=True)
    print('Eligible',score['decisions']['eligible'],flush=True)


if __name__=='__main__':
    grade()
