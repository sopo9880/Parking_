"""Second calculations from local pins. Only aggregate integers, never media or tracks, leave the PC."""
from collections import Counter,defaultdict
import sys
import hashlib
import supply as io
from supply import OUT,read,sha,vm,np,decode
from compare import g,ARMS,policy,sets
from stages import aligned,scope,references,strip_patch,clipped
from evaluate_pd import export,ancestor,judgement
import audit as independent


def preflight():
    sealed=io.guard()
    report=read(OUT/'metrics.json')
    assert report['seal']==sha(io.SEALED) and report['run']==sealed['run']
    assert report['plan']==read(io.PLAN)
    assert report['decisions']==judgement(report['field'],report['positions'],report['public'])
    ancestor()
    return report


def validate_views(data,hw,i,tally):
    arr=[]
    for p,d,x,im in data:
        assert hashlib.sha256(im).hexdigest()==x['pixel']
        tally['images']+=1
        replay=x['result']
        idx=replay['idx']
        v=sets(p,d,x)
        assert len(x['T']['conditioned'])==len(p['SN']['b'])+len(p['H']['b'])
        assert len(idx['R'])==len(p['SN']['b'])-sum(q[-1] is not None for q in replay['representatives'])
        assert all(len(j)==len(set(j)) for j in idx.values())
        assert set(d['idx']['S'])<=set(idx['K'])
        assert set(idx['R'])<=set(idx['J'])
        assert not set(idx['R'])-set(d['idx']['A'])
        for k in ('N','T'):
            u=x[k]
            assert len(u['m'])==len(u['b'])<=100
            q=decode(u['rpn'],5)
            assert len(q)<=1000 and np.all((q[:,4]>=0)&(q[:,4]<=1))
            assert np.all(np.isfinite(q))
            assert np.all(np.isfinite(decode(u['raw'])))
            tally['decoded_views']+=1
            if 'audit' in u:
                a,b=u['audit']
                assert a==len(u['b'])
                tally.update(stock_trials=1,stock_vehicles=a,stock_pixel_differences=b)
        if i%25==0:
            assert replay==policy(p,d,x['T'],hw)
            tally['replayed']+=1
        arr.append(v)
    return arr


def check_counts(tally,truth,rows,d):
    for a,v in rows.items():
        s=d['field']['site'][a]
        independent.agreement(v,truth,s['all'])
        independent.agreement(v[:30],truth[:30],s['first30'])
        independent.agreement(v[30:],truth[30:],s['rest94'])
        for j,key in enumerate(io.NAMES):
            independent.agreement([[k[j]] for k in v],[[k[j]]for k in truth],s['camera'][key])
        tally['count_tables']+=6


def box_check(out,settings,hw,data,base,j,tally,covers):
    r=settings
    q=base.get((r['source'],r['key']))
    if q is None:
        return
    z=q['zone']
    gt=[]
    filt=[]
    for a in q['items']:
        x,y,w,h=a['bbox']
        rect=[x,y,x+w,y+h]
        if independent.center(rect,z):
            gt.append(rect)
            filt.append(a)
    for arm,p in data.items():
        ids=[i for i,b in enumerate(p['b'])if independent.center(b,z)]
        b=[p['b'][i][:4] for i in ids]
        box=independent.edges(b,gt)
        c=out[arm]
        c.update(truth=len(gt),pred=len(ids),images=1,ae=abs(len(ids)-len(gt)),
                 box50=independent.matched(box,.5),box75=independent.matched(box,.75))
        tally['box_tables']+=1
        if arm not in ('N','T'):
            continue
        rp=decode(p['rpn'],5)
        qc=independent.edges(rp[:,:4],gt)
        rc=independent.edges(decode(p['raw']),gt)
        covers[arm].update(reachable_rpn=int(np.any(qc>=.5,axis=0).sum()),
                          rpn_with_score=int(np.any(qc[rp[:,4]>.25]>=.5,axis=0).sum()),
                          regressed=int(np.any(rc>=.5,axis=0).sum()),
                          final_box_any=int(np.any(box>=.5,axis=0).sum()))
        if j%16==0:
            raw=[p['m'][i] for i in ids]
            score=independent.mask_sample(raw,filt,hw)
            ours=g.overlaps([g.blob(v,hw) for v in raw],[g.polygon(v['segmentation'],hw)for v in filt])
            assert np.allclose(score,ours,rtol=0,atol=1e-12)
            for thr in (.50,.75):
                assert independent.matched(score,thr)==len(g.match(ours,thr))
            tally['coco_mask_tables']+=1


def alt_partial(kind,r,hw,data,base,counts):
    from pycocotools import mask as coco
    q=base.get((r['source'],r['key']))
    if q is None:
        return
    crop=kind=='cut'
    h,w=(720,1280) if crop else hw
    if crop:
        y,end=r['crop']
        visible=np.zeros((h,1),np.uint8)
        visible[y:end]=1
    else:
        y=0
        visible=np.array([all(abs((i+.5)/w-k/6)>=1/48 for k in range(1,6))for i in range(w)],np.uint8)[None,:]
    refs=[]
    n_before=counts['partial']
    for item in q['items']:
        x,top,a,b=item['bbox']
        if not independent.center([x,top,x+a,top+b],q['zone']):
            continue
        zz=coco.merge(coco.frPyObjects(item['segmentation'],h,w))
        gt=coco.decode(zz)
        refs.append(coco.encode(np.asfortranarray(visible*gt)))
        counts['partial']+=int(coco.area(zz))<=4*int(coco.area(refs[-1]))<=3*int(coco.area(zz))
    gt,full_obj,zone=scope(r,base,(h,w),{})
    compact=([clipped(k,y,end)for k in full_obj] if crop else
             [strip_patch(k,io.ive.visible(w))for k in full_obj])
    targets=sum(a.area<=4*b.area<=3*a.area for a,b in zip(full_obj,compact,strict=True))
    assert targets==counts['partial']-n_before
    fast=aligned({k:data[k]for k in ('N','T')},hw,None if crop else zone,gt,compact,
                 None if crop else io.ive.visible(w),y)
    for arm in ('N','T'):
        pred=[]
        for b,packed in zip(data[arm]['b'],data[arm]['m'],strict=True):
            if not crop and not independent.center(b,q['zone']):
                continue
            full=np.zeros((h,w),np.uint8)
            full[y:y+hw[0]]=vm.canvas(packed,hw)
            pred.append(coco.encode(np.asfortranarray(visible*full)))
        if pred and refs:
            sim=coco.iou(pred,refs,[0]*len(refs))
            # In these controls a fully hidden prediction has no IoU support.
            assert np.allclose(fast[arm][2],sim,atol=1e-12,rtol=0)
        else:
            assert fast[arm][2].size==0
        counts['arms']+=1


def validate():
    d=preflight()
    refs=io.parents()
    tally=Counter()
    counts=defaultdict(list)
    sys.path.append(str(io.HOME/'ParkingVehicleMasks20261217/deps'))
    from registry import get_refs
    inventory=io.public_rows()[:1818]
    targets=get_refs(inventory)
    edge=io.inventory()
    extra=io.read(io.FRESH)['images']
    lists=dict(public=inventory,strips=inventory,whole=edge,cut=edge,new=extra)
    new_gt=references(extra)
    edge_gt=references(edge)
    labels=dict(public=targets,strips=targets,whole=edge_gt,cut=edge_gt,new=new_gt)
    for kind,n in io.LENGTHS.items():
        confirm=defaultdict(Counter)
        prop=defaultdict(Counter)
        clip=Counter()
        for j,key,hw,batch in io.rows(kind,refs,True):
            packed=validate_views(batch,hw,j,tally)
            if kind=='R':
                for arm in ARMS:
                    counts[arm].append([len(s[arm]['b']) for s in packed])
            if kind in ('public','new','whole'):
                box_check(confirm,lists[kind][key],hw,packed[0],labels[kind],j,tally,prop)
            if kind in ('strips','cut') and j%96==0:
                alt_partial(kind,lists[kind][key],hw,packed[0],labels[kind],clip)
        assert j+1==n
        if kind in ('public','new','whole'):
            output=d['public'][kind]
            for arm,v in confirm.items():
                for f,q in v.items():
                    assert q==output['original']['pool'][arm][f],(kind,arm,f)
            for arm in ('N','T'):
                for k,x in prop[arm].items():
                    r=sum(output['stages'][cat][arm][k]for cat in ('small','others'))
                    assert r==x,(arm,kind,k,r,x)
                    tally['proposal_stage_totals']+=1
        tally['covered_mask_tables']+=clip['arms']
        print(kind,'checked',n,flush=True)
    assert tally['images']==sum(v*(3 if k in ('R','points') else 1) for k,v in io.LENGTHS.items())
    assert tally['decoded_views']==2*tally['images']
    y,_,old=independent.historical()
    counts['D']=old['prior_D'].tolist()
    check_counts(tally,y.tolist(),counts,d)
    export(OUT/'checks.json',dict(metrics=sha(OUT/'metrics.json'),checks=tally))
    print('passed',dict(tally),flush=True)


if __name__=='__main__':
    validate()
