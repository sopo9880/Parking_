"""Post-hoc error mechanisms. No union of detections, model selection or field tuning here."""
from collections import Counter,defaultdict
from settings_local import (STORE,BASE,save,read,hashes,sha,checked,METHODS,np)
from head_control import PANEL
from freeze import verify,records,LOCK
from scoring import rate
from detector_score import report


def paired(scenes):
    # Same view/identifier can recur. Drop one whole camera, prefix or date at a time.
    result={}
    for ds in ['cnr','ndis','epfl','pk_camera','pk_time']:
        samples=scenes[ds]
        strata={}
        for field in (['unit','block'] if ds=='cnr' else ['block'] if ds.startswith('pk_') else ['unit']):
            parts=defaultdict(list)
            for r in samples:parts[r[field]].append(r)
            if len(parts)<2:continue
            def sums(items,m):
                t=Counter()
                for x in items:
                    z=x[m]
                    t.update(n=1,absolute=abs(z['gt']-z['pred']),tp=z['tp'],n_box=z['gt']+z['pred'],
                             joint=z['joint'])
                return t
            baseline=sums(samples,'A')
            variants={}
            for m in PANEL[1:]:
                current=sums(samples,m)
                mae,delta,local=[],[],[]
                for group in parts.values():
                    a,b=sums(group,'A'),sums(group,m)
                    local.append((b['absolute']-a['absolute'])/a['n'])
                    y,z=baseline-a,current-b
                    mae.append((z['absolute']-y['absolute'])/y['n'])
                    delta.append(2*z['tp']/z['n_box']-2*y['tp']/y['n_box'])
                variants[m]=dict(groups=len(parts),smaller=sum(x<0 for x in local),larger=sum(x>0 for x in local),
                    tied=sum(x==0 for x in local),group_macro_delta_mae=np.mean(local),
                    drop_one_delta_mae=[min(mae),max(mae)],drop_one_delta_f1=[min(delta),max(delta)])
            strata[field]=variants
        result[ds]=strata
    return result


def ndis_cases(truth):
    from verify import open_seal
    from annotations import release
    from fuse import iou
    refs,_=release(open_seal()[2])
    cases={v['key']:v for v in read(STORE/'blind-private.json')}
    seen=Counter()
    groups=defaultdict(Counter)
    for combined in zip(*(records(m,'public') for m in PANEL),strict=True):
        meta=combined[0][0]
        k=meta['key']
        if meta['source']!='ndis' or k not in cases:continue
        assert all(w[0]==meta for w in combined)
        gt=np.array(refs[k].boxes).reshape(-1,4)
        active={m:set(cases[k]['hits'][m]) for m in PANEL}
        overlap={}
        for m,(_,r) in zip(PANEL,combined,strict=True):
            b=np.array(r['det'][0]).reshape(-1,6)[:,:4]
            overlap[m]=iou(b,gt).max(0,initial=0)
        w,h=meta['size']
        for i in cases[k]['blind']:
            x0,y0,x1,y1=gt[i]
            a=(x1-x0)*(y1-y0)*(864/max(w,h))**2
            size='small' if a<32**2 else 'medium' if a<96**2 else 'large'
            edge='edge' if (x0<=.01*w or x1>=.99*w or y0<=.01*h or y1>=.99*h) else 'interior'
            targets=[m for m in METHODS if i in active[m]]
            seen[len(targets)]+=1
            assert 'A' not in targets
            for category in [size,edge,'all']:
                agg=groups[category]
                agg['n']+=1
                agg['no_primary_hit']+=int(not targets)
                agg['no_hit_including_control']+=int(not targets and i not in active['B_NMS'])
                for m in PANEL:
                    row='hit' if i in active[m] else ('conflict' if overlap[m][i]>=.5 else
                        'overlap_under_half' if overlap[m][i]>=.1 else 'little_overlap')
                    agg[m+'_'+row]+=1
    assert sum(seen.values())==667 and groups['all']['A_hit']==0
    for name in ['small','medium','large','edge','interior']:
        for m in PANEL:
            groups[name].setdefault(m+'_hit',0)
    for m in PANEL:
        assert groups['all'][m+'_hit']==truth['ndis'][m]['blind_recovered']
        assert sum(groups['all'][m+'_'+t] for t in ('hit','conflict','overlap_under_half','little_overlap'))==667
    return dict(by_category=groups,n_main_hits=seen)


def previous(metrics):
    src=BASE/'reports'/'position-preservation'
    info=read(src/'metrics.json')['totals']
    records={}
    for target,key in [('cnr','cnr_center'),('ndis','ndis_position'),('epfl','epfl_all')]:
        old=metrics[target]['old']
        for field in ['n','absolute','reference','exact','displayed']:
            assert old[field]==info[key]['A'][field]
        for field in ['tp','joint','fp','fn']:
            assert old[field]==info[key]['A']['positions'][field]
        b=info[key]['B']
        p=b['positions']
        records[target]=dict(n=b['n'],mae=b['mae'],joint=p['free_joint'],exact=b['exact'],
                     tp=p['free_tp'],f1=2*p['free_tp']/(b['displayed']+b['reference']),
                     precision=p['free_tp']/b['displayed'],recall=p['free_tp']/b['reference'],
                     protected_f1=p['f1'],protected_joint=p['joint'])
    return records


def run():
    verify()
    ds=read(STORE/'public-result.json')
    groups=ds['metrics']
    assert ds['parent']==sha(LOCK)
    rows=read(checked(STORE/'per-image-private.json',ds['private']))
    blind=ndis_cases(groups)
    controls=previous(groups)
    ep=defaultdict(dict)
    for m in PANEL:
        a,b=groups['epfl'][m],groups['epfl_file'][m]
        assert a['n']-b['n']==77 and a['reference']==b['reference']
        cams=ds['public_units']['epfl']
        largest=max(cams,key=lambda v:cams[v][m]['fp'])
        ep[m]=dict(no_file=a['n']-b['n'],unmatched_no_file=a['fp']-b['fp'],fp_in_files=b['fp'],
                   largest_camera=largest,largest_unmatched=cams[largest][m]['fp'],
                   unmatched=a['fp'],file_mae=b['mae'],all_mae=a['mae'])
    stats=dict(parent=ds['parent'],code=hashes('evidence.py'),drop=paired(rows),blind=blind,
               previous_tiles=controls,epfl=ep)
    save(STORE/'evidence-result.json',stats,True)
    print('Still undetected among 667 by all main models',blind['by_category']['all']['no_primary_hit'])


if __name__=='__main__':
    run()
