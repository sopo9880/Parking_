"""Evaluation only. Load through after_lock() in evaluate_ive.py."""
from collections import Counter, defaultdict
import importlib.util
import sys
from records import (ROOT,PRIOR,NAMES,HOME,vm,np,sha,read,fixed,union)
from rules import ARMS,per_image,variants
import score as old
import geometry as g
from metrics import site,paired,timing


def parts(locked,source):
    prev,raw,final=locked
    for v,c in zip(union(source,raw,prev),final.rows(source),strict=True):
        assert v['i']==c['i'] and v['key']==c['key']
        yield v['i'],v['key'],v['hw'],list(zip(per_image(v),c['out'],strict=True))


def imported(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tww_data():
    area=HOME/'ParkingTriwindowWitnessTWW01'
    v=read(fixed(area/'predictions.json',read(area/'sealed.json')['sha256']))
    rows=sorted([a for a in v['site'] if a['idx']==0],key=lambda a:a['grid'])
    assert len(rows)==124
    return imported('tww_ive',ROOT/'triwindow_witness/kernel.py'),v['anchor'],rows


def focus52(state,k,armdata,matched):
    kernel,anchor,prior=state
    row=prior[k]
    assert row['grid']==20*k
    test={a:old.boxes(p) for a,p in armdata.items()}
    parent=np.array(row['D'],float).reshape(-1,6)
    # Keep the old anchor in its frame of reference. Every comparison uses absolute XYXY.
    assert parent[:,2].max(initial=0)>1 and max(anchor[:4])>1
    def six(a):
        return np.array(armdata[a]['b'],float).reshape(-1,6)
    for a in ARMS:
        v=six(a)
        d=kernel.distinct(anchor,parent,v,v,[(j,j)for j in range(len(v))])
        matched[a].update(frames=1,small=int(d['full']),large=int(d['parent']),both_positions=int(d['pair']))
    x,h=six('X'),six('H')
    combo=kernel.distinct(anchor,parent,x,h,kernel.pairs(test['X'],test['H'],.50))
    hist=kernel.distinct(anchor,parent,row['F'],row['Z'],row['links'])
    for name,m in [('x_and_h',combo),('previous',hist)]:
        matched[name].update(frames=1,small=int(m['both']),large=int(m['parent']),both_positions=int(m['pair']))


def changes(c,packs,d,hw):
    se,sn=packs['SE'],packs['SN']
    a,b=old.boxes(se),old.boxes(sn)
    same=list(g.match(g.bb(a,b),.5).values())
    extras=sorted(set(range(len(b)))-set(same))
    overlap=g.bb(b[extras],b[same],True)
    box=g.bb(b[extras],b[same])
    masks=[g.blob(item,hw) for item in sn['m']]
    sim=g.overlaps(masks,masks)
    decisions={(i,j):(why,drop) for i,j,_,_,why,drop in d['pairs']}
    found=False
    for t,i in enumerate(extras):
        opts=np.flatnonzero(overlap[t]>=.75)
        if not opts.size:
            continue
        pos=max(opts,key=lambda j:box[t,j])
        j=same[pos]
        if box[t,pos]>.60 or sn['b'][i][5]!=sn['b'][j][5] or sim[i,j]<=.60:
            continue
        found=True
        reason,drop=decisions[tuple(sorted((i,j)))]
        c.update(candidates=1)
        c[reason]+=1
        for arm in 'MV':
            c[arm+'_removed']+=int(i not in d['idx'][arm] or j not in d['idx'][arm])
        c['dropped_new_box']+=int(drop==i)
        c['dropped_old_box']+=int(drop==j)
    c['times']+=int(found)


def score_field(locked,y,old_x):
    study=tww_data()
    previous=read(ROOT/'reports/matched-heads/metrics.json')
    check=read(ROOT/'reports/matched-heads/diagnostic.json')
    assert previous['prediction_sha256']==locked[0].sha
    stats=dict()
    witness=defaultdict(Counter)
    for source in 'RP':
        x={a:[] for a in ARMS}
        summary={k:Counter()for k in NAMES}
        cue_counts={k:Counter()for k in NAMES}
        fixed78={k:Counter() for k in NAMES}
        times=defaultdict(list)
        for i,key,hw,batch in parts(locked,source):
            assert len(batch)==3
            if source=='R':
                for a in ('SE','SN','X','H'):
                    times[a].append(sum(sum(q[a]['ms']) for q,d in batch))
                times['resolve'].append(sum(sum(d['ms']) for q,d in batch))
                times['resolve_core'].append(sum(sum(d['ms'][1:]) for q,d in batch))
                times['sum_serial'].append(sum(times[k][-1] for k in ('SE','SN','X','H','resolve')))
            one={a:[] for a in ARMS}
            for cam,(p,d) in zip(NAMES,batch,strict=True):
                all_out=variants(p,d['idx'])
                for a in ARMS:
                    one[a].append(len(all_out[a]['b']))
                c=summary[cam]
                c.update(times=1,observations=len(p['SN']['b']),hot=sum(int(z[3]) for z in d['pairs']),
                         removed_M=one['A'][-1]-one['M'][-1],removed_V=one['A'][-1]-one['V'][-1],
                         added_S=one['S'][-1]-one['V'][-1],added_U=one['U'][-1]-one['V'][-1])
                for _,_,_,hot,reason,_ in d['pairs']:
                    if hot:
                        c['hot_'+reason]+=1
                if key%20==0:
                    changes(fixed78[cam],p,d,hw)
                    added=set(d['idx']['S'])-set(d['idx']['V'])
                    for ix,cue in d['cues']:
                        if ix in added:
                            cue_counts[cam][str(cue)]+=1
                    if cam==NAMES[0] and key//20>=72 and source=='R':
                        focus52(study,key//20,all_out,witness)
            for a in ARMS:
                x[a].append(one[a])
        arr={a:np.array(v) for a,v in x.items()}
        scored={a:(v[::20] if source=='R' else v) for a,v in arr.items()}
        assert all(v.shape==(124,3) for v in scored.values())
        tables={a:site(v,y,NAMES) for a,v in scored.items()}
        flow={a:dict(changes_2Hz=int((np.diff(v,axis=0)!=0).sum()),
                     absolute_variation=int(np.abs(np.diff(v,axis=0)).sum()),
                     panel_transitions=int(v.size-3)) for a,v in arr.items()} if source=='R' else None
        for arm,prior in [('A','SN'),('SE','SE')]:
            assert tables[arm]==previous['site'][source+prior]
        for cam in NAMES:
            ex=check['pair_overlap'][source+'S'][cam]
            assert fixed78[cam]['candidates']==ex.get('exception_boxes',0)
            assert fixed78[cam]['times']==ex.get('exception_frames',0)
        shifts={}
        for a,b in [('A','V'),('A','M'),('V','S'),('V','B'),('V','U'),('A','S'),('X','H')]:
            shifts[a+'_'+b]={name:paired(scored[a][:,j],scored[b][:,j],y[:,j]) for j,name in enumerate(NAMES)}
        stats[source]=dict(scores=tables,all_ticks=summary,variation=flow,old_overlap=fixed78,
                           paired=shifts,new_cue_codes=cue_counts,timing_ms={a:timing(v)for a,v in times.items()})
    assert witness['previous']['both_positions']==0 and witness['previous']['frames']==52
    stats['tww52']=witness
    stats['prior_D']=site(old_x['prior_D'],y,NAMES)
    stats['prior_BN']=previous['site']['RBN']
    return stats


def point_eval(locked):
    sys.path.insert(0,str(ROOT/'overlap_evidence'))
    import points
    refs=points.references()
    cam={p:int(c)-1 for c,q in refs.items() for p in q['all']}
    rows=[r for r in vm.source('site')[1] if r['review_key']]
    lookup={str(rows[i]['key']):b for i,_,_,b in parts(locked,'points')}
    assert len(lookup)==42
    totals={k:Counter() for k in ARMS}
    by_cam={key:{a:Counter() for a in ARMS} for key in NAMES}
    for point,frame,_,_,label,*_ in points.evaluations(points.archive()):
        if label!='OCCUPIED':
            continue
        j=cam[point]
        p,d=lookup[str(frame)][j]
        for a,pack in variants(p,d['idx']).items():
            norm=(old.boxes(pack)/[864,486,864,486]).tolist()
            totals[a]['positive']+=1
            by_cam[NAMES[j]][a]['positive']+=1
            for px in (12,20,30):
                hits,_=points.assignments(norm,refs[str(j+1)]['points'],'bottom'+str(px))
                hit=int(point in hits)
                totals[a]['near'+str(px)]+=hit
                by_cam[NAMES[j]][a]['near'+str(px)]+=hit
    assert totals['A']['near20']==36 and all(x['positive']==45 for x in totals.values())
    return dict(all=totals,camera=by_cam)
