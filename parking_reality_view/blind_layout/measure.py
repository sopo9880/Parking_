"""Score sealed layout estimates against real vehicle trajectories under simulated visibility."""
from collections import Counter, defaultdict
from itertools import combinations
import numpy as np
from layout import PAIRS, array, project, domains, inside, predict, SHAPE
from storage import ROOT, save, read, sha, code
from fit_only import BLIND, OUTPUT, FILES
from make_views import REFERENCE, load


def frac(a,b):
    return a/b if b else None


def percentiles(a):
    x=np.asarray(a,dtype=float)
    z=x[np.isfinite(x)]
    return dict(n=len(x),nonfinite=int(len(x)-len(z)),
         p50=float(np.percentile(z,50)) if len(z) else None,
         p95=float(np.percentile(z,95)) if len(z) else None)


def regression(pred,truth,temporal=True):
    p,t=np.array(pred,int),np.array(truth,int)
    e=p-t
    assert p.shape==t.shape
    out=dict(n=len(p),mae=float(np.abs(e).mean()),rmse=float(np.sqrt((e**2).mean())),
             bias=float(e.mean()),exact=int((e==0).sum()),within_one=int((np.abs(e)<=1).sum()),
             over=int((e>0).sum()),under=int((e<0).sum()),maximum=int(np.abs(e).max()),
             absolute_sum=int(np.abs(e).sum()),mse_sum=int((e**2).sum()))
    if temporal:
        dp,dt=np.diff(p),np.diff(t)
        def bucket(mask):
            return dict(n=int(mask.sum()),direction=int((mask&(np.sign(dp)==np.sign(dt))).sum()),
                 magnitude=int((mask&(dp==dt)).sum()),false_change=int((mask&(dt==0)&(dp!=0)).sum()))
        out['increase']=bucket(dt>0)
        out['decrease']=bucket(dt<0)
        out['steady']=bucket(dt==0)
    return out


def validate_groups(ids, pred):
    seen=set()
    total=sum(map(len,ids))
    all_ids=set().union(*ids)
    true_pairs=sum(len(set(ids[i])&set(ids[j])) for i,j in PAIRS)
    out=Counter(visible=len(all_ids),raw=total,expected_discount=total-len(all_ids),
        pair_opportunities=true_pairs,joined=pred['union'],conflicts=len(pred['conflicts']))
    assert total==pred['raw']
    out['accepted_groups']=len(pred['joins'])
    for group in pred['joins']:
        assert len({i for i,k in group})==len(group) and 2<=len(group)<=3
        assert not seen.intersection(map(tuple,group))
        seen.update(map(tuple,group))
        names=[ids[c][i] for c,i in group]
        out['correct_reductions']+=len(group)-len(set(names))
        out['incorrect_reductions']+=len(set(names))-1
        out['wrong_groups']+=int(len(set(names))!=1)
        for a,b in combinations(names,2):
            out['linked_pairs']+=1
            out['same_id']+=int(a==b)
            out['wrong_id']+=int(a!=b)
    out['missing_pairs']=true_pairs-out['same_id']
    out['missed_reductions']=out['expected_discount']-out['correct_reductions']
    err=pred['union']-len(all_ids)
    out['wrong_but_count_exact']=int(not err and out['incorrect_reductions']>0)
    out['any_complete']=int(not err and not out['incorrect_reductions'])
    out['zero_link_frames']=int(not pred['joins'])
    assert err==out['missed_reductions']-out['incorrect_reductions']
    assert 0<=out['missed_reductions'] and out['missing_pairs']>=0
    return out


def initialize(groups):
    reasons=Counter()
    info=Counter()
    for obs,models,ids in groups:
        for (a,b),model in zip(PAIRS,models,strict=True):
            reasons[model['reason']]+=1
            common=set(ids[a])&set(ids[b])
            info['possible_true_pairs']+=len(common)
            info['camera_pairs']+=1
            info['actually_disjoint']+=int(not common)
            info['actual_eight_or_more']+=int(len(common)>=8)
            if model['reason']!='proposed':
                continue
            goodness=[ids[a][i]==ids[b][j] for i,j in model['pairs']]
            info['supported']+=1
            info['on_disjoint']+=int(not common)
            info['support_links']+=len(goodness)
            info['correct_support']+=sum(goodness)
            info['wrong_support']+=len(goodness)-sum(goodness)
            info['includes_wrong']+=int(not all(goodness))
    return dict(reasons=dict(reasons),totals=dict(info))


def summary(rows,dynamic):
    s=Counter()
    for row in rows:
        s.update(row)
    for k in ('correct_reductions','incorrect_reductions','same_id','wrong_id','linked_pairs','wrong_groups'):
        s.setdefault(k,0)
    return dict(counts=dict(s),pair_precision=frac(s['same_id'],s['linked_pairs']),
          pair_recall=frac(s['same_id'],s['pair_opportunities']),
          baseline=regression([r['raw'] for r in rows],[r['visible'] for r in rows],dynamic),
          grouped=regression([r['joined'] for r in rows],[r['visible'] for r in rows],dynamic))


def new_targets(views, models, frames, perfect, ideal_truth):
    """Only IDs in motion, absent from that pair's fit, inside both image footprints."""
    domain=domains(views[0],models)
    support=[]
    for (a,b),m in zip(PAIRS,models):
        support.append({frames[0]['ids'][cam][idx] for i,j in m.get('pairs',[]) for cam,idx in ((a,i),(b,j))})
    present_at_start=set().union(*frames[0]['ids'])
    stats=Counter()
    ids_possible=set()
    ids_evaluated=set()
    ids_late=set()
    observed, ground, meters, held = [],[],[],[]
    for f,x,target,ideal in zip(frames[1:],views[1:],perfect[1:],ideal_truth['frames'][1:],strict=True):
        assert f['time']==ideal['time']
        moving=set(f['moving'])
        for z,(a,b) in enumerate(PAIRS):
            left,right=set(f['ids'][a]),set(f['ids'][b])
            test=sorted((moving & left & right)-support[z])
            stats['moving_not_used_pairs']+=len(test)
            ids_possible.update(test)
            if not test or domain[z] is None:
                continue
            m=models[z]
            h=np.array(m['matrix'])
            poly_a,poly_b=domain[z]
            ia,ib=([f['ids'][q].index(i) for i in test] for q in (a,b))
            pa,pb=array(x[a])[ia],array(x[b])[ib]
            ok=inside(pa,poly_a)&inside(pb,poly_b)
            if not ok.any():
                continue
            stats['eligible_pairs']+=int(ok.sum())
            nodes=[i for i,yes in zip(test,ok) if yes]
            ids_evaluated.update(nodes)
            ids_late.update(set(nodes)-present_at_start)
            ga,gb=(array(target[q])[[ideal['ids'][q].index(i) for i in nodes]] for q in (a,b))
            ha,hb=(np.array(ideal_truth['matrices'][q]) for q in (a,b))
            for tr,src,dst,src_ground,dst_ground,cam in (
                    (h,pa[ok],pb[ok],ga,gb,hb),
                    (np.linalg.inv(h),pb[ok],pa[ok],gb,ga,ha)):
                q=project(tr,src)
                err=np.linalg.norm(q-dst,axis=1)/SHAPE[0]
                observed.extend(err.tolist())
                # Two separate questions: quality of the plane, and of its input proxy.
                geom=np.linalg.norm(project(tr,src_ground)-dst_ground,axis=1)/SHAPE[0]
                ground.extend(geom.tolist())
                inv=np.linalg.inv(cam)
                true=project(inv,dst_ground)
                transferred=project(inv,q)
                meters.extend(np.linalg.norm(transferred-true,axis=1).tolist())
                held.extend([float(e) for e,i in zip(err,nodes) if i not in present_at_start])
    return dict(pair_observations=stats['moving_not_used_pairs'], inside_pair_observations=stats['eligible_pairs'],
             possible_distinct=len(ids_possible), evaluated_distinct=len(ids_evaluated),unseen_initial_distinct=len(ids_late),
             bidirectional_fraction_of_width=percentiles(observed),
             homography_only_fraction_of_width=percentiles(ground),
             projection_error_meters=percentiles(meters),
             unseen_initial_fraction_of_width=percentiles(held))


def seal():
    v=read(ROOT/'views.json')
    fit=read(ROOT/'layout-seal.json')
    assert v['file_sha256']==sha(BLIND)==fit['source']
    assert v['evaluation_sha256']==sha(REFERENCE)
    assert fit['outputs']==sha(OUTPUT) and fit['code']==code(*FILES)
    assert v['code']==code('storage.py','make_views.py','optics.py')
    return fit


def gate(results):
    no_false=not results['static']['disjoint']['counts']['linked_pairs']
    verdict={}
    for i,s in results['dynamic'].items():
        x=s['bottom']
        location=x['moving']
        geo=location['bidirectional_fraction_of_width']
        verdict[i]=dict(lower_mae=x['grouped']['mae']<x['baseline']['mae'],
                      no_wrong=not x['counts']['wrong_groups'],
                      half_recall=x['pair_recall'] is not None and x['pair_recall']>=.5,
                      at_least_five=location['evaluated_distinct']>=5,
                      p95=geo['p95'] is not None and geo['p95']<=.05 and not geo['nonfinite'])
    return dict(no_disjoint_errors=no_false,scenes=verdict,
                pass_all=bool(verdict) and no_false and all(all(v.values()) for v in verdict.values()))


def run():
    locked=seal()
    xs=load(BLIND)
    truth=load(REFERENCE)
    trials=read(OUTPUT)
    assert xs.keys()==truth.keys()==trials.keys()
    ideal={(g['clip'],g['dynamic']):k for k,g in truth.items() if g['mode']=='ideal'}
    static_records=defaultdict(list)
    summary_by_clip={}
    initial=defaultdict(list)
    for k,tx in truth.items():
        scene,mode,dynamic=tx['clip'],tx['mode'],tx['dynamic']
        out=trials[k]
        xs0=xs[k][0]
        models=out['models']
        init=(xs0,models,tx['frames'][0]['ids'])
        domain=domains(xs0,models)
        rows=[]
        for obs,frame,pred in zip(xs[k],tx['frames'],out['frames'],strict=True):
            assert [len(v) for v in obs]==[len(v) for v in frame['ids']]
            assert predict(obs,models,domain)==pred
            row=validate_groups(frame['ids'],pred)
            row['out_of_all_three']=frame['count']-row['visible']
            assert row['out_of_all_three']>=0
            rows.append(row)
        if dynamic:
            k0=ideal[scene,True]
            measured=new_targets(xs[k],models,tx['frames'],xs[k0],truth[k0])
            info=summary(rows[1:],True)
            info.update(fit=initialize([init]),moving=measured)
            summary_by_clip.setdefault(str(scene),{})[mode]=info
        else:
            assert len(rows)==1
            static_records[mode].extend(rows)
            initial[mode].append(init)
    levels={k:dict(**summary(v,False),fit=initialize(initial[k])) for k,v in static_records.items()}
    result=dict(static=levels,dynamic=summary_by_clip,sealed=locked['outputs'],score_code=code('measure.py'))
    result.update(gate=gate(result))
    save(ROOT/'result.json',result)
    for k,v in levels.items():
        print(k,v['fit']['totals'],v['baseline']['mae'],v['grouped']['mae'])
    for i,s in summary_by_clip.items():
        print(i,[(m,t['counts']['same_id'],t['counts']['wrong_id'],
             t['moving']['evaluated_distinct']) for m,t in s.items()])
    print(result['gate'])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run()
