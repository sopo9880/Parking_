"""Post hoc, read only. Classify count differences without using new ground truth or moving any threshold."""
from collections import Counter
import json
from score import boxes, historical, labeled_records
from lab import ARMS, REPORT, np, read, sha
from sealed import Sealed
import geometry as g


def containment(c,left,right,hw,zone=None,labels=None,ref_count=None):
    """An added NMS box vs spatially retained NMS boxes. No suppression or label feedback."""
    pre,v=boxes(left),boxes(right)
    pre=pre[g.allowed(pre,zone,False)]
    ids=np.flatnonzero(g.allowed(v,zone,False)).tolist()
    v=v[ids]
    b=g.match(g.bb(pre,v),.50)
    same=list(b.values())
    extra=sorted(set(range(len(v)))-set(same))
    c['added']+=len(extra)
    if not extra or not same:
        return
    cover=g.bb(v[extra],v[same],True)
    iou=g.bb(v[extra],v[same])
    if labels is not None:
        matched=g.match(g.bb(v,labels),.50)
    conflict=0
    for z,i in enumerate(extra):
        cols=np.flatnonzero(cover[z]>=.75)
        if not cols.size:
            continue
        c['box75']+=1
        col=max(cols,key=lambda q:iou[z,q])
        j=same[col]
        diff=int(right['b'][ids[i]][5])!=int(right['b'][ids[j]][5])
        c['different_class']+=int(diff)
        c['iou_over60']+=int(iou[z,col]>.60)
        c['cross_class_iou_over60']+=int(diff and iou[z,col]>.60)
        if 'm' not in right:
            continue
        x,y=(g.blob(right['m'][ids[n]],hw) for n in (i,j))
        if min(x.area,y.area)==0:
            c['zero_mask']+=1
            continue
        inter=g.intersections([x],[y])[0,0]
        high=inter>=.75*min(x.area,y.area)
        c['mask75']+=int(high)
        strict=inter>.60*(x.area+y.area-inter)
        c['mask_iou_over60']+=int(strict)
        if strict and not diff and iou[z,col]<=.60:
            conflict+=1
            if labels is not None:
                c['exception_both_annotated']+=int(i in matched and j in matched)
                c['exception_either_annotated']+=int(i in matched or j in matched)
        c['mask75_different_class']+=int(high and diff)
        if diff and high:
            pair=sorted(int(right['b'][ids[n]][5]) for n in (i,j))
            c['class_pair_'+'_'.join(map(str,pair))]+=1
        if labels is not None:
            both=i in matched and j in matched
            c['two_annotated']+=int(both)
            c['mask75_two_annotated']+=int(high and both)
            c['mask75_one_annotated']+=int(high and ((i in matched)!=(j in matched)))
            c['mask75_neither_annotated']+=int(high and not(i in matched or j in matched))
    if conflict:
        c['exception_boxes']+=int(conflict)
        c['exception_frames']+=1
        if ref_count is not None:
            c['exception_over']+=int(len(v)>ref_count)
            c['exception_exact']+=int(len(v)==ref_count)
            c['exception_worse']+=int(abs(len(v)-ref_count)>abs(len(pre)-ref_count))


def select(old,new):
    m=g.match(g.bb(old,new),.50)
    additions=[i for i in range(len(new)) if i not in m.values()]
    return new[additions],new[list(m.values())],len(old)-len(m)


def confirmed_overlap(left,right,minimum=False,cut=.50):
    return (g.bb(left,right,minimum)>=cut).any(axis=1)


def compare(x,u,y,j):
    """Summarize support. No link is carried to another time as a vehicle ID."""
    c=Counter()
    for t in range(0,len(x),20):
        before,after=x[t][j],u[t][j]
        old,new=len(before),len(after)
        extra,retained,lost=select(before,after)
        gt=y[t//20][j]
        delta=abs(new-gt)-abs(old-gt)
        c.update(only_new=len(extra),only_old=lost,net=new-old,
                 images_more=int(new>old),images_less=int(new<old),
                 improved=int(delta<0),worsened=int(delta>0),
                 loss=max(0,delta),gain=max(0,-delta),
                 increase_already_enough=max(0,new-old) if old>=gt else 0,
                 increase_across_gt=max(0,new-gt) if old<gt else 0,
                 over_loss_by_increase=int(delta>0 and new>old))
        if not len(extra):
            continue
        # Each extra box is compared with both the old set and retained NMS boxes.
        c['also_overlaps_old50']+=int(confirmed_overlap(extra,before).sum())
        c['also_overlaps_retained50']+=int(confirmed_overlap(extra,retained).sum())
        c['covers_retained75_of_smaller']+=int(confirmed_overlap(extra,retained,True,.75).sum())
        if t==0 or t==len(x)-1:
            continue
        for step in (1,10):
            neighbors=[t-step,t+step]
            across=[select(x[n][j],u[n][j])[0] for n in neighbors]
            k='half_s' if step==1 else 'five_s'
            supported=[confirmed_overlap(extra,u[n][j]) for n in neighbors]
            repeated=[confirmed_overlap(extra,a) for a in across]
            c[k+'_eligible']+=len(extra)
            c[k+'_both_nearby']+=int((supported[0]&supported[1]).sum())
            c[k+'_both_extra']+=int((repeated[0]&repeated[1]).sum())
        assert len(extra)-lost==new-old
    return c


def main():
    s=Sealed()
    ref=read(REPORT/'metrics.json')
    assert s.sha==ref['prediction_sha256']
    truth=historical()[0].tolist()
    result={}
    pairs={}
    for source in 'PR':
        stream={a:[] for a in ARMS}
        for m in 'SB':
            pairs[source+m]={k:Counter() for k in ref['site']['RSE']['camera']}
        for row in s.rows(source):
            for a,p in row['arms'].items():
                stream[a].append([boxes(v) for v in p])
            if row['tick']%20==0:
                for m in 'SB':
                    for j,c in enumerate(pairs[source+m].values()):
                        containment(c,row['arms'][m+'E'][j],row['arms'][m+'N'][j],(486,864),
                                    ref_count=truth[row['tick']//20][j])
        for m in 'SB':
            info=ref['cube']['edges']['head'][source+m+'E']['camera']
            per={}
            for j,key in enumerate(info):
                x,u=(stream[m+h] for h in 'EN')
                c=compare(x,u,truth,j)
                assert pairs[source+m][key]['box75']==c['covers_retained75_of_smaller']
                assert pairs[source+m][key]['added']==c['only_new']
                known=info[key]
                assert c['loss']-c['gain']==known['effect']
                assert c['net']==c['only_new']-c['only_old']==known['added']-known['removed']
                assert c['improved']==known['lower_error'] and c['worsened']==known['higher_error']
                assert c['half_s_both_extra']<=c['half_s_both_nearby']<=c['half_s_eligible']
                per[key]=c
            result[source+m]=per
    controls={}
    for name,row,hw,zone,gt,labels in labeled_records(s):
        if labels is None:
            continue
        c=controls.setdefault(name,Counter())
        containment(c,row['arms']['SE'][0],row['arms']['SN'][0],hw,zone,gt)
    for name,c in controls.items():
        assert c['added']==ref['public'][name]['SE_to_SN']['sn_only']
    (REPORT/'diagnostic.json').write_text(json.dumps(dict(metrics_sha256=sha(REPORT/'metrics.json'),
             scope='post_hoc_support_only',groups=result,pair_overlap=pairs,
             public_mask_controls=controls),indent=2)+'\n',encoding='utf8',newline='\n')
    for key,group in result.items():
        print(key,*['/'.join(str(v[m]) for m in ('only_new','only_old','also_overlaps_old50',
              'covers_retained75_of_smaller','five_s_eligible','five_s_both_nearby','five_s_both_extra',
              'images_more','worsened','loss','gain','increase_already_enough'))for v in group.values()])


if __name__=='__main__':
    main()
