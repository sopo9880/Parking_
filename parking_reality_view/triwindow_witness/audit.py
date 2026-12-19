"""Public algebra checks, plus local independent box matching/counters when requested."""
import csv,hashlib,json,sys
from pathlib import Path
from collections import Counter,defaultdict
H=Path(__file__).resolve().parent;R=H.parents[0]/'reports/triwindow-witness';A=('B','D','F','Z','L','W')
def j(path):return json.loads(path.read_bytes())
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def public():
    a=j(R/'aggregate.json')
    for phase,row in a['site'].items():
        n=124 if phase=='all' else 94
        for k,z in row.items():
            t=z['total'];ps=z['panels'];assert len(ps)==3
            for v in [t]+ps:
                assert v['exact']+v['under']+v['over']==v['n'];assert v['ae']>=v['under']+v['over']
                assert v['changed']+v['stationary']==v['n']-(3 if v is t else 1)
                assert 0<=v['change_hit']<=v['changed'] and 0<=v['spurious']<=v['stationary']
            for f in ps[0]:assert t[f]==sum(p[f] for p in ps)
            assert t['n']==3*n and t['sum_exact']==t['exact_triple']+t['cancelled'] and t['events3']+t['stationary3']==n-1
    for t in a['public'].values():
        assert t['n']==126 and t['tp']+t['fn']==t['truth'] and t['tp']+t['fp']==t['pred']
        assert 0<=t['joint']<=t['exact']<=126
    assert a['focus']['pair']<=a['focus']['both']<=52
    assert sum(sum(q.values()) for q in a['diagnostic'].values())==93
    assert [sum(a['diagnostic'][str(k)].values()) for k in range(3)]==[9,48,36]
    print('Public aggregate invariants verified')
def overlap(a,b):
    area=lambda q:max(0,q[2]-q[0])*max(0,q[3]-q[1])
    v=area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])
    return v/(area(a)+area(b)-v) if v else 0.
def tp(a,b):
    neighbors=[[k for k,v in enumerate(b) if overlap(u,v)>=.5] for u in a];taken={}
    def visit(i,seen):
        for k in neighbors[i]:
            if k in seen:continue
            seen.add(k)
            if k not in taken or visit(taken[k],seen):taken[k]=i;return True
        return False
    return sum(visit(i,set()) for i in range(len(a)))
def local():
    from storage import STORE,HOME,checked_pred
    from zipfile import ZipFile
    pred=checked_pred();ref=j(STORE/'field-counts-private.json')['truth'];out=j(R/'aggregate.json')
    groups=sorted(pred['site'],key=lambda r:(r['grid'],r['idx']))
    for part,start in [('all',0),('late',30)]:
        for k in A:
            counts=Counter();previous=None;bycam=[Counter() for _ in range(3)]
            for ii in range(start,124):
                obs=[len(g[k]) for g in groups[3*ii:3*ii+3]];g=ref[ii]
                if obs==g:counts['exact_triple']+=1
                if sum(obs)==sum(g):counts['sum_exact']+=1;counts['cancelled']+=obs!=g
                for i,(v,u,z) in enumerate(zip(obs,g,bycam)):
                    z.update(n=1,exact=v==u,over=v>u,under=v<u,ae=abs(v-u))
                    if previous is not None:
                        pv,pg=previous;dr=u-pg[i];dp=v-pv[i]
                        z.update(changed=dr!=0,stationary=dr==0,spurious=dr==0 and dp!=0,change_hit=dr!=0 and dp==dr)
                if previous:
                    pv,pg=previous;actual=[u-v for u,v in zip(g,pg)];estimate=[u-v for u,v in zip(obs,pv)]
                    counts.update(events3=any(actual),stationary3=not any(actual),spurious3=not any(actual) and any(estimate),exact_changed3=any(actual) and estimate==actual)
                previous=(obs,g)
            refout=out['site'][part][k]
            for i,z in enumerate(bycam):
                assert dict(z)==refout['panels'][i],(part,k,i)
                counts.update(z)
            assert counts==Counter(refout['total']),(part,k)
    zfile=HOME/'ParkingTemporalOverlap/public/multiclass_ground_truth.zip'
    with ZipFile(zfile) as z:
        names={v.filename for v in z.infolist()}; sums={k:Counter() for k in A}
        for r in pred['epfl']:
            cam,t=r['key'].split('/'); fn=next((n for n in names if n.startswith('bounding_boxes_EPFL_cross/gt_files242_car/visible_frame/det_frame') and n.endswith('.txt') and n.split('/det_frame')[-1][:-4].split('_cam')[0].isdigit() and [int(v) for v in n.split('/det_frame')[-1][:-4].split('_cam')]==[int(t),int(cam)]),None)
            gt=[list(map(float,l.split())) for l in z.read(fn).decode().splitlines() if l.strip()] if fn else []
            for k in A:
                x=r[k];v=tp(x,gt)
                sums[k].update(n=1,tp=v,fp=len(x)-v,fn=len(gt)-v,truth=len(gt),pred=len(x),exact=len(x)==len(gt),joint=len(x)==len(gt)==v,ae=abs(len(x)-len(gt)),missing_file=fn is None)
        for k in A:assert dict(sums[k])==out['public'][k],k
    # Scalar recheck: witness and parent must match distinct full-frame boxes.
    anchor=pred['anchor'];fx=Counter()
    for r in groups:
        if r['idx']!=0 or r['grid']<1440:continue
        d,f,z=r['D'],r['F'],r['Z'];cx=(anchor[0]+anchor[2])/2;cy=(anchor[1]+anchor[3])/2
        cand=[p for p in d if p[0]<=cx<=p[2] and p[1]<=cy<=p[3] and (p[2]-p[0])*(p[3]-p[1])>=1.5*(anchor[2]-anchor[0])*(anchor[3]-anchor[1])]
        small=[i for i,k in r['links'] if overlap(anchor,f[i])>=.35 and overlap(anchor,z[k])>=.35]
        big=[i for i,p in enumerate(f) if any(overlap(p,q)>=.35 for q in cand)]
        fx.update(full=any(overlap(anchor,p)>=.35 for p in f),crop=any(overlap(anchor,p)>=.35 for p in z),both=bool(small),parent=bool(big),pair=any(i!=j for i in small for j in big))
    assert all(v==out['focus'][k] for k,v in fx.items())
    print('Independent scalar field, augmenting-path public localization, and focus audit passed')
def bundle():
    for line in (R/'sha256sums.txt').read_text('utf8').splitlines():
        digest,p=line.split('  ',1);assert h(H.parents[1]/p)==digest,p
    print('All listed release files verified')
if __name__=='__main__':
    public()
    if '--local' in sys.argv:local()
    if '--bundle' in sys.argv:bundle()

