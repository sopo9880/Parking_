"""Independent scalar audit on private caches. No importing prediction/scorer code; release aggregate assertions only."""
import hashlib,json,os
from pathlib import Path
from zipfile import ZipFile
P=Path(__file__).resolve().parent;O=P.parent/'reports/integrated-observer';H=Path(os.environ['LOCALAPPDATA']);L=H/'ParkingIntegratedObserverIEO01'
rd=lambda p:json.loads(p.read_bytes())
def verify():
    r=rd(O/'aggregate.json');data=rd(L/'private-site.json');gold=rd(H/'ParkingDetectorQuality/field-counts-private.json')['truth']
    assert data['ticks'][::20]==data['anchors']
    for mode,k in [('full',0),('late',30)]:
        a=data['anchors'][k:];y=gold[k:];s=r['field_counts'][mode];equality=cancel=same=0
        for u,v in zip(a,y):
            if None not in u:
                same+=int(sum(u)==sum(v));equality+=int(u==v);cancel+=int(sum(u)==sum(v) and u!=v)
        assert [equality,cancel,same]==[s['joint'],s['cancelled'],s['sum_match']]
        for axes,m in [(range(3),s['pool'])]+[([j],mm) for j,mm in enumerate(s['views'])]:
            residual=[];hits=bad=changes=stable=0
            for t,(v,g) in enumerate(zip(a,y)):
                for j in axes:
                    if v[j] is not None:residual.append(abs(v[j]-g[j]))
                    if t:
                        d=g[j]-y[t-1][j];o=None if a[t-1][j] is None or v[j] is None else v[j]-a[t-1][j]
                        if d:changes+=1;hits+=int(d==o)
                        else:stable+=1;bad+=int(o is not None and o!=0)
            assert [len(residual),sum(residual),residual.count(0),changes,hits,stable,bad]==[m[i] for i in ('reported','absolute_error','exact','changes','signed_hit','stable','false_change')]
    def iou(b,g):
        iw=max(0,min(b[2],g[2])-max(b[0],g[0]));ih=max(0,min(b[3],g[3])-max(b[1],g[1]));i=iw*ih
        return i/max(1e-20,(b[2]-b[0])*(b[3]-b[1])+(g[2]-g[0])*(g[3]-g[1])-i)
    ref={}
    with ZipFile(H/'ParkingTemporalOverlap/public/multiclass_ground_truth.zip') as q:
        pre='bounding_boxes_EPFL_cross/gt_files242_car/visible_frame/det_frame'
        for n in q.namelist():
            if n.startswith(pre) and n.endswith('.txt'):
                k,c=n[len(pre):-4].split('_cam');nums=list(map(float,q.read(n).split()));ref[f'{int(c)}/{int(k)}']=[nums[i:i+4] for i in range(0,len(nums),4)]
    rows=rd(L/'private-public.json')['rows']
    for scope in ['all_with_missing_as_empty','explicitly_annotated']:
        tp=fp=fn=joint=obs=n=0
        for p in rows:
            if scope=='explicitly_annotated' and p['key'] not in ref:continue
            n+=1;g=ref.get(p['key'],[]);b=p['boxes'];edges=[[i for i,gg in enumerate(g) if iou(bb,gg)>=.5] for bb in b];matched={}
            def aug(k,seen):
                for j in edges[k]:
                    if j not in seen:
                        seen.add(j)
                        if j not in matched or aug(matched[j],seen):matched[j]=k;return True
                return False
            m=sum(aug(k,set()) for k in range(len(b)));tp+=m;fp+=len(b)-m;fn+=len(g)-m;joint+=int(m==len(b)==len(g));obs+=int(m==len(b)==len(g) and p['state']=='observed')
        s=r['public_epfl'][scope];assert [n,tp,fp,fn,joint,obs]==[s[k] for k in ('images','tp','fp','fn','all_location_and_count','observed_exact_location_count')]
    M=r['site'];assert sum(map(sum,data['ticks']))==M['stream']['masks']==sum(s['observations'] for s in M['panels'])
    for s in M['panels']:
        assert s['observations']==s['births']+s['links']==s['mapped_prior']+s['not_mapped_prior']==sum(v for k,v in s.items() if k.startswith('behavior_'))
    print('PASS field scalar count/change/triples, public augmenting-path assignment, tracking and mask conservation')
if __name__=='__main__':verify()

