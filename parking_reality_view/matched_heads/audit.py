"""Post-seal cross-check independent of the primary count, overlap and matching formulas."""
import base64
from collections import Counter,defaultdict
import json
from math import isclose
from score import historical, labeled_records
import zlib
from lab import ARMS, HOME, LAB, NAMES, REPORT, ROOT, np, read, sha
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from sealed import Sealed
import geometry as g


def agreement(data,truth,out):
    stat=Counter()
    for i,(x,y) in enumerate(zip(data,truth,strict=True)):
        stat['joint']+=int(all(a==b for a,b in zip(x,y)))
        stat['sum_exact']+=int(sum(x)==sum(y))
        for j,(a,b) in enumerate(zip(x,y,strict=True)):
            stat['ae']+=abs(a-b)
            stat['sq']+=(a-b)**2
            stat['exact']+=int(a==b)
            stat['n']+=1
            if i:
                dp=a-data[i-1][j]
                dr=b-truth[i-1][j]
                stat['changes']+=int(dr!=0)
                stat['stable']+=int(dr==0)
                stat['change_hit']+=int(dr!=0 and dr==dp)
                stat['stable_wrong']+=int(dr==0 and dp!=0)
    mse=stat.pop('sq')/stat['n']
    assert isclose(mse,out['rmse']**2) and isclose(stat['ae']/stat['n'],out['mae'])
    for k,v in stat.items():
        assert v==out[k],(k,v,out[k])


def check_site(s,report):
    y,old,prior=historical()
    series={k:v.tolist() for k,v in prior.items()}
    truth=y.tolist()
    replay=0
    for source in ('P','R','Q'):
        for arm in ARMS:
            series[source+arm]=[]
        for row in s.rows(source):
            for arm,panels in row['arms'].items():
                n=[len(panel['b']) for panel in panels]
                if source=='P' and arm=='SE':
                    replay+=sum(a!=b for a,b in zip(n,old[row['tick']].tolist()))
                if row['tick']%20==0:
                    series[source+arm].append(n)
    assert replay==report['replay']['mismatch']
    for k,x in series.items():
        result=report['site'][k]
        agreement(x,truth,result['all'])
        agreement(x[:30],truth[:30],result['first30'])
        agreement(x[30:],truth[30:],result['rest94'])
        for j,cam in enumerate(NAMES):
            agreement([[v[j]] for v in x],[[v[j]] for v in truth],result['camera'][cam])
    return len(series)*6


def center(v,zone):
    return (zone is None or
            all(zone[i] <= (v[i]+v[i+2])*.5 <= zone[i]+zone[i+2] for i in [0,1]))


def edges(A,B):
    a=np.array(A,float).reshape(-1,4)
    b=np.array(B,float).reshape(-1,4)
    a[:,2:]-=a[:,:2]
    b[:,2:]-=b[:,:2]
    from pycocotools.mask import iou
    if not len(a) or not len(b):
        return np.zeros((len(a),len(b)))
    return iou(a,b,[0]*len(b))


def matched(ious,cut):
    if not ious.size:
        return 0
    perm=maximum_bipartite_matching(csr_matrix(ious>=cut),perm_type='column')
    return int((perm>=0).sum())


def mask_sample(tiles,labels,hw):
    from pycocotools import mask as coco
    left=[]
    h,w=hw
    for x,y,dx,dy,s in tiles:
        v=np.zeros((h,w),dtype=np.uint8,order='F')
        if dx:
            a=np.frombuffer(zlib.decompress(base64.b64decode(s)),dtype=np.uint8)
            v[y:y+dy,x:x+dx]=np.unpackbits(a)[:dx*dy].reshape(dy,dx)
        left.append(coco.encode(v))
    right=[coco.merge(coco.frPyObjects(gt['segmentation'],h,w)) for gt in labels]
    if not left or not right:
        return np.zeros((len(left),len(right)))
    return coco.iou(left,right,[0]*len(right))


def check_public(s,report):
    bins=defaultdict(Counter)
    mask_arms=Counter()
    unscored=Counter()
    for name,row,hw,zone,gt,labels in labeled_records(s):
        if gt is None:
            unscored[name]+=1
            continue
        if labels is not None:
            xy=[[x,y,x+w,y+h] for x,y,w,h in (it['bbox'] for it in labels)]
            assert np.allclose(np.array(xy).reshape(-1,4),gt)
        for arm in ARMS:
            pack=row['arms'][arm][0]
            indices=[i for i,b in enumerate(pack['b']) if center(b,zone)]
            pred=[pack['b'][i][:4] for i in indices]
            m=edges(pred,gt)
            c=bins[name,arm]
            c.update(images=1,truth=len(gt),pred=len(pred),ae=abs(len(gt)-len(pred)),
                     exact=int(len(gt)==len(pred)))
            for pct in (50,75):
                tp=matched(m,pct/100)
                c['box'+str(pct)]+=tp
                c['box'+str(pct)+'_joint']+=int(tp==len(pred)==len(gt))
            if arm[0]=='S' and labels is not None and (c['images']-1)%20==0:
                tiles=[pack['m'][i] for i in indices]
                alt=mask_sample(tiles,labels,hw)
                main=g.overlaps([g.blob(t,hw) for t in tiles],[g.polygon(v['segmentation'],hw) for v in labels])
                assert np.allclose(alt,main,rtol=1e-10,atol=1e-12)
                for pct in (.5,.75):
                    assert matched(alt,pct)==len(g.match(main,pct))
                mask_arms[name]+=1
    for (name,a),c in bins.items():
        assert report['public'][name]['not_scored']==unscored[name]
        for k,v in c.items():
            assert v==report['public'][name][a][k],(name,a,k,v,report['public'][name][a][k])
        for cut in ('box50','box75'):
            assert isclose(c[cut]*2/(c['pred']+c['truth']),report['public'][name][a][cut+'_f1'])
    return dict(boxes_image_arms=sum(v['images'] for v in bins.values()),
                mask_image_arms_checked=dict(mask_arms),skipped_no_annotation=dict(unscored))


def main():
    s=Sealed()
    r=read(REPORT/'metrics.json')
    assert s.sha==r['prediction_sha256']
    result={'id':'MHP01','metrics_sha256':sha(REPORT/'metrics.json'),
            'history_tables':check_site(s,r),**check_public(s,r)}
    print(result)
    (REPORT/'checks.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8',newline='\n')


if __name__=='__main__':
    main()
