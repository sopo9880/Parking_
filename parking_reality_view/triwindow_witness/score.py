"""Only the scorer imports reference annotations. Run after predict.py has sealed."""
from io import BytesIO
from zipfile import ZipFile
from collections import Counter
from itertools import chain
import numpy as np
from storage import *
from kernel import boxes,pairs,distinct,iou
ARMS=('B','D','F','Z','L','W')
def reference():
    y=np.asarray(read(check(STORE/'field-counts-private.json','1f58ece03307cb39b58b3a7e855dbc93b031fc240bf14635210cf14a0278d7e1'))['truth'],int)
    assert y.shape==(124,3)
    z=check(HOME/'ParkingTemporalOverlap/public/multiclass_ground_truth.zip','3cf3ebe9c40762f69071110dffd8b63102fa7ba4254730af3ef66be45c45021d')
    gt={}; prefix='bounding_boxes_EPFL_cross/gt_files242_car/visible_frame/det_frame'
    with ZipFile(z) as arch:
        for n in arch.namelist():
            if n.startswith(prefix) and n.endswith('.txt'):
                t,cam=n[len(prefix):-4].split('_cam');key=f'{int(cam)}/{int(t)}'
                assert key not in gt
                gt[key]=np.loadtxt(BytesIO(arch.read(n)),ndmin=2).reshape(-1,4)
    return y,gt
def local(x,y):
    dx,dy=np.diff(x,axis=0),np.diff(y,axis=0)
    def flat(v,t,d,h):
        return {k:int(n) for k,n in dict(n=v.size,ae=abs(v-t).sum(),exact=(v==t).sum(),under=(v<t).sum(),over=(v>t).sum(),changed=(h!=0).sum(),stationary=(h==0).sum(),spurious=((h==0)&(d!=0)).sum(),change_hit=((h!=0)&(d==h)).sum()).items()}
    total=flat(x,y,dx,dy)
    both=(x==y).all(1);add=(x.sum(1)==y.sum(1))
    total.update(exact_triple=int(both.sum()),sum_exact=int(add.sum()),cancelled=int((add&~both).sum()),events3=int((dy!=0).any(1).sum()),exact_changed3=int(((dy!=0).any(1)&(dx==dy).all(1)).sum()),stationary3=int((dy==0).all(1).sum()),spurious3=int(((dy==0).all(1)&(dx!=0).any(1)).sum()))
    return dict(total=total,panels=[flat(x[:,j],y[:,j],dx[:,j],dy[:,j]) for j in range(3)])
def ps(rows,gt):
    res={a:Counter() for a in ARMS}
    for r in rows:
        labels=gt.get(r['key'],np.empty((0,4)))
        for a,v in res.items():
            x=boxes(r[a]);tp=len(pairs(x[:,:4],labels,.5));p=len(x);n=len(labels)
            v.update(n=1,tp=tp,fp=p-tp,fn=n-tp,truth=n,pred=p,exact=int(p==n),joint=int(p==n==tp),ae=abs(p-n),missing_file=int(r['key'] not in gt))
    return res
def run():
    frozen=checked_pred()
    y,gt=reference()
    rows=sorted(frozen['site'],key=lambda r:(r['grid'],r['idx']))
    assert [(v['grid'],v['idx']) for v in rows]==[(20*k,i) for k in range(124) for i in range(3)]
    site={label:{a:local(np.array([len(r[a]) for r in rows]).reshape(124,3)[start:],y[start:]) for a in ARMS} for label,start in [('all',0),('late',30)]}
    pts=frozen['epfl']; public=ps(pts,gt)
    anchor=frozen['anchor']
    def evidence(r,base='D'):return distinct(anchor,r[base],r['F'],r['Z'],r['links'])
    post=[r for r in rows if r['idx']==0 and r['grid']>=1440];assert len(post)==52
    focus={a:sum(int(evidence(r)[a]) for r in post) for a in evidence(post[0])}
    focus['frame_counts']={a:dict(exact=sum(len(r[a])==y[r['grid']//20,0] for r in post).item(),minus_one=sum(len(r[a])==y[r['grid']//20,0]-1 for r in post).item(),over=sum(len(r[a])>y[r['grid']//20,0] for r in post).item()) for a in ARMS}
    breaks={str(r['grid']/2):evidence(r,'CM') for r in frozen['breakpoints']}
    neighbors={str(r['grid']/2):evidence(r) for r in rows if r['idx']==0 and r['grid'] in (1400,1420,1440)}
    diag={}; appearance={}
    for j in range(3):
        seq=rows[j::3];counts=Counter();appearance[j]=[]
        for k in range(31,124):
            r,s=seq[k-1],seq[k];change=lambda a:len(s[a])-len(r[a])
            if y[k,j]!=y[k-1,j] or change('D')==0:continue
            connected=iou(boxes(r['D'])[:,:4],boxes(s['D'])[:,:4])>=.2
            split=(connected.sum(1)>=2).any();merge=(connected.sum(0)>=2).any()
            morph='both' if split and merge else 'split' if split else 'merge' if merge else 'neither'
            direction='same' if change('D')*change('F')>0 else 'opposite' if change('F') else 'flat'
            counts[morph+'/'+direction]+=1;appearance[j].append([s['brightness'],s['appearance']])
        diag[j]=dict(sorted(counts.items()))
    def describe(vals):
        return dict(n=len(vals),medians=list(np.median(vals,axis=0).round(3))) if vals else dict(n=0)
    out=dict(schema='TWW01',seal=sha(WORK/'predictions.json'),site=site,public=public,
             focus=focus,boundary=breaks,neighbor=neighbors,diagnostic=diag,appearance={j:describe(v) for j,v in appearance.items()})
    assert site['all']['D']['total']['spurious']==122 and site['all']['D']['total']['change_hit']==15 and site['all']['D']['total']['exact']==173
    assert [sum(v.values()) for v in diag.values()]==[9,48,36]
    REPORT.mkdir(parents=True,exist_ok=True);write(REPORT/'aggregate.json',out);return out
if __name__=='__main__':
    z=run();print('Scored:',z['focus'],z['public']['W'])

