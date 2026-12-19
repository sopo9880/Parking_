"""Reference comes into scope only after the full prediction seal. Never export per-image data."""
from pathlib import Path
import json,os,hashlib
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from zipfile import ZipFile
P=Path(__file__).resolve().parent;O=P.parent/'reports/integrated-observer';H=Path(os.environ['LOCALAPPDATA']);L=H/'ParkingIntegratedObserverIEO01'
def dig(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def save(n,x):(O/n).write_text(json.dumps(x,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
def metrics(X,Y):
    known=np.isfinite(X);eq=(X==Y)&known;err=np.abs(X-Y)
    x=np.diff(X,axis=0);y=np.diff(Y,axis=0);valid=np.isfinite(x);unch=y==0
    return dict(n=int(Y.size),reported=int(known.sum()),absolute_error=int(np.nansum(err)),mae=float(np.nanmean(err)) if known.any() else None,exact=int(eq.sum()),changes=int((~unch).sum()),change_observed=int((valid&~unch).sum()),signed_hit=int((valid&~unch&(x==y)).sum()),stable=int(unch.sum()),stable_observed=int((valid&unch).sum()),false_change=int((valid&unch&(x!=0)).sum()))
def pubscore(pred):
    zp=H/'ParkingTemporalOverlap/public/multiclass_ground_truth.zip';assert dig(zp)=='3cf3ebe9c40762f69071110dffd8b63102fa7ba4254730af3ef66be45c45021d';gt={}
    pre='bounding_boxes_EPFL_cross/gt_files242_car/visible_frame/det_frame'
    with ZipFile(zp) as z:
        for f in z.namelist():
            if f.startswith(pre) and f.endswith('.txt'):
                t,c=f[len(pre):-4].split('_cam');gt[f'{int(c)}/{int(t)}']=np.array(z.read(f).split(),float).reshape(-1,4)
    def match(b,g):
        b=np.asarray(b,float).reshape(-1,4);g=np.asarray(g,float).reshape(-1,4);q=np.maximum(0,np.minimum(b[:,None,2:],g[None,:,2:])-np.maximum(b[:,None,:2],g[None,:,:2])).prod(2)
        iou=q/np.maximum(1e-9,np.prod(b[:,2:]-b[:,:2],1)[:,None]+np.prod(g[:,2:]-g[:,:2],1)[None,:]-q)
        i,j=linear_sum_assignment(np.where(iou>=.5,10000+iou,0),maximize=True);return int((iou[i,j]>=.5).sum())
    def calc(data):
        ct=Counter()
        for r in data:
            g=gt.get(r['key'],[]);a=r['boxes'];m=match(a,g);ct.update(dict(images=1,truth=len(g),proposals=len(a),tp=m,fp=len(a)-m,fn=len(g)-m,count_equal=int(len(g)==len(a)),all_location_and_count=int(len(a)==m==len(g)),observed_exact_location_count=int(len(a)==m==len(g) and r['state']=='observed'),unknown=int(r['state']=='unknown')))
        return dict(ct)
    return {k:calc(v) for k,v in [('all_with_missing_as_empty',pred),('explicitly_annotated',[r for r in pred if r['key'] in gt])]}
def main():
    seal=read(L/'seal.json')
    for n in ['site','public']:assert dig(L/f'private-{n}.json')==seal[n]
    d=read(L/'private-site.json');p=read(L/'private-public.json');assert len(d['ticks'])==2461
    gf=H/'ParkingDetectorQuality/field-counts-private.json';assert dig(gf)=='1f58ece03307cb39b58b3a7e855dbc93b031fc240bf14635210cf14a0278d7e1';y=np.array(read(gf)['truth']);x=np.array(d['anchors'],float)
    assert x.shape==y.shape==(124,3);g={}
    for n,k in [('full',0),('late',30)]:
        X=x[k:];Y=y[k:];ok=np.isfinite(X).all(1);tot=ok&(X.sum(1)==Y.sum(1));eq=ok&(X==Y).all(1)
        g[n]=dict(pool=metrics(X,Y),views=[metrics(X[:,j],Y[:,j]) for j in range(3)],bundles=len(X),all_known=int(ok.sum()),joint=int(eq.sum()),sum_match=int(tot.sum()),cancelled=int((tot&~eq).sum()))
    assert g['full']['pool']['changes']==31 and g['full']['pool']['stable']==338
    prior=H/'ParkingTriwindowWitnessTWW01/predictions.json';assert dig(prior)=='0202b171932fd2897220086bd2abd960c8aaef044b3ffb3ad9e634a2d399d09a'
    rr=sorted(read(prior)['site'],key=lambda r:(r['grid'],r['idx']));assert len(rr)==x.size
    discrepancy={arm:dict(compared=int(np.isfinite(x).sum()),distinct_count=int(np.nansum(np.where(np.isfinite(x),x!=np.array([len(r[arm]) for r in rr]).reshape(x.shape),0)))) for arm in ('B','F')}
    r=dict(id='IEO01',site=d['site'],field_counts=g,detector_count_disagreement=discrepancy,public_epfl=pubscore(p['rows']),public_mask_parity=p['mask'],coverage='archived three-panel video; 2 Hz per panel; not independent site or hardware',seal=dig(L/'seal.json'))
    save('aggregate.json',r)
if __name__=='__main__':main()

