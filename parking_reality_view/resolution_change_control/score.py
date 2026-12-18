from freeze import *
from change import drift
from rcc_stats import tally,merge,calc
from collections import defaultdict
from bridge import arch
from registry import meta_doc
from geometry import allowed,boxes_xyxy
import numpy as np
def verified(d,y):
    t=tally(d,y);gt=np.diff(np.asarray(y,int))
    for a in 'PAX':
        q=np.asarray(d[a],int);z=t[a];assert z['ae']==np.abs(q-gt).sum() and z['false']==np.count_nonzero((gt==0)&(q!=0)) and z['sign_ok']==np.count_nonzero((gt!=0)&(np.sign(q)==np.sign(gt)))
    assert np.array_equal(np.asarray(d['scene'])+np.asarray(d['shift']),np.diff(d['z']));return t
def main():
 s=rd(ST/'seal.json');raw=(ST/'obs.json').read_bytes();assert sha(raw)==s['records'] and all(sha((P/n).read_bytes())==h for n,h in s['code'].items());d=json.loads(raw);raw=(BASE/'ParkingDetectorQuality/field-counts-private.json').read_bytes();assert sha(raw)=='1f58ece03307cb39b58b3a7e855dbc93b031fc240bf14635210cf14a0278d7e1';gt=np.array(json.loads(raw)['truth'],int)[30:];assert gt.shape==(94,3);field={}
 for k,series in d['field'].items():
    t=[verified(v,gt[:,j].tolist())for j,v in enumerate(series)];z=[drift(v)for v in series];assert all(abs(v[0])<=v[1] for v in z);field[k]=dict(parts=t,drift=z);pr=rd(ROOT/'reports/panel-resolution-choice/measurements.json')['field'][k];assert merge(t)['P']['false']==pr['false_change']
 pub={};still={}
 for k,rows in d['public'].items():
    info=meta_doc(arch(k));ims={r['id']:r for r in info['images']};ann=defaultdict(list)
    for a in info['annotations']:ann[a['image_id']].append(a)
    by=defaultdict(list);same=0
    for r in rows:
        key=r['key'];meta=ims[key];zone=meta['annotationsRectangle'];assert r['group']==meta['date'] and r['zone']==zone
        num=lambda v:int(allowed(np.array(v,float).reshape(-1,4),zone,False).sum())
        o,h=num(r['o']),num(r['h']);y=int(allowed(boxes_xyxy(ann[key]),zone,False).sum());by[tuple(meta['date'])].append((meta['time'],o,h,y))
        ctl=changes([o,o],[h,h],[False,True]);assert ctl['X']==[0] and ctl['P']==[h-o];same+=int(h!=o)
    still[k]=dict(n=len(rows),Pfalse=same,Xfalse=0)
    z=[]
    for g,v in by.items():
        v=sorted(v);assert len({tuple(a[0]) for a in v})==len(v)
        if len(v)<2:continue
        ts,oo,hh,yy=zip(*v);q=changes(oo,hh,[j%3==0 for j in range(len(v))]);z.append(verified(q,list(yy)))
    pub[k]=[merge(z)]
 result=dict(field=field,public=pub,still=still,code=s['code'],crossed=True);v=calc(result);put(OUT/'measurements.json',result);put(OUT/'summary.json',v)
 print(v['criteria'],still)
 for k,t in list(v['field'].items())+list(v['public'].items()):
    print(k,[(a,z['n'],z['false'],z['zero'],z['sign_ok'],z['changed'],z['ae']) for a,z in t.items()],t['P']['fixed_scene_contribution'],field.get(k,{}).get('drift'))
if __name__=='__main__':main()
