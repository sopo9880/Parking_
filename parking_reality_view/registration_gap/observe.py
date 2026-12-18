from pathlib import Path
import os,sys,json,hashlib,itertools
P=Path(__file__).resolve().parent;R=P.parent;sys.path[:0]=[str(R/'stable_landmark'),str(R/'view_change'),str(R/'vehicle_masks'),str(R/'split_landmarks')]
from sl_io import cohorts
from data import source,fetch
from estimate import features
from rg_math import *
S=Path(os.environ['LOCALAPPDATA'])/'ParkingRegistrationGap20261218'
def save(n,x):
 S.mkdir(exist_ok=True);f=S/n;b=(json.dumps(x,sort_keys=True,separators=(',',':'))+'\n').encode();
 if f.exists():assert f.read_bytes()==b
 else:f.write_bytes(b)
 return hashlib.sha256(b).hexdigest()
def main():
 cv2.setNumThreads(1);pr,co=cohorts();src,rr=source('public');assert len(pr)==len(rr);banks=[('cam2','cam4','cam6'),('cam3','cam5','cam7')];excluded={rr[i]['pixel'] for tr,te,_ in co.values() for i in tr+te};later={};pix={};pts={};gamma=np.rint(255*(np.arange(256)/255)**1.3).astype(np.uint8)
 for bank in banks:
    for g in bank:
        ds={}
        for j,r in enumerate(rr):
            if r['source']!='cnr':continue
            k,day,tm=r['key'].split('/')
            if 'cam'+k==g:ds.setdefault(day,[]).append((int(tm),j))
        later[g]=[]
        for day in sorted(ds)[3:]:
            a=[j for _,j in sorted(ds[day]) if rr[j]['pixel'] not in excluded];later[g]+=list(dict.fromkeys(a[:1]+a[-1:]))
        assert len(later[g])==10
 ids={i for b in banks for g in b for i in co[g][0]+later[g]};assert len(ids)==132
 def feat(x):return [features(x,k) for k in 'OS']
 with src.open('rb') as f:
    for i in ids:
        im,=fetch(f,rr[i]);im=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(640,400),interpolation=cv2.INTER_AREA);pix[i]=im;pts[i]=feat(im)
 for ib,bank in enumerate(banks):
    results=[];label={i:g for g in bank for i in co[g][0]+later[g]};ref=[i for g in bank for i in co[g][0]];order=lambda i:rr[i]['pixel'];reg=sorted(ref,key=order);pairs=list(itertools.combinations(reg,2));ps=[i for g in bank for i in co[g][0][1::4]];ev=[i for g in bank for i in later[g]]
    for stage,comb in [('setup',pairs),('later',itertools.product(ps,ev))]:
        for i,j in comb:
            # Synthetic mapping has a fixed source orientation. Real pairs are ordered by pixel fingerprint as in UVD01.
            a,b=sorted((i,j),key=order);res=cmp(pts[a],pts[b]);results.append([stage,label[i]==label[j],res]);
        print('observed',ib,stage,flush=True)
    for i in ps:
        x=cv2.warpAffine(cv2.LUT(pix[i],gamma),np.array([[1.,0,51],[0,1.,8]]),(640,400),borderMode=cv2.BORDER_REFLECT101);results.append(['shift',True,cmp(pts[i],feat(x),True)])
    save(f'bank{ib}.json',results)
 save('seal.json',dict(raw=[hashlib.sha256((S/f'bank{i}.json').read_bytes()).hexdigest() for i in range(2)],code={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in ('PROTOCOL_ko.md','observe.py','rg_math.py')}))
if __name__=='__main__':main()

