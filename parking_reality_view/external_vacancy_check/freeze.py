from localio import P,R,C,dump,sha
import sys,json,numpy as np,cv2,hashlib
sys.path[:0]=[str(R/'vehicle_masks'),str(R/'clock_geometry'),str(R/'vacancy_appearance_proof')]
import bridge as vb
from parking_infer import locations,observe
from appearance import feature,profiles,corroborate
def main():
    cv2.setNumThreads(1);index=vb.OUT/'images.json';assert sha(index)=='56adf6bfb584ae82b0afc871a358b8ba8e4a95ddec891064b77f986eed93e3a2'
    ix=json.loads(index.read_bytes());offset=0;allout={}
    for g in vb.SETS:
        li=vb.picture_list(g);rr=ix[offset:offset+len(li)];assert len(rr)==256
        days=[tuple(z['date']) for z in rr];unique=sorted(set(days));fit=set(unique[:15]);tr=[i for i,d in enumerate(days) if d in fit];te=[i for i,d in enumerate(days) if d not in fit]
        assert min(days[i] for i in te)>max(fit);items=[];records=hashlib.sha256()
        for i,z in enumerate(rr):
            q=vb.OUT/'records'/f'{i+offset:04d}.json';records.update(bytes.fromhex(sha(q)));box=json.loads(q.read_bytes());assert box['index']==i+offset and box['pixel']==z['pixel'] and z['key']==li[i]['id'] and z['source']==g
            bb=np.asarray(box['result']['boxes']).reshape(-1,4)/[1280,720,1280,720];items.append(dict(boxes=bb.tolist(),day=str(days[i])))
        anchors=locations([items[i] for i in tr]);hits=[];feat=[]
        for i,im in enumerate(li):
            h,pic,rgb=vb.read(im);assert h==rr[i]['sha'] and pic==rr[i]['pixel']
            gray=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY);feat.append([feature(gray,b) for b in anchors])
            v=np.zeros(len(anchors),np.uint8)
            for k,_ in observe(items[i]['boxes'],anchors):v[k]=1
            hits.append(v)
        feat=np.asarray(feat);hits=np.asarray(hits);trained=[profiles(feat[tr,k],hits[tr,k],[str(days[i]) for i in tr]) for k in range(len(anchors))]
        prior=(1-hits[tr]).mean(0);out=[]
        for i in te:
            neg=np.flatnonzero(hits[i]==0).tolist();accepted=[k for k in neg if corroborate(feat[i,k],trained[k])[0]]
            control=sorted(neg,key=lambda k:(-prior[k],k))[:len(accepted)]
            out.append(dict(index=i+offset,uid=rr[i]['key'],B=neg,V=accepted,Q=sorted(control),day=days[i]))
        allout[g]=dict(images=256,train=len(tr),test=len(te),train_days=len(fit),test_days=len(unique)-len(fit),anchors=anchors.tolist(),eligible=sum(min(map(len,x))>=3 for x in trained),source_cache=records.hexdigest(),rows=out);offset+=256
    C.mkdir(exist_ok=True);f=C/'frozen.json';dump(f,allout);(C/'seal.txt').write_text(sha(f),encoding='ascii');print('SEALED',sha(f),[(g,z['train'],z['test'],len(z['anchors'])) for g,z in allout.items()])
if __name__=='__main__':main()
