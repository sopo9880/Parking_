from shared import *
from collections import Counter
def prep(g,z,ix,ims,needed):
    train_days=set(sorted({tuple(i['date']) for i in ix})[:15]);B=np.asarray(z['anchors']);idxs=sorted(needed);ft=[];hit=[];ds=[]
    for i,row in enumerate(ix):
        day=tuple(row['date'])
        if day not in train_days:continue
        q=json.loads((LAB/'bridge/records'/('%04d.json'%(i+(256 if g=='ufpr04' else 0)))).read_bytes());assert q['pixel']==row['pixel']
        bb=np.array(q['result']['boxes']).reshape(-1,4)/[1280,720,1280,720];seen={a for a,_ in observe(bb,B)};gray=cv2.cvtColor(raw(ims[i],row),cv2.COLOR_BGR2GRAY)
        ft.append([feature(gray,B[a]) for a in idxs]);hit.append([int(a in seen) for a in idxs]);ds.append(str(day))
    ft,hit=np.asarray(ft),np.asarray(hit);return {a:profiles(ft[:,i],hit[:,i],ds) for i,a in enumerate(idxs)}
def main():
    from single import Single
    import torch
    torch.set_num_threads(2);cv2.setNumThreads(1);net=Single(False);plan=json.loads((C/'plan.json').read_bytes());all_out={}
    for g,rows in plan.items():
        z,ix,ims,ref,sp=by_site(g);B=np.asarray(z['anchors']);trained=prep(g,z,ix,ims,{r[1] for r in rows});out=[]
        for j,a,oc,ci,em,expected in rows:
            ann=ref[str(ix[oc]['key'])][1][ci];box=bounds(ann);m=mask(ann,box);assert int(m.sum())==expected
            R0=raw(ims[j],ix[j]);car=raw(ims[oc],ix[oc]);sham=raw(ims[em],ix[em]);cases={'R':R0,'C':combine(R0,car,box,m),'P':combine(R0,sham,box,m)}
            rec={}
            for arm,img in cases.items():
                with torch.inference_mode():boxes,_=net.detect(img,'H')
                found=any(i==a for i,_ in observe(boxes/[1280,720,1280,720],B))
                v,d=corroborate(feature(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),B[a]),trained[a]);assert d is not None
                rec[arm]=dict(H=bool(found),V=bool(v),vacant=bool(not found and v),dist=d,sha=sha(img.tobytes()),changed=int(np.any(img!=R0,axis=2).sum()),bb=boxes.tolist())
            out.append(rec)
        all_out[g]=out;print(g,len(out),'triples complete',flush=True)
    dump(C/'raw.json',dict(seal=sha((C/'plan.json').read_bytes()),sites=all_out))
if __name__=='__main__':main()

