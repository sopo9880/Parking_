from ic_io import *
from collections import defaultdict,Counter
def main():
 D.mkdir(exist_ok=True);gpu=net();a=doc('ufpr05','spots');trainim=middle(order(a['images']),64);ids={x['id'] for x in trainim};by=defaultdict(lambda:defaultdict(list));train_hash=set()
 for ann in a['annotations']:
  if ann['image_id'] in ids:by[ann['image_id']][int(ann['category_id'])].append(ann)
 X=[];C=[];Y=[]
 for im in trainim:
  sig,rgb=imread(im);assert sig not in train_hash;train_hash.add(sig);boxes=[]
  for k in [0,1]:
   for ann in sorted(by[im['id']][k],key=lambda b:hashlib.sha256(str(b['id']).encode()).digest())[:8]:
    pts=np.array(ann['segmentation'][0]).reshape(-1,2);boxes.append(np.r_[pts.min(0),pts.max(0)]);Y.append(2*k-1)
  if boxes:
   t=tiles(rgb,boxes);X.append(gpu(t));C.append(hist(t))
 X=np.concatenate(X);C=np.concatenate(C);y=np.array(Y);rtrain=train(X,y);strain=train(C,y);np.savez_compressed(D/'train.npz',X=X,C=C,y=y);print('TRAIN',len(y),dict(Counter(Y)),flush=True)
 old,ix,jj=backing();out={};dig=set();start=0
 for site,z in old.items():
  orig=order(doc(site,'cars',True));allold=e.image_list(site);om={x['id'] for x in allold};new=middle([x for x in orig[len(orig)//2:] if x['id'] not in om],32);anc=np.asarray(z['anchors'])*[1280,720,1280,720];out[site]={}
  for kind in ['old','new']:
   rows=([(allold[g['index']-start],h['J'],g['index']) for g,h in zip(z['rows'],jj[site]['rows'])] if kind=='old' else [(im,list(range(len(anc))),None) for im in new]);fr=[]
   for ni,(im,ids,idx) in enumerate(rows):
    key=im['id'];sig,rgb=imread(im);assert sig not in train_hash and sig not in dig;dig.add(sig)
    if idx is not None:assert sig==ix[idx]['sha']
    if not ids:fr.append(dict(uid=key,ids=[],R=[],S=[],M=[]));continue
    b=anc[ids];t=tiles(rgb,b);m=tiles(rgb,b,True);x=gpu(t);mx=gpu(m);c=hist(t);rr=score(rtrain,x);h=sorted(i for i,v in zip(ids,rr) if v>=0);n=len(h);sc=score(strain,c);ms=score(rtrain,mx);fr.append(dict(uid=key,ids=ids,R=h,S=choose(sc,ids,n),M=choose(ms,ids,n)));np.savez_compressed(D/f'{site}_{kind}_{ni:03d}.npz',x=x,m=mx,c=c)
    if ni%50==0:print(site,kind,ni,flush=True)
   out[site][kind]=fr
  start+=256
 dump(D/'frozen.json',out);(D/'seal.txt').write_text(sha(D/'frozen.json'));dump(D/'train_info.json',dict(train_frames=len(train_hash),negative=int(sum(y==-1)),positive=int(sum(y==1)),target_frames=len(dig)));print('sealed',sha(D/'frozen.json'))
if __name__=='__main__':main()
