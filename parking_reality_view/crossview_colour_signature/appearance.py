"""CCS01: extremely coarse vehicle crop appearance. No OCR or identity embedding."""
import numpy as np
from collections import Counter
from PIL import Image
ARMS='SAHD'
def coarse(im):
 a=np.asarray(im.convert('RGB').resize((12,8),Image.Resampling.BOX),float)[1:7,2:10]
 return a.reshape(48,3)
def hist(x):
 r,g,b=np.clip(x,0,255).T
 v=np.minimum(((.299*r+.587*g+.114*b)/256*6).astype(int),5);u=np.clip(((r-g+255)/511*5).astype(int),0,4);w=np.clip(((b-g+255)/511*5).astype(int),0,4)
 return np.sqrt(np.bincount(v*25+u*5+w,minlength=150)/len(r))
def fit(train):
 all=np.concatenate([v for _,v in train]);ref=np.median(all,axis=0);return {c:ref-np.median(np.concatenate([v for i,v in train if c==i]),axis=0)for c in {i for i,v in train}}
def features(cam,pixels,aspect,offset):
 return dict(S=np.array([aspect]),A=pixels.mean(0)/255,H=hist(pixels),D=hist(pixels+offset[cam]))
def ranks(feats,keys,rows,q):
 # pixel hashes (not file names, IDs or time) resolve exact descriptor ties.
 return {a:[rows[i]for i in np.lexsort(([keys[j] for j in rows],np.sum((feats[a][rows]-feats[a][q])**2,axis=1)))]for a in ARMS}
def sumup(rows):
 out={}
 for a in ARMS:
  cnt=Counter();hh=Counter();chance=0.
  for r in rows.values():
   cnt.update({k:v for k,v in r[a].items()if k not in ('hist','random5')});hh.update(r[a]['hist']);chance+=r[a]['random5']
  v=dict(cnt);v['median_rank']=float(np.median([int(j)for j,n in hh.items()for _ in range(n)]));v['random5']=chance;out[a]=v
 d,h,av=out['D'],out['H'],out['A'];n=d['positive'];gates={'vs_mean':d['top5']-av['top5']>=.05*n,'vs_uncorrected':d['top5']-h['top5']>=.03*n,'conditional_top1':d['top1']>=.10*n,'all_top1':d['top1']>=.05*d['n'],'vs_chance':d['top5']>=2*d['random5'],'wins':sum(z['D']['top5']>z['H']['top5']for z in rows.values())>=8}
 return dict(total=out,gates=gates)
