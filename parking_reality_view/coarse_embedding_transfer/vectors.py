import numpy as np
from PIL import Image
from collections import Counter
ARMS='ALGC'
def small(im):
 # Same fraction of frame as CCS01; 8x6, and 32x24 after central crop.
 rgb=im.convert('RGB');full=rgb.resize((48,32),Image.Resampling.BOX);out=full.crop((8,4,40,28));tiny=rgb.resize((12,8),Image.Resampling.BOX).crop((2,1,10,7));return tiny,out
def view(pair,arm):
 a,b=pair
 if arm=='L':im=a
 elif arm=='G':im=b.convert('L').convert('RGB')
 elif arm=='C':im=b
 else:raise KeyError(arm)
 return np.array(im.resize((224,224),Image.Resampling.BILINEAR),dtype=np.uint8)
def unit(x):
 n=np.linalg.norm(x,axis=1,keepdims=True);assert (n>0).all();return x/n
def ranking(a,x,q,rr,keys):
 ds=np.sum((x[rr]-x[q])**2,axis=1) if a=='A' else 1-x[rr]@x[q]
 return [rr[j]for j in np.lexsort(([keys[k]for k in rr],ds))]
def aggregate(rows):
 out={}
 for a in ARMS:
  c=Counter();h=Counter()
  for r in rows.values():
   z=r[a];c.update({k:v for k,v in z.items()if k!='hist'});h.update(z['hist'])
  t=dict(c);t['median']=float(np.median([int(i)for i,n in h.items()for _ in range(n)]));out[a]=t
 a,l,g,c=(out[i]for i in 'ALGC');n=c['positive'];flags={'vs_RGB':c['top5']-a['top5']>=.10*n,'vs8x6':c['top5']-l['top5']>=.05*n,'vs_gray':c['top5']-g['top5']>=.03*n,'conditional_top1':c['top1']>=.20*n,'all_top1':c['top1']>=.10*c['n'],'camera_wins':sum(x['C']['top5']>x['A']['top5']for x in rows.values())>=10}
 return dict(total=out,gates=flags)
