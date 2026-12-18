from collections import defaultdict
from hashlib import sha256
import numpy as np

def h(x):return sha256(str(x).encode()).hexdigest()
def order(tag,x):return h('IOG01 '+tag+' '+str(x))
def eligible(g):return int(h('CCS01 partition '+str(g))[:8],16)%3!=0
def sample(d):
 q,t,r=(d[k]for k in ('query_images','test_images','train_images'));sets=[{v[3:5]for v in s}for s in(q,t,r)]
 def bucket(arr,ban):
  z=defaultdict(dict)
  for v in arr:
   n,c,tm,sz,crc,g,info=v
   if (sz,crc)in ban or not eligible(g)or info.compress_size>=200000:continue
   if c not in z[g] or order('photo',n)<order('photo',z[g][c][0]):z[g][c]=v
  return z
 Q,G=bucket(q,sets[1]|sets[2]),bucket(t,sets[0]|sets[2])
 ids=sorted([g for g in Q if g in G and any(c!=k for c in Q[g] for k in G[g])],key=lambda g:order('role',g))
 en,absent=ids[:36],ids[36:48];dis=sorted(set(G)-set(en+absent),key=lambda g:order('distractor',g))[:18]
 assert [len(x)for x in(en,absent,dis)]==[36,12,18] and not(set(absent)&set(en+dis))
 rows=sorted([(s,v)for s,group,bag in [('Q',en+absent,Q),('G',en+dis,G)]for g in group for v in bag[g].values()],key=lambda sv:order('row',sv[0]+sv[1][0]))
 assert len({x[3:5]for s,x in rows})==len(rows)
 return rows
def variants(im):
 im=np.asarray(im,dtype=np.uint8);assert im.shape==(32,48,3)
 mask=np.zeros((32,48),bool);mask[4:28,8:40]=1
 return np.stack([im,np.where(mask[:,:,None],im,np.uint8([124,116,104])),np.where(mask[:,:,None],np.uint8([124,116,104]),im)]),im[mask].mean(0)
def predict(v,g,arm):
 if arm=='A':scores=-np.sum((g-v)**2,axis=1)
 else:scores=g@v
 return np.argsort(-scores,kind='stable')[:5].tolist()
def summarize(rows):
 t={};paired={'I_only':0,'O_only':0,'both':0,'neither':0}
 for c,k,yes,answers in rows:
  for a,(n,h1,h5)in answers.items():
   for label in (str(c),'all'):
    u=t.setdefault(label,{}).setdefault(a,dict(n=0,eligible=0,answered=0,absent_answers=0,top1=0,top5=0));u['n']+=1;u['eligible']+=yes;u['answered']+=n>0;u['absent_answers']+=(not yes and n>0);u['top1']+=h1;u['top5']+=h5
  if yes:
   i,o=bool(answers['I'][2]),bool(answers['O'][2]);paired['both'if i and o else 'I_only'if i else 'O_only'if o else 'neither']+=1
 z=t['all'];I=z['I'];O=z['O'];F=z['F'];e=I['eligible'];gates=[(I['top1']-O['top1'])/e>.05,(I['top5']-O['top5'])/e>.05,I['top5']>=.95*F['top5'],I['top5']>z['A']['top5'],sum(t[str(c)]['I']['top5']>=t[str(c)]['O']['top5']for c in range(1,5)if t[str(c)]['I']['eligible'])>=3,I['absent_answers']==0]
 return dict(by_query_camera=t,paired_eligible_top5=paired,gates=gates)

