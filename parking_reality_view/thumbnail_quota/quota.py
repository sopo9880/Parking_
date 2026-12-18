import numpy as np
def features(img,bg):
 d=np.asarray(img,dtype=np.int16)-np.asarray(bg,dtype=np.int16)
 return (float(np.abs(d).mean()),float(np.minimum(48,np.abs(d-np.median(d))).mean()))
def rank(v,h):return sum(2 if x<v else 1 if x==v else 0 for x in h)
def choices(tri,rows,prev):
 out={a:[] for a in 'QBZD'}
 for i,r in enumerate(rows):
  for arm in out:
   if i==len(rows)-1 and i%3==0:c=tri[0]
   elif arm=='Q':c=tri[i%3]
   else:
    avail=set(tri)-set(out[arm][i-i%3:i]);scores=prev if arm=='D' else r;j=0 if arm=='B' else 1;c=min(avail,key=lambda k:(-scores[k][j],k))
   out[arm].append(c)
  prev=r
 return out
