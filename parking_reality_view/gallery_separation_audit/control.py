import numpy as np
from collections import Counter
ARMS='KABWXY'
def ranks(q,gal):
 # q / gal contain camera, frame, uncompressed size, CRC. No query/gallery ID visible.
 c,t,s,f=q;ca,ts,sz,crc=gal.T;j=np.arange(len(gal));same=ca==c;dupe=(sz==s)&(crc==f);out={}
 for a in ARMS:
  dt=np.abs(ts-((t-1+900)%9000+1 if a=='Y'else t));valid={'K':dupe,'A':np.ones(len(gal),bool),'B':~dupe,'W':~(dupe|(same&(dt<=45))),'X':~same,'Y':~same}[a];ix=j[valid]
  if a=='K' and len(ix)!=1:ix=ix[0:0]
  d=(~same[ix]).astype(int)*10000+dt[ix];u=np.lexsort((ix,crc[ix],d))[:5];ret=ix[u].tolist()
  # Independent iterative min on the tier/frame-difference then CRC and final index.
  v=ix.copy();w=d.copy();gold=[]
  for _ in range(min(5,len(v))):
   z=v[w==w.min()];z=z[crc[z]==crc[z].min()];first=int(z.min());gold.append(first);ok=v!=first;v,w=v[ok],w[ok]
  assert ret==gold;out[a]=(int(len(ix)),ret)
 return out
def aggregate(rows):
 out={}
 for a in ARMS:
  z=Counter()
  for r in rows.values():z.update(r[a])
  out[a]=dict(z)
 return out
