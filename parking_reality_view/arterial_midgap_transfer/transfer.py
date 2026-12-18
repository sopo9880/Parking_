import csv,io
import numpy as np
from collections import Counter,defaultdict
def timeline(data,lo):
 s=defaultdict(set);raw=0
 for r in csv.DictReader(io.StringIO(data.decode('utf-8-sig'))):
    stamp=int(r['global_time']);assert lo<=stamp<lo+60000 and(stamp-lo)%1000==0
    x,y=map(float,[r['global_x'],r['global_y']]);assert np.isfinite([x,y]).all();k=int(r['vehicle_id']);s[((stamp-lo)//1000,k)].add((x,y));raw+=1
 ids=sorted({k for t,k in s});ind={k:i for i,k in enumerate(ids)};a=np.full((60,len(ids),2),np.nan);bad=0
 for (t,k),vals in s.items():
    if len(vals)==1:a[t,ind[k]]=np.asarray(next(iter(vals)))*.3048
    else:bad+=1
 return a,dict(source_rows=raw,unique_keys=len(s),conflicting_keys=bad,repeated_rows=raw-sum(map(len,s.values())),tracks=len(ids))
def extract(x,t,c,rng):
 def fragment(k,l):
    q=x[[t+k,t+l]].transpose(1,0,2);ix=np.flatnonzero(np.isfinite(q).all((1,2)));ix=ix[rng.permutation(len(ix))];return ix,q[ix].copy()
 a,aa=fragment(-1,0);b,bb=fragment(4,5)
 if c=='S':
    k=rng.random(len(b))>=.2;b,bb=b[k],bb[k];aa+=rng.normal(0,.2,aa.shape);bb+=rng.normal(0,.2,bb.shape)
 return a,aa,b,bb
def summarize(rows):
 sites={r['site']for r in rows};assert sites=={'lankershim','us-101','i-80'};allz={}
 for g in ['ALL',*sorted(sites)]:
    rr=[r for r in rows if g=='ALL'or r['site']==g];z={}
    for c in 'CS':
       z[c]={}
       for a in 'NVUO':
          z[c][a]={k:sum(r[c][a][k]for r in rr)for k in rr[0][c][a]}
    allz[g]=z
 zz=allz['ALL'];f=lambda z,a:z[a]['joint']/max(z[a]['n'],1)
 flags=[all(allz[g]['C']['N']['n']>=30 for g in sites),f(zz['C'],'V')>=f(zz['C'],'N')+.1,f(zz['S'],'V')>=f(zz['S'],'N')+.1,all(allz[g]['C']['V']['wrong']<=.02*(allz[g]['C']['V']['n']-allz[g]['C']['V']['hold'])for g in sites),all(allz[g]['S']['V']['joint']>=.9*allz[g]['S']['O']['joint']for g in sites),zz['S']['U']['wrong']<=zz['S']['V']['wrong']/2 and zz['S']['U']['joint']>=.95*zz['S']['V']['joint']]
 return dict(groups=allz,criteria=flags)
