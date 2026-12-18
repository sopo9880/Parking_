from pathlib import Path
import sys,json,hashlib
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/mask-stream-ack';sys.path.insert(0,str(R/'vehicle_masks'))
from data import LAB,canvas,unpack
from registry import locked,open_packet
from wire import *
from collections import defaultdict
def sha(b):return hashlib.sha256(b).hexdigest()
def wr(p,x):p.write_bytes((json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode())
def main():
 ds=locked();sg=sorted((r['tick'],i)for i,r in enumerate(ds['site']) if r['tick'] is not None and not r['review_key']);assert len(sg)==len(set(t for t,_ in sg))==124
 pub=defaultdict(list)
 for i,r in enumerate(ds['public']):
    if r['source']=='cnr':
       cam,day,minute=r['key'].split('/');pub[cam,day].append((int(minute),i))
 assert len(pub)==72 and all(len(set(m for m,_ in v))==len(v)and len(v)>=10 for v in pub.values())
 defs={'field':[('site',j,[i for t,i in sg])for j in range(3)],'public':[('public',0,[i for m,i in sorted(seq)])for key,seq in sorted(pub.items())]};groups={};desc={}
 for name,sets in defs.items():
    groups[name]=[];inst=n=0
    for k,(src,j,inds)in enumerate(sets):
       fs=[];size=None
       for i in inds:
          row=ds[src][i];w,h=row['size'];assert size in (None,(w,h));size=(w,h);pred=open_packet(i,j,row,LAB/src/f'{i:04d}-{j}.json');items=pred['masks']['Y'];full=np.zeros((h,w),np.uint8);alt=np.zeros_like(full)
          for it in items:
             full|=canvas(it,(h,w));x,y,ww,hh=it[:4];alt[y:y+hh,x:x+ww]|=unpack(it)
          assert np.array_equal(full,alt)and np.all((full==0)|(full==1));b=np.packbits(full.ravel(),bitorder='big').tobytes();assert np.array_equal(np.unpackbits(np.frombuffer(b,np.uint8),bitorder='big',count=h*w),alt.ravel());fs.append(b);inst+=len(items);n+=1
       groups[name].append(stream(fs,*size))
       if (k+1)%12==0 or k+1==len(sets):print(name,k+1,'/',len(sets),flush=True)
    desc[name]=dict(frames=n,masks=inst,sequences=len(sets))
 out=aggregate(groups);d=dict(code={f:sha((P/f).read_bytes())for f in ('wire.py','study.py')},sources=desc,totals=out);wr(O/'measurements.json',d);q=dict(criteria=criteria(out),sources=desc);wr(O/'summary.json',q);print(q,flush=True)
if __name__=='__main__':main()

