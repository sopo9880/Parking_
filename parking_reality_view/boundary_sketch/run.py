import argparse,json,hashlib
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np,cv2
from corpus import public,mask
from codec import pack,unpack,quality,boundary,topo
from check_decoder import alternate
OUT=Path(__file__).resolve().parents[1]/'reports'/'boundary-sketch'
def run(split):
    cv2.setNumThreads(1)
    groups=defaultdict(lambda:defaultdict(lambda:defaultdict(Counter)))
    frames=Counter(); blanks=Counter(); picked=defaultdict(Counter); checked=0; hh=hashlib.sha256()
    for _,r,g,o in public():
        if g.startswith('NDIS') or ((g=='cam1')!=(split=='dev')):continue
        frames[g]+=1
        for item in o['masks']['Y']:
            x,y,w,h,_=item
            if not w:blanks[g]+=1;continue
            m=mask(item); ar=cv2.countNonZero(m); assert ar>0
            subsets=['all',('small' if ar<32**2 else 'large'),('complex' if topo(m) else 'simple')]
            scores={}
            for t in 'BGHVL':
                p=pack(m,t,xy=(x,y));xx,yy,yhat=unpack(p)
                a=alternate(p)
                if not np.array_equal(a,yhat) or (xx,yy)!=(x,y):raise ValueError('decoder mismatch')
                ii=np.count_nonzero(a&m);uu=np.count_nonzero(a|m)
                q=quality(m,yhat)
                if q!=ii/uu:raise ValueError('IoU mismatch')
                scores[t]=(int(round(q*1e6)),int(round(boundary(m,yhat)*1e6)),int(q<.90),len(p),q)
                if t=='L' and q!=1:raise ValueError('lossless changed')
                checked+=1;hh.update(p)
            best=max('GHV',key=lambda t:scores[t][-1]);picked[g][best]+=1
            scores['A']=scores[best]
            for t,(q,b,fail,size,_) in scores.items():
                for sub in subsets:
                    z=groups[g][sub][t];z.update(n=1,iq=q,bf=b,under90=fail,bytes=size)
    record=dict(split=split,frames=frames,empty=blanks,groups=groups,choices=picked,checked=checked,wires=hh.hexdigest())
    path=OUT/(split+'.json');path.write_text(json.dumps(record,ensure_ascii=False,sort_keys=True,indent=1)+'\n','utf8')
    print(split,'frames',sum(frames.values()),'decoder comparisons',checked,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=['dev','test']);run(p.parse_args().split)
