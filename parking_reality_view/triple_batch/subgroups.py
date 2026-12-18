"""Descriptive box-recall stratification (not a selection rule)."""
from batch_data import *
from registry import get_refs
from geometry import match,bb,allowed,boxes_xyxy,polygon
import numpy as np
from collections import defaultdict,Counter
def run():
    rows=inventory();assert seal(rows)==json.loads((STORE/'seal.json').read_bytes());refs=get_refs(rows);counts=defaultdict(Counter)
    for i,(typ,_,ids) in enumerate(select(rows)):
        packet_arms=json.loads(packet(i).read_bytes())['arms']
        for pos,j in enumerate(ids):
            z=rows[j];rr=refs.get((z['source'],z['key']))
            if rr is None:continue
            gg='CNR' if z['source']=='cnr' else group(z);a=counts[typ+'_'+gg];gt=boxes_xyxy(rr['items']);take=np.where(allowed(gt,rr['zone'],False))[0];gt=gt[take]
            small={j0 for j0,j1 in enumerate(take) if polygon(rr['items'][j1]['segmentation'],tuple(z['size'][::-1])).area<1024}
            a.update(dict(frames=1,gt=len(gt),small=len(small)))
            for k in 'SQBA':
                bx=np.array(packet_arms[k][pos]['boxes'],float).reshape(-1,4);bx=bx[allowed(bx,rr['zone'],False)];hit=set(match(bb(bx,gt),.50).values());a[k+'tp']+=len(hit);a[k+'sm']+=len(small&hit)
    put(OUT/'subgroups.json',canonical(counts));print(json.dumps(counts))
if __name__=='__main__':run()

