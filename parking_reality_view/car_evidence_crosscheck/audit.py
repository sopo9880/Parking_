"""Independent scalar IoU, winding crossings, correspondence and calendar sets."""
import json,sys
from collections import Counter,defaultdict
import numpy as np
from score import inputs,data_for,O,R,dump,PINS
sys.path.insert(0,str(R/'annotation_crosscheck'))
from compare import region,match,allowed
def contains(poly,x,y):
    pts=list(zip(poly[::2],poly[1::2]));inside=False
    for (a,b),(c,d) in zip(pts,pts[1:]+pts[:1]):
        cross=(c-a)*(y-b)-(d-b)*(x-a)
        if abs(cross)<1.e-10 and min(a,c)<=x<=max(a,c) and min(b,d)<=y<=max(b,d):return True
        if (b>y)!=(d>y) and x<a+(c-a)*(y-b)/(d-b):inside=not inside
    return inside
def independent(boxes,ann,zone):
    car=[(x,y,x+w,y+h,w*h,v['segmentation']) for v in ann for x,y,w,h in [v['bbox']]]
    out={};edges=defaultdict(set);matches=defaultdict(set)
    for i,(l,t,r,b) in enumerate(boxes):
        cx,cy=(l+r)/2,(t+b)/2;ok=allowed((cx,cy),zone);box=False
        if ok:
            area=(r-l)*(b-t)
            for j,(x,y,X,Y,A,poly) in enumerate(car):
                if x>=r or X<=l or y>=b or Y<=t:continue
                inter=(min(r,X)-max(l,x))*(min(b,Y)-max(t,y));union=A+area-inter
                if union<=0 or inter/union<.50:continue
                box=True
                if any(contains(k,cx,cy) for k in poly if len(k)>=6):edges[i].add(j);matches[j].add(i)
        out[i]=[ok,box,False,False]
    for i,js in edges.items():
        out[i][2]=True;out[i][3]=len(js)==1 and len(matches[next(iter(js))])==1
    return out
def secondary_spots(anchor,ref):
    zone,ann=ref;s=[r for a in ann if (r:=region(a['segmentation'][0],int(a['category_id']))) is not None and allowed(r[0],zone)]
    ixs=[i for i,c in enumerate(anchor) if allowed(c,zone)];ans={i:'unmatched' for i in ixs}
    pairs=match([anchor[i] for i in ixs],[r[0] for r in s],np.array([r[1] for r in s])[None,:])
    for i,j in pairs.items():ans[ixs[i]]='occupied' if s[j][2] else 'vacant'
    return ans
def main():
    F,index=inputs();res=json.loads((O/'results.json').read_bytes());out={};bad=[];decisions=0
    for g,z in F.items():
        ix=[r for r in index if r['source']==g];ks=[(None,0,str(r['key']),1) for r in ix];cars,h=data_for(g,ks,'cars');spots,_=data_for(g,ks,'spots');assert h==PINS[g]
        boxes=[[a*1280,b*720,c*1280,d*720] for a,b,c,d in z['anchors']];anchor=[((l+r)/2,(t+b)/2) for l,t,r,b in boxes];n=len(anchor)
        hist=defaultdict(set);per={};counts=defaultdict(Counter);un=defaultdict(lambda:defaultdict(set));outsp=0
        for r in ix:
            k=str(r['key'])
            if k not in cars:continue
            zz=independent(boxes,cars[k][1],cars[k][0]);decisions+=len(zz);per[k]=zz
            for i in range(n):
                if zz[i][3]:hist[i].add(tuple(r['date']))
        for row in z['rows']:
            k=str(row['uid']);date=tuple(row['day'])
            if k not in per or k not in spots:continue
            states=secondary_spots(anchor,spots[k])
            for i in row['V']:
                name=states.get(i)
                if name is None:outsp+=1;continue
                c=counts[name];u=un[name];c['issued']+=1;u['all'].add(i);ins,box,mask,seen=per[k][i]
                if not ins:c['outside_car']+=1;continue
                c['inside_car']+=1;c['box_witness']+=box;c['polygon_witness']+=mask;c['same_photo']+=seen
                if seen:u['same_photo'].add(i)
                earlier={d for d in hist[i] if d<date};later={d for d in hist[i] if d>date};npast=len(earlier)
                c[('prior_zero','prior_one_two','prior_one_two')[npast] if npast<3 else 'prior_three']+=1
                if npast>=3:u['prior_three'].add(i)
                c['future_three']+=len(later)>=3;c['prior_or_future_three']+=len(earlier|later)>=3
                if seen and npast>=3:c['same_and_prior_three']+=1
        for k,c in counts.items():
            check=dict(c,distinct={field:len(idx) for field,idx in un[k].items()})
            if res['sites'][g]['groups'][k]!=check:bad.append((g,k,check))
        if res['sites'][g]['outside_spot']!=outsp or len(per)!=res['sites'][g]['photos'] or set(res['sites'][g]['groups'])!=set(counts):bad.append((g,'frame_or_outside'))
        out[g]={'frames':len(per),'issued':sum(c['issued'] for c in counts.values())+outsp,'fixed_anchors':n}
    audit=dict(sites=out,mismatches=len(bad),anchor_frames=decisions,criteria=list(res['criteria_before_audit']))
    audit['criteria'][-1]&=not bad
    if bad:raise AssertionError(str(bad)[:1600])
    dump(O/'audit.json',audit);print(audit)
if __name__=='__main__':main()

