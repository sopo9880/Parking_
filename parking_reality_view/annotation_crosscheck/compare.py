"""Use polygon areas and 1:1 assignment; missing occupancy is not empty."""
from pathlib import Path
from collections import Counter
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import linear_sum_assignment
def allowed(p,z):
    return z is None or z[0]-1e-9<=p[0]<=z[0]+z[2]+1e-9 and z[1]-1e-9<=p[1]<=z[1]+z[3]+1e-9
def region(points,value):
    p=np.asarray(points,float).reshape(-1,2);n=np.roll(p,-1,axis=0);d=p[:,0]*n[:,1]-n[:,0]*p[:,1];s=d.sum()
    if abs(s)<1.e-7:return None
    return (np.sum((p+n)*d[:,None],axis=0)/(3*s),min(40.,.45*np.sqrt(abs(s)*.5)),value)
def original(raw):
    tree=ET.fromstring(raw);out=[]
    for s in tree.findall('space'):
        pts=[(float(p.attrib['x']),float(p.attrib['y'])) for p in [node for node in s.findall('contour/*') if node.tag.lower()=='point']]
        if len(pts)<3:raise ValueError('missing XML geometry')
        v=s.get('occupied');assert v in (None,'0','1','')
        r=region(pts,None if not v else int(v))
        if r:out.append(r)
    return out

def match(x,y,radii):
    if not len(x) or not len(y):return {}
    d=np.linalg.norm(np.asarray(x)[:,None]-np.asarray(y)[None,:],axis=2);ok=d<=radii+1.e-9
    i,j=linear_sum_assignment(np.where(ok,d,100*(min(d.shape)+1)));return {int(a):int(b) for a,b in zip(i,j) if ok[a,b]}

def compare(anchors,sel,ori,rev,zone):
    ori=[r for r in ori if allowed(r[0],zone)];rev=[r for r in rev if allowed(r[0],zone)]
    pos=lambda sp:np.asarray([r[0] for r in sp],float).reshape(-1,2)
    rad=lambda sp:np.asarray([r[1] for r in sp],float)
    link=match(pos(ori),pos(rev),np.minimum(rad(ori)[:,None],rad(rev)[None,:]))
    c=Counter(original_slots=len(ori),revised_slots=len(rev),common=len(link),original_only=len(ori)-len(link),revised_only=len(rev)-len(link))
    for i,j in link.items():
        a,b=ori[i][2],rev[j][2];c['state_unknown' if a is None or b is None else 'state_agree' if a==b else 'state_disagree']+=1
    inside=[i for i,p in enumerate(anchors) if allowed(p,zone)];p=np.asarray(anchors)[inside]
    def amap(s):return {inside[i]:s[j][2] for i,j in match(p,pos(s),rad(s)[None,:]).items()}
    a,b=amap(ori),amap(rev)
    for i in sel:
        if i not in inside:c['outside']+=1;continue
        c['issued']+=1
        if i in b:c['revised_present']+=1
        else:
            c['revised_unmatched']+=1
            if i not in a:c['neither']+=1
            else:
                c['recovered_original']+=1;c[{None:'recovered_unknown',0:'recovered_vacant',1:'recovered_occupied'}[a[i]]]+=1
    return c
