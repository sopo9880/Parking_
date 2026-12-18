"""Independent OpenCV polygon moments + scalar pair graph + assignment maximum size."""
from common import C,O,R,h,dump,previous
import sys,json,cv2,numpy as np,xml.etree.ElementTree as ET
from collections import Counter
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
sys.path[:0]=[str(R/'bay_anchor'),str(R/'vehicle_masks')]
from anchor_data import data_for
import bridge

def pol(pts,v):
    a=np.asarray(pts,np.float32).reshape(-1,2);m=cv2.moments(a)
    if m['m00']<1e-8:return None
    return (m['m10']/m['m00'],m['m01']/m['m00'],min(40,.45*m['m00']**.5),v)
def link(A,B,both):
    if not A or not B:return {}
    diff=np.empty((len(A),len(B)));ok=np.zeros_like(diff,dtype=bool)
    for i,a in enumerate(A):
        for j,b in enumerate(B):
            val=np.hypot(a[0]-b[0],a[1]-b[1]);diff[i,j]=val;ok[i,j]=val<=min(a[2] if both else 40,b[2])+1e-6
    pair=linear_sum_assignment(np.where(ok,diff,max(diff.shape)*10000.+999))
    chosen={int(i):int(j) for i,j in zip(*pair) if ok[i,j]}
    assert len(chosen)==sum(maximum_bipartite_matching(csr_matrix(ok),perm_type='column')>=0);return chosen
def main():
    r=json.loads((O/'results.json').read_bytes());prior=previous();plan=json.loads((C/'plan.json').read_bytes());rec=json.loads((C/'receipt.json').read_bytes());ns=0;edges=0
    for site,ids in plan.items():
        local=prior[site];pred={str(x['uid']):x for x in local['rows']};lib={str(x['id']):x for x in bridge.picture_list(site)};refs,_=data_for(site,[(None,0,str(i),1) for i in ids],'spots')
        counted=Counter()
        for u in ids:
            key=str(u);rr=rec[f'{site}:{u}'];idx=rr['index']
            if not rr['same_pixels'] or key not in refs:continue
            one=(C/f'{site}-{idx}.jpg').read_bytes();two=(bridge.META/lib[key]['file_name']).read_bytes()
            eq=(one==two)
            if not eq:assert np.array_equal(cv2.imdecode(np.frombuffer(one,np.uint8),1),cv2.imdecode(np.frombuffer(two,np.uint8),1))
            assert eq==rr['same_bytes']
            zone,anns=refs[key]
            def within(p):return zone is None or zone[0]<=p[0]<=zone[0]+zone[2] and zone[1]<=p[1]<=zone[1]+zone[3]
            orig=[]
            for space in ET.parse(C/f'{site}-{idx}.xml').getroot().findall('space'):
                v=space.get('occupied');p=pol([[float(a.get('x')),float(a.get('y'))] for a in [node for node in space.findall('contour/*') if node.tag.lower()=='point']],int(v) if v in ('0','1') else None)
                if p and within(p):orig.append(p)
            rev=[]
            for a in anns:
                p=pol(a['segmentation'][0],int(a['category_id']))
                if p and within(p):rev.append(p)
            common=link(orig,rev,True);ns+=1;edges+=len(common)
            counted.update(original_slots=len(orig),revised_slots=len(rev),common=len(common),original_only=len(orig)-len(common),revised_only=len(rev)-len(common))
            for i,j in common.items():
                a,b=orig[i][-1],rev[j][-1];counted['state_unknown' if a is None or b is None else 'state_agree' if a==b else 'state_disagree']+=1
            anchors=[((l+rr)*640,(t+b)*360) for l,t,rr,b in local['anchors']]
            keep=[i for i,q in enumerate(anchors) if within(q)];pt=[anchors[i] for i in keep]
            mapo={keep[i]:orig[j][-1] for i,j in link(pt,orig,False).items()};mapr={keep[i]:rev[j][-1] for i,j in link(pt,rev,False).items()}
            for i in pred[key]['V']:
                if i not in keep:counted['outside']+=1;continue
                counted['issued']+=1
                if i in mapr:counted['revised_present']+=1
                elif i in mapo:
                    counted['revised_unmatched']+=1;counted['recovered_original']+=1
                    counted[{None:'recovered_unknown',1:'recovered_occupied',0:'recovered_vacant'}[mapo[i]]]+=1
                else:counted['revised_unmatched']+=1;counted['neither']+=1
        totals=r['sites'][site]['total']
        for k in set(counted)|set().union(*(i.keys() for i in r['sites'][site]['frames'])):assert counted[k]==totals.get(k,0),(site,k,counted[k],totals.get(k,0))
    out=dict(checked_images=ns,checked_common_locations=edges,mismatches=0);dump(O/'audit.json',out);print(out)
if __name__=='__main__':main()
