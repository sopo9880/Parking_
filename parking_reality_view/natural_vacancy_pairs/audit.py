from common import *
from eval_pairs import endpoints
from scipy.optimize import linear_sum_assignment
from functools import lru_cache
import importlib.util
def source_ref(B,info):
    zone,ann=info
    def inz(x,y):return zone is None or zone[0]<=x<=zone[0]+zone[2] and zone[1]<=y<=zone[1]+zone[3]
    records=[]
    for a in ann:
        shp=np.array(a['segmentation'][0],np.float32).reshape(-1,2);m=cv2.moments(shp)
        if not m['m00']:continue
        x,y=m['m10']/m['m00'],m['m01']/m['m00']
        if inz(x,y):records.append((x,y,min(40.,.45*np.sqrt(m['m00'])),int(a['category_id']),tuple(a['segmentation'][0])))
    A=[(i,(l+r)/2,(t+b)/2) for i,(l,t,r,b) in enumerate(B) if inz((l+r)/2,(t+b)/2)];cost=np.full((len(A),len(records)),1e7)
    for i,(_,x,y) in enumerate(A):
        for j,(X,Y,r,*_) in enumerate(records):
            d=((x-X)**2+(y-Y)**2)**.5
            if d<=r+1e-8:cost[i,j]=d
    ii,jj=linear_sum_assignment(cost);return {A[i][0]:records[j][3:] for i,j in zip(ii,jj) if cost[i,j]<1e6}
@lru_cache(maxsize=8192)
def same2(a,b):
    layers=[]
    for v in (a,b):
        m=np.zeros((720,1280),np.uint8);cv2.drawContours(m,[np.rint(np.array(v).reshape(-1,2)).astype(np.int32)],-1,1,cv2.FILLED);layers.append(m)
    n=cv2.countNonZero(cv2.bitwise_or(*layers));return n>0 and cv2.countNonZero(cv2.bitwise_and(*layers))/n>=.80
def main():
    oldmod=importlib.util.spec_from_file_location('previous_vst_audit',R/'vacancy_silhouette_transfer'/'audit.py');mod=importlib.util.module_from_spec(oldmod);oldmod.loader.exec_module(mod)
    F,_=inputs();plan=json.loads((C/'pairs.json').read_bytes());pred=json.loads((C/'pred.json').read_bytes());res=json.loads((O/'results.json').read_bytes());assert sha((C/'pred.json').read_bytes())==res['frozen_predictions'] and sha((C/'pairs.json').read_bytes())==res['frozen_pairs']==pred['plan']
    states=images=0;out={}
    for g,rows in plan.items():
        oldkeys={r['pixel'] for r in inputs()[1] if r['source']==g};allp=set();dates=Counter();B=np.asarray(F[g]['anchors'])*[1280,720,1280,720];ref,_=endpoints(g,rows);count=Counter();rows_both=[];days=set()
        for pair,pack in zip(rows,pred['sites'][g],strict=True):
            counts={'transition':[],'stable':[]};refs=[];rebuild=[];days.add(tuple(pair['day']));dates[tuple(pair['day'])]+=1;assert 180<=pair['gap']<=900
            for k,px,part in zip(pair['id'],pair['pixel'],pack,strict=True):
                assert px not in allp and px not in oldkeys;allp.add(px);images+=1
                refs.append(source_ref(B,ref[str(k)]));boxes=np.asarray(part['bb'],float).reshape(-1,4)
                # Compute all assignments once; repeated scalar IoU Hungarian would waste time.
                q=np.zeros((len(B),len(boxes)))
                for i,(x1,y1,x2,y2) in enumerate(B):
                    for j,(l,t,r,b) in enumerate(boxes):
                        ab=max(0,min(x2,r)-max(x1,l))*max(0,min(y2,b)-max(y1,t));u=(x2-x1)*(y2-y1)+(r-l)*(b-t)-ab
                        if u>0 and 2*ab>=u:q[i,j]=min(q.shape)+1+ab/u
                ii,jj=linear_sum_assignment(-q);hit={i for i,j in zip(ii,jj) if q[i,j]>0}
                s=['occupied' if i in hit else 'clear' if d is not None and 4*d[0]<3*d[1] else 'withhold' for i,d in enumerate(part['dist'])];assert s==part['states'];states+=len(s);rebuild.append(s)
            for i,(before,after) in enumerate(zip(*rebuild)):
                if before!='clear':continue
                count['start_issued']+=1
                if i not in refs[0]:count['start_unmatched']+=1;continue
                ca,pa=refs[0][i]
                if ca!=0:count['start_already_occupied']+=1;continue
                if i not in refs[1] or not same2(pa,refs[1][i][1]):count['no_comparable_end']+=1;continue
                name='transition' if refs[1][i][0]==1 else 'stable';count[name,after]+=1;counts[name].append(after!='clear')
            if all(counts.values()):rows_both.append(float(sum(counts['transition'])/len(counts['transition'])-sum(counts['stable'])/len(counts['stable'])))
        z=res['sites'][g];assert max(dates.values())<=4 and z['dates']==len(days) and z['pairs']==len(rows) and z['paired_n']==len(rows_both) and abs(z['paired_diff_sum']-sum(rows_both))<1e-9
        assert all(z['opportunities'].get(k,0)==count[k] for k in ['start_issued','start_unmatched','start_already_occupied','no_comparable_end'])
        assert all(z['end'][cat][ee]==count[cat,ee] for cat in counts for ee in ['occupied','clear','withhold']);out[g]=dict(pairs=len(rows),comparable=sum(n for k,n in count.items() if isinstance(k,tuple)))
    ans=dict(mismatches=0,endpoints=images,anchor_endpoints=states,sites=out);dump(O/'audit.json',ans);print(ans)
if __name__=='__main__':main()

