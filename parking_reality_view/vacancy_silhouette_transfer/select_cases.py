from shared import *
from collections import defaultdict,Counter
def main():
    C.mkdir(exist_ok=True);plan={}
    for g in PINS:
        z,ix,images,ref,sp=by_site(g);B=np.asarray(z['anchors'])*[1280,720,1280,720];days=[tuple(r['date']) for r in ix];R0={str(r['uid']):r for r in z['rows']};occupied=defaultdict(list);empty=defaultdict(list);bases=[]
        for j,r in enumerate(ix):
            k=str(r['key']);state=spot_ref(B,sp[k]);anns=ref[k][1]
            for a,s in state.items():
                if s=='vacant':
                    empty[a].append(j)
                    if k in R0 and a in R0[k]['V']:bases.append((rank(g,k,a),j,a))
            good=strong_edges(B,anns,ref[k][0])[:,3]
            for a in np.flatnonzero(good):
                if state.get(a)!='occupied':continue
                l,t,r,b=B[a];cx,cy=(l+r)/2,(t+b)/2;matches=[]
                for ci,ann in enumerate(anns):
                    x,y,w,h=ann['bbox'];inter=max(0,min(r,x+w)-max(l,x))*max(0,min(b,y+h)-max(t,y))
                    if inter*3<(r-l)*(b-t)+w*h:continue
                    if any(cv2.pointPolygonTest(c.astype(np.float32),(cx,cy),False)>=0 for c in contour(ann)):matches.append(ci)
                if len(matches)==1:occupied[int(a)].append((j,matches[0]))
        rows=[];anc=set();base_ids=set();per=Counter()
        for _,j,a in sorted(bases):
            if len(rows)>=24:break
            if a in anc or j in base_ids or per[days[j]]>=3:continue
            pos=sorted((q for q in occupied[a] if days[q[0]]<days[j]),key=lambda q:rank(g,a,j,*q));neg=sorted((e for e in empty[a] if days[e]<days[j]),key=lambda e:rank(g,a,j,'P',e))
            found=None
            for occ,ci in pos:
                donor=ref[str(ix[occ]['key'])][1][ci];box=bounds(donor);m=mask(donor,box);area=int(m.sum())
                if not area or 100*intrusion(ref[str(ix[j]['key'])][1],m,box)>area:continue
                for em in neg:
                    if days[em]!=days[occ] and 100*intrusion(ref[str(ix[em]['key'])][1],m,box)<=area:
                        found=[j,a,occ,ci,em,area];break
                if found:break
            if found:rows.append(found);anc.add(a);base_ids.add(j);per[days[j]]+=1
        plan[g]=rows;print(g,len(rows),len(per),flush=True)
    f=C/'plan.json';dump(f,plan);print('sealed plan',sha(f.read_bytes()))
if __name__=='__main__':main()

