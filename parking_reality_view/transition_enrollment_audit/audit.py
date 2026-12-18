from context_io import *
from functools import lru_cache
from scipy.optimize import linear_sum_assignment
import importlib.util
spec=importlib.util.spec_from_file_location('nvp_check',R/'natural_vacancy_pairs/audit.py');ncheck=importlib.util.module_from_spec(spec);spec.loader.exec_module(ncheck)
@lru_cache(maxsize=18000)
def shape(flat):
    p=tuple(zip([round(float(x),3) for x in flat[::2]],[round(float(x),3) for x in flat[1::2]]))
    if p[-1]==p[0]:p=p[:-1]
    if len(p)<3:return ()
    return min(v[i:]+v[:i] for v in (p,p[::-1]) for i in range(len(v)))
def classes2(rec):
    by=defaultdict(list)
    for v in rec[1]:
        geom=shape(tuple(v['segmentation'][0]))
        if geom and cv2.contourArea(np.asarray(geom,np.float32))>0:by[geom].append(v['category_id'])
    return {x:ys[0] for x,ys in by.items() if len(ys)==1}
def rebuild(B,p):
    bb=np.asarray(p['boxes']).reshape(-1,4);q=np.zeros((len(B),len(bb)))
    for i,(x,y,X,Y) in enumerate(B):
        w=np.maximum(0,np.minimum(X,bb[:,2])-np.maximum(x,bb[:,0]));h=np.maximum(0,np.minimum(Y,bb[:,3])-np.maximum(y,bb[:,1]));inter=w*h;union=(X-x)*(Y-y)+(bb[:,2]-bb[:,0])*(bb[:,3]-bb[:,1])-inter;v=inter/np.maximum(union,1e-12);q[i]=np.where(v>=.5,min(q.shape)+1+v,0)
    ii,jj=linear_sum_assignment(q,maximize=True);idx={i for i,j in zip(ii,jj) if q[i,j]>0};states=['occupied' if i in idx else 'clear' if d and 4*d[0]<3*d[1] else 'withhold' for i,d in enumerate(p['dist'])];assert states==p['states'];return states
def main():
    F,old=inputs();earlier=json.loads(PRE.read_bytes());src=json.loads((C/'source.json').read_bytes());co=json.loads((C/'cohort.json').read_bytes());pred=json.loads((C/'blind.json').read_bytes());res=json.loads((O/'results.json').read_bytes());assert set(src)==set(co)==set(pred['sites'])
    assert sha((C/'blind.json').read_bytes())==res['blind'] and sha((C/'source.json').read_bytes())==res['source'] and sha((C/'cohort.json').read_bytes())==res['cohort']
    out={};anch=img=cases=ctrl=0
    for g,rows in co.items():
        ix=[r for r in old if r['source']==g];used={r['key'] for r in ix};pix={r['pixel'] for r in ix}
        for v in earlier[g]:used.update(v['id']);pix.update(v['pixel'])
        cutoff=sorted({tuple(v['date']) for v in ix})[14];ims=all_images(g);pairs=[(a,b) for a,b in zip(ims,ims[1:]) if a['id'] not in used and b['id'] not in used and tuple(a['date'])>cutoff and a['date']==b['date'] and 180<=at(b)-at(a)<=900]
        ids={str(i['id']) for pair in pairs for i in pair};ref,_=data_for(g,[(None,0,k,1) for k in ids],'spots');labels={k:classes2(v) for k,v in ref.items()};report=res['sites'][g];B=np.array(F[g]['anchors'])*[1280,720,1280,720];cn=Counter(eligible_pairs=len(pairs));pairmap=set()
        for a,b in pairs:
            aa,bb=str(a['id']),str(b['id']);pairmap.add((aa,bb));A,D=labels[aa],labels[bb];shared=A.keys()&D.keys();n=sum(A[k]==0 and D[k]==1 for k in shared)
            cn.update(dict(common=len(shared),only_first=len(A)-len(shared),only_last=len(D)-len(shared),events=n,stable=sum(A[k]==D[k]==0 for k in shared),event_pairs=int(n>0)))
        assert all(report['census'][k]==v for k,v in cn.items());data={k:Counter() for k in ('event','control')};paired=Counter();dated=Counter();places=set()
        for r,s,packet in zip(rows,src[g],pred['sites'][g],strict=True):
            assert set(s)=={'id','day','gap','sha','pixel'} and all(r[k]==v for k,v in s.items());aa,bb=map(str,r['id']);assert (aa,bb) in pairmap and not set(r['id'])&used and not set(r['pixel'])&pix and r['pixel'][0]!=r['pixel'][1]
            used.update(r['id']);pix.update(r['pixel']);dated[tuple(r['day'])]+=1;A,D=labels[aa],labels[bb];seen=[];mappings=[]
            for k,v in zip((aa,bb),packet):
                state=rebuild(B,v);seen.append(state);anch+=len(state);img+=1;mappings.append({shape(tuple(p)):i for i,(c,p) in ncheck.source_ref(B,ref[k]).items()})
            e=shape(tuple(r['event']));places.add(e);events=[k for k in A.keys()&D.keys() if A[k]==0 and D[k]==1];assert e==min(events,key=lambda q:ident(g,*r['id'],q))
            com=[k for k in A.keys()&D.keys() if A[k]==D[k]==0];assert (r['control'] is None)==(not com)
            if com:
                st=shape(tuple(r['control']));f=lambda q:cv2.contourArea(np.asarray(q,np.float32));assert st==min(com,key=lambda q:(abs(np.log(f(q)/f(e))),ident(g,*r['id'],q)));ctrl+=1
            cases+=1;which={}
            for cat,key in [('event',e),('control',None if r['control'] is None else st)]:
                if key is None:continue
                c=data[cat];c['n']+=1;i=mappings[0].get(key)
                if i is None or i!=mappings[1].get(key):c['missing_anchor']+=1;which[cat]='missing';continue
                x,y=seen[0][i],seen[1][i];c['both']+=1;c['initial_clear']+=int(x=='clear');c['end_occupied']+=int(y=='occupied');c['clear_to_occupied']+=int(x=='clear' and y=='occupied');c['clear_to_withhold']+=int(x=='clear' and y=='withhold');c['clear_to_clear']+=int(x==y=='clear');c[x+'__'+y]+=1;which[cat]=x+'__'+y
            if 'control' in which:paired[which['event'],which['control']]+=1
        assert len(dated)==report['census']['dates'] and max(dated.values())<=5 and len(places)==report['census']['distinct_event_locations'] and dict(paired)=={(x,y):n for x,y,n in report['paired']}
        assert all(dict(data[k])==report[k] for k in data);out[g]=dict(census_pairs=len(pairs),selected=len(rows),stable_pairs=data['control']['n'])
    ans=dict(mismatches=0,anchor_states=anch,originals=img,events=cases,controls=ctrl,sites=out);dump(O/'audit.json',ans);print(ans)
if __name__=='__main__':main()

