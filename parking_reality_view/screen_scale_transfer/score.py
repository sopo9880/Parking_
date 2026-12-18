from observe import *
from sst_stats import channel,independent,calc
from collections import defaultdict
from scipy.optimize import linear_sum_assignment
def main():
 s=json.loads((ST/'seal.json').read_bytes());assert all(sha((P/n).read_bytes())==h for n,h in s['code'].items());_,rows=source('site');use=sample(rows);assert len(s['records'])==len(use)
 sys.path.insert(0,str(ROOT/'overlap_evidence'))
 from points import evaluations,references,archive,assignments
 rfs=references();cam={p:k for k,z in rfs.items() for p in z['all']};ev=defaultdict(list)
 for p,f,t,_,label,_,_ in evaluations(archive()):ev[str(f)].append((p,t,label))
 assert len(ev)==42 and sum(len(v) for v in ev.values())==47 and set(ev)=={r['key'] for r in rows if r['review_key']}
 ref=Path(os.environ['LOCALAPPDATA'])/'ParkingDetectorQuality/field-counts-private.json';x=ref.read_bytes();assert sha(x)=='1f58ece03307cb39b58b3a7e855dbc93b031fc240bf14635210cf14a0278d7e1';gt=np.asarray(json.loads(x)['truth'],int)[30:];assert gt.shape==(94,3)
 counts={a:{} for a in A};pos={a:{'p12':0,'p20':0,'p30':0} for a in A};checks=positive=0
 for i,h in zip(use,s['records'],strict=True):
    r=rows[i];file=(ST/'predictions'/(str(i)+'.json')).read_bytes();assert sha(file)==h;z=json.loads(file);arm=z['counts'];assert z['pix']==r['pixel'] and all(len(arm[a])==3 for a in A)
    if r['tick'] is not None:
        for a in A:counts[a][r['tick']//100]=arm[a]
    for key,t,label in ev.get(r['key'],[]):
        assert round(float(r['pts']),6)==t
        if label!='OCCUPIED':continue
        positive+=1;c=cam[key];refs=rfs[c]['points'];keys=list(refs);j=int(c)-1;pp=np.asarray(list(refs.values()),float).reshape(-1,2)
        for a in A:
            boxes=np.asarray(arm[a][j],float).reshape(-1,4);bn=boxes/[864,486,864,486];xy=np.column_stack(((boxes[:,0]+boxes[:,2])*240/864,boxes[:,3]*270/486));dd=np.hypot(pp[:,None,0]-xy[None,:,0],pp[:,None,1]-xy[None,:,1])
            for dist in (12,20,30):
                hit,_=assignments(bn.tolist(),refs,'bottom'+str(dist));mx=min(dd.shape);elig=dd<=dist;aa,bb=linear_sum_assignment(np.where(elig,mx+1-dd/(max(float(dd.max(initial=0)),1)+1),0),maximize=True);other={keys[jj] for jj,kk in zip(aa,bb) if elig[jj,kk]};assert (key in hit)==(key in other);pos[a]['p'+str(dist)]+=int(key in hit);checks+=1
 assert positive==45;methods={}
 for a in A:
    assert sorted(counts[a])==list(range(30,124));v=np.asarray([counts[a][i]for i in sorted(counts[a])],int);assert v.shape==gt.shape
    cc=[channel(p,y) for p,y in zip(v.T,gt.T)];assert cc==[independent(p,y)for p,y in zip(v.T,gt.T)]
    j=int((v==gt).all(axis=1).sum());assert j==sum(tuple(t)==tuple(u) for t,u in zip(v,gt));methods[a]=dict(cam=cc,joint=j,pos=pos[a])
 d=dict(tested=94,reviews=len(ev),positives=positive,checks=checks,cached=498,methods=methods,engine=s['engine'],code=s['code']);q=calc(d);put(OUT/'measurements.json',d);put(OUT/'summary.json',q);print('gates',q['criteria'],'position checks',checks)
 for a,v in q['summary'].items():print(a, {k:v[k] for k in ('ae','mae','joint','stable_pairs','false_change','pos')},[c['ae'] for c in methods[a]['cam']])
if __name__=='__main__':main()
