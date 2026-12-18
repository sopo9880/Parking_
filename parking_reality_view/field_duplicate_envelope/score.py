from fd_obs import *
from sst_stats import channel,independent
from fde_stats import calc,interval
from scipy.optimize import linear_sum_assignment
from collections import defaultdict
def main():
 s=json.loads((ST/'seal.json').read_bytes());assert s['code']==code() and sha((ST/'seal.json').read_bytes())==json.loads((OUT/'seal.json').read_bytes())['seal'];_,rows=source('site');use=sample(rows)
 sys.path.insert(0,str(ROOT/'overlap_evidence'));from points import evaluations,references,archive,assignments
 rfs=references();cam={p:k for k,z in rfs.items()for p in z['all']};ev=defaultdict(list)
 for p,frame,t,_,label,_,_ in evaluations(archive()):ev[str(frame)].append((p,t,label))
 assert len(ev)==42 and sum(map(len,ev.values()))==47
 gtfile=Path(os.environ['LOCALAPPDATA'])/'ParkingDetectorQuality'/'field-counts-private.json';raw=gtfile.read_bytes();assert sha(raw)=='1f58ece03307cb39b58b3a7e855dbc93b031fc240bf14635210cf14a0278d7e1';gt=np.array(json.loads(raw)['truth'],int)[30:];assert gt.shape==(94,3)
 cnt={a:{}for a in 'OBMQ'};pos={a:{'p12':0,'p20':0,'p30':0}for a in cnt};n=ch=0
 for i,h in zip(use,s['records'],strict=True):
    r=rows[i];b=(ST/'private'/f'{i}.json').read_bytes();assert sha(b)==h;z=json.loads(b);v=z['arms']
    if r['tick'] is not None:
       for a in cnt:cnt[a][r['tick']//100]=v[a]
    for key,t,label in ev.get(r['key'],[]):
       assert round(float(r['pts']),6)==t
       if label!='OCCUPIED':continue
       n+=1;c=cam[key];refs=rfs[c]['points'];keys=list(refs);j=int(c)-1;pp=np.array(list(refs.values())).reshape(-1,2)
       for a in cnt:
          boxes=np.array(v[a][j],float).reshape(-1,4);bn=boxes/[864,486,864,486];xy=np.column_stack(((boxes[:,0]+boxes[:,2])*240/864,boxes[:,3]*270/486));dd=np.hypot(pp[:,None,0]-xy[None,:,0],pp[:,None,1]-xy[None,:,1])
          for dist in (12,20,30):
             ok,_=assignments(bn.tolist(),refs,'bottom'+str(dist));elig=dd<=dist;aa,bb=linear_sum_assignment(np.where(elig,min(dd.shape)+1-dd/(max(float(dd.max(initial=0)),1)+1),0),maximize=True);other={keys[idx]for idx,kk in zip(aa,bb)if elig[idx,kk]};assert (key in ok)==(key in other);pos[a]['p'+str(dist)]+=int(key in ok);ch+=1
 assert n==45;ms={};vv={}
 for a,cc in cnt.items():
    assert sorted(cc)==list(range(30,124));v=vv[a]=np.array([cc[k]for k in sorted(cc)],int);c=[channel(p,y)for p,y in zip(v.T,gt.T)];assert c==[independent(p,y)for p,y in zip(v.T,gt.T)];j=int((v==gt).all(1).sum());assert j==sum(tuple(u)==tuple(w)for u,w in zip(v,gt));ms[a]=dict(cam=c,joint=j,pos=pos[a])
 assert np.array_equal(vv['M'],vv['Q']);m,o=vv['M'],vv['O'];z=interval(gt,m,o);ins=(m<=gt)&(gt<=o);assert int(ins.sum())==z['inside'] and int(ins.all(1).sum())==z['joint'] and int((o-m).sum())==z['width'] and int((gt>o).sum())==z['above'] and int((gt<m).sum())==z['below']
 d=dict(methods=ms,bounds=z,tested=94,position_checks=ch,positive=n,code=s['code'],guard=s['guard']);q=calc(d);put(OUT/'measurements.json',d);put(OUT/'summary.json',q);print(q,flush=True)
if __name__=='__main__':main()
