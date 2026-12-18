from spi_obs import *
from spi_stats import calc
from collections import Counter,defaultdict
from scipy.optimize import linear_sum_assignment
from sst_stats import channel,independent
def main():
 s=checked(ST/'seal.json',json.loads((OUT/'seal.json').read_bytes())['seal']);assert s['code']==code()
 _,rows=source('site');ids=sample(rows);raw=(BASE/'ParkingDetectorQuality/field-counts-private.json').read_bytes();assert sha(raw)=='1f58ece03307cb39b58b3a7e855dbc93b031fc240bf14635210cf14a0278d7e1';y=np.array(json.loads(raw)['truth'],int)[30:];assert y.shape==(94,3)
 sys.path.insert(0,str(ROOT/'overlap_evidence'));from points import evaluations,references,archive,assignments
 rf=references();cam={p:k for k,z in rf.items()for p in z['all']};ev=defaultdict(list)
 for p,key,t,_,label,_,_ in evaluations(archive()):ev[str(key)].append((p,t,label))
 assert len(ev)==42 and sum(map(len,ev.values()))==47
 cc={a:{}for a in ARMS};hit=Counter();tot=0
 for n,(i,h) in enumerate(zip(ids,s['field'],strict=True)):
    r=rows[i];v=checked(ST/'private'/f'f{n}.json',h)['arms']
    if r['tick'] is not None:
       for a in ARMS:cc[a][r['tick']//100]=v[a]
    for key,t,label in ev.get(r['key'],[]):
       assert round(r['pts'],6)==t
       if label!='OCCUPIED':continue
       tot+=1;c=cam[key];j=int(c)-1;refs=rf[c]['points'];keys=list(refs);pts=np.array(list(refs.values()),float)
       for a in ARMS:
          b=np.array(v[a][j],float).reshape(-1,4);found,_=assignments((b/[864,486,864,486]).tolist(),refs,'bottom20');q=np.column_stack(((b[:,0]+b[:,2])*240/864,b[:,3]*270/486));ds=np.linalg.norm(pts[:,None]-q[None,:],axis=2);m=ds<=20;u,w=linear_sum_assignment(np.where(m,1+min(ds.shape)-ds/(max(ds.max(initial=0),1)+1),0),maximize=True);chk={keys[x]for x,z in zip(u,w) if m[x,z]};assert (key in found)==(key in chk);hit[a]+=int(key in found)
 assert tot==45;field={}
 for a in ARMS:
    assert sorted(cc[a])==list(range(30,124));z=np.array([cc[a][k]for k in sorted(cc[a])]);res=Counter()
    for x,t in zip(z.T,y.T):
       c=channel(x,t);assert c==independent(x,t);res.update(c)
    field[a]=dict(**res,joint=int((z==y).all(1).sum()),p20=hit[a]);assert field[a]['joint']==sum(list(u)==list(v)for u,v in zip(z,y))
 base=json.loads((ROOT/'reports/panel-resolution-choice/measurements.json').read_bytes());fde=json.loads((fd.OUT/'summary.json').read_bytes())
 for a,k in (('O','N'),('S','S')):
    for t in ('ae','joint','false_change','p20'):assert field[a][t]==base['field'][k][t]
 for t in ('ae','joint','false_change'):assert field['M'][t]==fde['methods']['M'][t]
 assert field['M']['p20']==fde['methods']['M']['pos']['p20'];from bridge import arch,SETS
 from registry import meta_doc
 from geometry import boxes_xyxy,allowed
 sys.path.insert(0,str(ROOT/'mirror_compute'));from mirror import match
 sys.path.insert(0,str(ROOT/'batch_isolation'));from bis_match import matches
 annot={};ims={}
 for ds in SETS:
    doc=meta_doc(arch(ds));ims[ds]={r['id']:r for r in doc['images']};annot[ds]=defaultdict(list)
    for v in doc['annotations']:annot[ds][v['image_id']].append(v)
 pub={a:{ds:Counter()for ds in SETS}for a in ARMS}
 for n,(g,h) in enumerate(zip(pr.bundles(),s['public'],strict=True)):
    v=checked(ST/'private'/f'p{n}.json',h)
    for k,((ds,_),key) in enumerate(zip(g,v['keys'],strict=True)):
       zone=ims[ds][key]['annotationsRectangle'];gt=boxes_xyxy(annot[ds][key]);gt=gt[allowed(gt,zone,False)]
       for a in ARMS:
          b=np.asarray(v['arms'][a][k],float).reshape(-1,4);b=b[allowed(b,zone,False)];m={str(round(t*100)):len(match(b,gt,t))for t in (.5,.75)};assert [m[str(round(t*100))]for t in (.5,.75)]==[len(matches(b,gt,t))for t in (.5,.75)]
          pub[a][ds].update(n=1,gt=len(gt),pred=len(b),t50=m['50'],t75=m['75'],ae=abs(len(b)-len(gt)))
 for a,k in (('O','N'),('S','S')):
    for ds in SETS:
       ve=base['public'][k]['src'][ds];vv=pub[a][ds];assert (vv['n'],vv['gt'],vv['pred'],vv['t50'],vv['ae'])==(ve['n'],ve['gt'],ve['pred'],ve['tp'],ve['ae'])
 d=dict(code=code(),field=field,public=pub,positive=tot,position_checks=tot*len(ARMS),public_match_checks=192*2*len(ARMS));q=calc(d);put(OUT/'measurements.json',d);put(OUT/'summary.json',q);print(q['criteria'],[(a,field[a]['ae'],field[a]['joint'],field[a]['p20'],round(q['public'][a]['all']['f50'],4))for a in ARMS])
if __name__=='__main__':main()

