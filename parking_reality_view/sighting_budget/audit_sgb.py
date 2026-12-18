from io_sgb import *
from scipy.optimize import linear_sum_assignment
def extra(old,new):
 u=np.array(old).reshape(-1,4);v=np.array(new).reshape(-1,4)
 if not len(u) or not len(v):return len(v)
 wh=np.maximum(0,np.minimum(u[:,None,:2]+u[:,None,2:],v[:,:2]+v[:,2:])-np.maximum(u[:,None,:2],v[:,:2]));intr=np.prod(wh,axis=2);eligible=intr>=.15*(np.prod(u[:,2:],1)[:,None]+np.prod(v[:,2:],1)-intr);i,j=linear_sum_assignment(-eligible.astype(int));return len(v)-int(eligible[i,j].sum())
def main():
 raw=load();full=load(True);d=defaultdict(list)
 for c,j,*b in raw:
  a=int(j)-1
  if a>=0 and a%15==0:d[int(c),a//15].append(b)
 tab={};cell=0
 for c in (1,2,3,4):
  for age in range(1,7):
   arr=[(min(2,len(d[c,t-age])),len(d[c,t]),extra(d[c,t-age],d[c,t])) for t in range(age,270)];cell+=len(arr)
   for k in range(3):
    sub=[v for v in arr if v[0]==k]
    tab[c,age,k]=[(sum(v[h] for v in sub)+5*sum(v[h] for v in arr)/len(arr))/(len(sub)+5) for h in (1,2)]
 schedule=json.loads((C/'schedule.json').read_bytes());r=json.loads((O/'results.json').read_bytes());assert r['schedule_sha']==rms(C/'schedule.json');mem=defaultdict(list);first={}
 for c,k,j,*rest in full:
  c,k,j=int(c),int(k),int(j)-1
  if 4950<=j<9000:
   first[c,k]=min(j,first.get((c,k),j))
   if j%15==0:mem[c,j//15].append(k)
 n=0
 for g,z in schedule.items():
  tri=list(map(int,g));ref=r['groups'][g];den=ref['denominators'];all_ids={v for v in first if v[0] in tri};grid={(c,k) for (c,t),vv in mem.items() if c in tri for k in vv}
  assert [len(all_ids),len({k for c,k in all_ids}),len(grid),len({k for c,k in grid})]==[den[f] for f in ['all_views','global_ids','grid_views','grid_global']]
  for arm,seq in z.items():
   seen_at={};history=defaultdict(list)
   for h,c in enumerate(seq):
    t=330+h
    if h<3 or arm=='Q':pred=tri[h%3]
    else:
     pri={}
     for ix,j in enumerate(tri):
      t0=history[j][-1];lag=t-t0;bucket=min(2,len(d[j,t0]));modelcam=tri[(ix+1)%3] if arm=='D' else j
      pri[j]=(1,lag,lag,-j) if lag>=6 else (0,tab[modelcam,lag,bucket][0 if arm=='V' else 1],lag,-j)
     pred=sorted(tri,key=lambda j:pri[j])[-1]
    assert c==pred;history[c].append(t);n+=1
    for k in mem[c,t]:seen_at.setdefault((c,k),t)
   e=ref[arm];lags=sorted(15*s-first[k] for k,s in seen_at.items())
   assert [len(seen_at),len({k for c,k in seen_at}),sum(lags),float(np.median(lags))]==[e[f] for f in ['seen_camera_ids','seen_global_ids','sum_first_delay_ticks','median_first_delay_ticks']]
   assert e['by_camera']=={str(j):sum(c==j for c,k in seen_at) for j in tri} and e['max_interread_sec']==max(y-x for v in history.values() for x,y in zip(v,v[1:]))
 g=r['groups'];dp=lambda arm:sum(k[arm]['seen_camera_ids'] for k in g.values());qs=[dp('A')/dp('Q')>=1.03,sum(k['A']['seen_camera_ids']>k['Q']['seen_camera_ids'] for k in g.values())>=3,dp('A')/dp('V')>=1.01,min(v['A']['seen_global_ids']-v['Q']['seen_global_ids'] for v in g.values())>=0,not any(20*(v['Q']['by_camera'][j]-q)>v['denominators']['per_camera'][j] for v in g.values() for j,q in v['A']['by_camera'].items()),dp('A')-dp('D')>0]
 assert qs==r['criteria'];out=dict(mismatches=0,training_pair_scores=cell,schedule_choices=n,assessed_triples=len(g),gates=len(qs));dump(O/'audit.json',out);print(out)
if __name__=='__main__':main()
