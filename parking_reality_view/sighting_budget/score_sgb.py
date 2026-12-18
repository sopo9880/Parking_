from io_sgb import *
def main():
 f=C/'schedule.json';assert rms(f)==(C/'seal.txt').read_text();sc=json.loads(f.read_bytes());seen=defaultdict(set);birth={}
 for c,k,fr,*_ in load(True):
  j=int(fr)-1;c=int(c);k=int(k)
  if 330*15<=j<600*15:
   birth[c,k]=min(j,birth.get((c,k),j))
   if j%15==0:seen[c,j//15].add(k)
 groups={}
 for g,z in sc.items():
  tri=list(map(int,g));possible={(c,k) for c,k in birth if c in tri};by={str(c):sum(cc==c for cc,k in possible) for c in tri};grid={(c,k) for c,t in seen if c in tri for k in seen[c,t]};grp={'denominators':dict(per_camera=by,all_views=len(possible),global_ids=len({k for c,k in possible}),grid_views=len(grid),grid_global=len({k for c,k in grid}))}
  for a,seq in z.items():
   obs={};prev={};maxgap=0
   for t,c in enumerate(seq,330):
    if c in prev:maxgap=max(maxgap,t-prev[c])
    prev[c]=t
    for k in seen[c,t]:obs.setdefault((c,k),15*t)
   assert len(seq)==270 and maxgap<=6 and set(obs)<=possible;lags=sorted(v-birth[k] for k,v in obs.items());grp[a]=dict(reads=len(seq),max_interread_sec=maxgap,per_camera_reads={str(c):seq.count(c) for c in tri},seen_camera_ids=len(obs),seen_global_ids=len({k for c,k in obs}),by_camera={str(c):sum(cc==c for cc,k in obs) for c in tri},median_first_delay_ticks=float(np.median(lags)),sum_first_delay_ticks=sum(lags))
  groups[g]=grp
 result=dict(groups=groups,criteria=gates(groups),schedule_sha=rms(f),source_sha=PIN);dump(O/'results.json',result);print(result['criteria'],[(a,sum(v[a]['seen_camera_ids'] for v in groups.values()))for a in 'QVAD'])
if __name__=='__main__':main()
