from gs_io import *
from swap import *
from collections import Counter
def main():
 q=C/'sealed.json';assert sha(q)==(C/'seal.txt').read_text();seals=json.loads(q.read_bytes());check(DET);check(LAB);old=json.loads(DET.read_bytes());total=Counter();cams={}
 with zipfile.ZipFile(LAB) as z:
  for c in range(6):
   f=C/f'cam-{c}.json';assert sha(f)==seals[str(c)];s=Counter()
   for j,obs in enumerate(json.loads(f.read_bytes())):
    gt=targets(z,c,j+122);o=asbox(old[f'{c}:{j}:-1']);arms,join=alternatives(o,obs['y'],obs['m']);assert [list(v) for v in sorted(join.items())]==obs['join'];s['annotations']+=len(gt);s['linked_models']+=len(join);s['fallback']+=obs['fallback'];s['frames']+=1
    for cut in (.5,.75):
     out={k:pairs(bb,gt,cut) for k,bb in arms.items()};suffix=str(round(100*cut))
     for k,u in out.items():s[k+'_hit'+suffix]+=len(u)
     if cut==.5:
      for k,bb in arms.items():s[k+'_issued']+=len(bb)
      oldg=set(out['O'].values());xg=set(out['X'].values());s['lost_gt']+=len(oldg-xg);s['gained_gt']+=len(xg-oldg);s['same_source_different_gt']+=sum(out['O'][i]!=out['X'][i] for i in out['O'].keys()&out['X'].keys());s['old_unmatched_supported_by_other_model']+=len(join.keys()-out['O'].keys())
   cams[c]=s;total.update(s)
 t=total;diff=t['Y_hit50']-t['O_hit50'];crit=[t['X_hit50']>=1.03*t['O_hit50'],t['X_hit75']>=1.05*t['O_hit75'],t['lost_gt']<=.02*t['O_hit50'],sum(v['X_hit50']>=v['O_hit50'] for v in cams.values())>=4 and sum(v['X_hit50']>v['O_hit50'] for v in cams.values())>=2,t['same_source_different_gt']<=5,diff>0 and 2*(t['X_hit50']-t['O_hit50'])>=diff];dump(O/'results.json',dict(seal=sha(q),by_camera=cams,total=t,criteria=crit));print(crit,t)
if __name__=='__main__':main()
