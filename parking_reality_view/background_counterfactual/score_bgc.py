from bc_io import *
from bg_math import count
from collections import Counter
def main():
 f=C/'choices.json';assert sha(f)==(C/'seal.txt').read_text();pub=json.loads(f.read_bytes());check(DET);check(LAB);old=json.loads(DET.read_bytes());tots={k:Counter() for k in 'OMKD'};cams={}
 with zipfile.ZipFile(LAB) as zz:
  for sc,x in pub['camera'].items():
   c=int(sc);arms={k:Counter() for k in 'OMKD'};counts=Counter()
   for t,flags in enumerate(x['flags']):
    b=asbox(old[f'{c}:{t}:-1']);gt=targets(zz,c,t+122)
    for s in 'OMKD':
     now=b if s=='O' else b[~np.asarray(flags[s],bool)];hits=count(gt,now);arms[s].update(dict(hit=hits,unmatched=len(now)-hits,missed=len(gt)-hits,kept=len(now),suppressed=len(b)-len(now)))
    counts['supported_current_boxes']+=sum(flags['supported']);counts['censored_geom_match']+=sum(flags['K_geom']);counts['insufficient_guard_veto']+=sum(u and not v for u,v in zip(flags['K_geom'],flags['supported']));counts['all_boxes']+=len(b)
   cams[sc]=dict(arms=arms,coverage=counts,probe_counts=x['probe_counts'],pixels_supported=x['pixels_supported']);[tots[k].update(arms[k]) for k in tots]
 O0,M,K,D=[tots[k] for k in 'OMKD'];dmt=O0['hit']-M['hit'];dmf=O0['unmatched']-M['unmatched'];crit=[K['unmatched']<=.9*O0['unmatched'],K['hit']>=.98*O0['hit'],dmt>0 and 2*(K['hit']-M['hit'])>=dmt,dmf>0 and 2*(O0['unmatched']-K['unmatched'])>=dmf,sum(z['arms']['K']['unmatched']<z['arms']['O']['unmatched'] and z['arms']['K']['hit']==z['arms']['O']['hit'] for z in cams.values())>=4,K['hit']>=D['hit']+10]
 r=dict(sealed=sha(f),totals=tots,by_camera=cams,criteria=crit,calibration=pub['compatibility']);dump(O/'results.json',r);print(crit,tots)
if __name__=='__main__':main()
