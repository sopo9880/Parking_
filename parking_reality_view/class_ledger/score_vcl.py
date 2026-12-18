from vcl_io import *
from vcl import *
from collections import Counter,defaultdict
def totals():
 zf=D/'sealed.json';assert sha(zf)==(D/'seal.txt').read_text();seals=json.loads(zf.read_bytes());check(LAB);tot={};cams={};checks=[];ep={}
 for phase in ('early','late'):
  group=defaultdict(Counter);allcams=Counter()
  with zipfile.ZipFile(LAB) as z:
   for c in range(6):
    f=D/f'cam-{c}.json';assert sha(f)==seals[str(c)];rows=json.loads(f.read_bytes());s=Counter()
    for j,row in enumerate(rows):
     if (j<121)!=(phase=='early'):continue
     car=targets(z,c,j+1).tolist();bus=buses(z,c,j+1);both=car+bus;d=methods(row);out={};g=group[j+1]
     s['frames']+=1;s['true_car']+=len(car);s['true_bus']+=len(bus);g['bus']+=len(bus)
     for k,ii in d.items():
      tgt=car if k=='C' else both if k in 'UV' else bus;mp=match([row[t][1] for t in ii],tgt);out[k]={ii[a]:b for a,b in mp.items()};s[k+'_issued']+=len(ii);s[k+'_hit']+=len(mp)
      if k=='V':
       for h in ii:
        t=out[k].get(h);label='na' if t is None else 'car' if t<len(car) else 'bus';s[f'V_class{row[h][0]}_{label}']+=1
     for k in 'GWT':
      sv=set(out['S'].values());hv=set(out[k].values());s[k+'_gained']+=len(hv-sv);s[k+'_lost']+=len(sv-hv);g[k+'_gained']+=len(hv-sv);s[k+'_delta_unassigned']+=(len(d[k])-len(out[k]))-(len(d['S'])-len(out['S']))
     checks.append((phase,c,j,tuple((k,tuple(sorted(v.items()))) for k,v in out.items())))
    cams[phase+'_'+str(c)]=s;allcams.update(s)
  seq=[];prior=None
  for j,g in sorted(group.items()):
   if not g['bus']:continue
   if prior!=j-1:seq.append(Counter())
   seq[-1].update(g);prior=j
  tot[phase]=allcams;ep[phase]=dict(labeled_runs=len(seq),G_gained_runs=sum(a['G_gained']>0 for a in seq),labeled_frames=sum(a['bus']>0 for a in group.values()))
 t=tot['late'];inc=t['G_hit']-t['S_hit'];issued=t['G_issued']-t['S_issued'];cr=[inc>=2,issued>0 and 4*inc>=issued,t['G_lost']==0,t['G_hit']>=t['W_hit'] and t['G_delta_unassigned']<=t['W_delta_unassigned'] and (t['G_hit']>t['W_hit'] or t['G_delta_unassigned']<t['W_delta_unassigned']),sum(cams['late_'+str(c)]['G_hit']>cams['late_'+str(c)]['S_hit'] for c in range(6))>=2,ep['late']['G_gained_runs']>=2]
 return dict(seal=sha(zf),phases=tot,cameras=cams,episodes=ep,criteria=cr),checks
if __name__=='__main__':
 r,_=totals();dump(O/'results.json',r);print(r['criteria'],r['phases']['late'],r['episodes'])

