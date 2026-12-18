from ep_io import *
from collections import Counter,defaultdict
sys.path[:0]=[str(R/'bay_anchor'),str(R/'bay_heatmap')];from anchor_data import data_for
from math_bay import grid,zone_mask,label,matches
def precision(c):
 n=c['vacant']+c['occupied']+c['unmatched'];return c['vacant']/n if n else None
def main():
 f=D/'frozen.json';assert sha(f)==(D/'seal.txt').read_text();mix=json.loads(f.read_bytes())['sites'];old,_=source();report={};criteria=[]
 for g,z in old.items():
  pos=np.asarray(z['anchors']);pts=grid((pos[:,:2]+pos[:,2:])*[640,360],(720,1280));rows=z['rows'];labs,_=data_for(g,[(None,0,str(r['uid']),1) for r in rows],'spots');tot=defaultdict(Counter);days=defaultdict(lambda:defaultdict(Counter));n=0
  for ref,cur in zip(rows,mix[g]['rows']):
   assert ref['index']==cur['index'];tags={k:ref[k] for k in ('B','V','Q')};tags.update({k:cur[k] for k in ('F','J','M')});assert all(len(tags[k])==len(ref['V']) and set(tags[k])<=set(tags['B']) for k in ('V','Q','F','J','M'))
   info=labs.get(str(ref['uid']))
   if info is None:continue
   n+=1;within=np.flatnonzero(zone_mask(pts,info[0],(720,1280)));t=label(info,(720,1280));mp={int(within[i]):int(t[j,3]) for i,j in matches(pts[within],t)};zone=set(within)
   for k,op in tags.items():
    a=Counter(selected=len(op))
    for i in op:a['outside' if i not in zone else 'unmatched' if i not in mp else 'occupied' if mp[i] else 'vacant']+=1
    tot[k].update(a);days[str(ref['day'])][k].update(a)
  base=json.loads((R/'reports/external-vacancy-check/results.json').read_bytes())['sites'][g];assert all(tot[k]==Counter(base['methods'][k]) for k in 'BVQ');c=tot['J'];v=tot['V'];jp=precision(c);vp=precision(v);dd=[(precision(d['J']),precision(d['V'])) for d in days.values() if precision(d['J']) is not None and precision(d['V']) is not None];better=sum(a>=b for a,b in dd);cr=[jp>=vp+.03,v['occupied']>0 and c['occupied']<=.8*v['occupied'],c['vacant']>=v['vacant'],jp>precision(tot['F']),jp>=precision(tot['M'])+.05,len(dd)>0 and better>=.6*len(dd)];criteria.append(cr);report[g]=dict(frames=n,eligible=mix[g]['eligible'],fallback=mix[g]['fallback'],methods=tot,day_noninferior=better,day_valid=len(dd),by_day=[dict(m) for m in days.values()],criteria=cr);print(g,cr,dict(tot))
 out=dict(seal=sha(f),criteria=[all(v) for v in zip(*criteria)],sites=report);dump(O/'results.json',out);print(out['criteria'])
if __name__=='__main__':main()

