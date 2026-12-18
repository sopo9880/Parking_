from ds_io import *
from collections import Counter,defaultdict
def tally(a,g):
 valid=g!=11;rr=(a==1)&valid;ss=(a==0)&valid
 return Counter(raw_road=int(np.sum(a==1)),raw_side=int(np.sum(a==0)),road_issued=int(rr.sum()),side_issued=int(ss.sum()),road_correct=int(np.sum(rr&(g==3))),side_correct=int(np.sum(ss&(g==4))),pavement_as_road=int(np.sum(rr&(g==4))),road_as_side=int(np.sum(ss&(g==3))))
def metrics(z,n):
 ratio=lambda a,b:a/b if b else None
 return dict(accuracy=ratio(z['road_correct']+z['side_correct'],z['road_issued']+z['side_issued']),coverage=ratio(z['road_issued']+z['side_issued'],n),road_precision=ratio(z['road_correct'],z['road_issued']),side_precision=ratio(z['side_correct'],z['side_issued']))
def main():
 q=D/'seal.json';assert sha(q)==(D/'seal.txt').read_text();man=json.loads(q.read_bytes());both={};stats={}
 for phase in ('new','repeat'):
  agg=defaultdict(Counter);total=Counter();eqs=0
  for f in files(phase,True):
   pack=D/phase/(f.stem+'.npz');assert sha(pack)==man[phase+'/'+pack.name][0];x=np.load(pack);g=np.asarray(Image.open(f)).ravel()[x['pos']];total['images']+=1;total['count']+=len(g);total['valid']+=int(np.sum(g!=11));total['road']+=int(np.sum(g==3));total['side']+=int(np.sum(g==4));total['other_valid']+=int(np.sum(~np.isin(g,[3,4,11])))
   for k in x.files:
    if k!='pos':agg[k].update(tally(x[k],g))
   for k in 'GUK':
    for label in (0,1):assert np.sum(x[k]==label)==np.sum(x['E'+k]==label);eqs+=1
  both[phase]=dict(total=total,counts=agg,quotas=eqs);stats[phase]={k:metrics(z,total['valid']) for k,z in agg.items()}
 r=stats['new'];n=both['new']['counts'];g,e,u,eu=[r[k] for k in ('G','EG','U','EU')];z=n['G'];q0=n['EG'];delta=lambda a,b:a['accuracy']-b['accuracy'] if a['accuracy'] is not None and b['accuracy'] is not None else float('-inf')
 crit=[g['coverage']>=.25,delta(g,e)>=.02,q0['pavement_as_road']>0 and z['pavement_as_road']<=.8*q0['pavement_as_road'],q0['road_correct']>0 and z['road_correct']>=.95*q0['road_correct'],all(g[c] is not None and e[c] is not None and g[c]>=e[c] for c in ('road_precision','side_precision')),delta(g,e)>=delta(u,eu)+.01];out=dict(seal=sha(q),criteria=crit,sets=both,metrics=stats);dump(O/'results.json',out);print(crit,stats['new']);print(n['G'],n['EG'])
if __name__=='__main__':main()

