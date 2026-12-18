from rg_io import *
from road import *
from collections import Counter,defaultdict
def accumulate():
 seal=D/'seal.json';assert sha(seal)==(D/'seal.txt').read_text();man=json.loads(seal.read_bytes());s=defaultdict(Counter);frames=defaultdict(lambda:defaultdict(list));labels=files('testannot');assert set(f.name for f in labels)==set(man)
 for f in labels:
  q=MASK/f.name;assert sha(q)==man[f.name];raw=np.asarray(Image.open(q));gt=np.asarray(Image.open(f));assert gt.ndim==2 and gt.shape==raw.shape and gt.min()>=0 and gt.max()<=11;d=arms(raw);a=d['B']&~d['S'];assert not (d['S']&~d['B']).any() and not (d['B']&~d['R']).any();assert not (a&np.isin(raw,[20,80,83,102])).any();key=f.name.split('_')[0]
  for group in ('all',key):
   c=s[group];c['images']+=1;c['pixels']+=gt.size;c['valid']+=int((gt!=11).sum());c['seed_empty']+=int(not seed(d['R']).any());c['R_true_missed_by_S']+=int(np.sum(d['R']&~d['S']&(gt==3)))
   for k,mask in d.items():
    res=confusion(mask,gt)
    for n,t in zip(('tp','fp','fn'),res):c[k+'_'+n]+=t
    if jacc(res) is not None:frames[group][k].append(jacc(res))
   for label in range(12):c['added_gt_'+str(label)]+=int(np.sum(a&(gt==label)))
   v=[jacc(confusion(d[k],gt)) for k in ('B','S')];c['undefined_pairs']+=int(None in v)
   if None not in v:c['better' if v[0]>v[1] else 'worse' if v[0]<v[1] else 'same']+=1
 return s,frames
def detail(c,frames):
 out={}
 for k in 'RSBI':
  a,b,n=[c[k+'_'+m] for m in ('tp','fp','fn')];out[k]=dict(iou=jacc([a,b,n]),image_mean_iou=sum(frames[k])/len(frames[k]) if frames[k] else None,precision=a/(a+b) if a+b else None,recall=a/(a+n) if a+n else None)
 return out
def main():
 ss,frames=accumulate();rates={k:detail(v,frames[k]) for k,v in ss.items()};c=ss['all'];r=rates['all'];added=sum(c['added_gt_'+str(n)] for n in range(11));gains=[v['B']['iou']-v['S']['iou'] for k,v in rates.items() if k!='all'];crit=[r['B']['iou']>=r['S']['iou']+.005,c['R_true_missed_by_S']>0 and c['added_gt_3']>=.25*c['R_true_missed_by_S'],added>0 and c['added_gt_3']>=.8*added,added>0 and c['added_gt_4']<=.05*added,r['B']['iou']>=r['I']['iou']+.002,len(gains)>=2 and min(gains)>=0 and max(gains)>=.005];out=dict(seal=sha(D/'seal.json'),criteria=crit,counts=ss,metrics=rates);dump(O/'results.json',out);print(crit,r);print('recover',c['added_gt_3'],c['R_true_missed_by_S'],'sidewalk',c['added_gt_4'],'valid added',added,'direction',c['better'],c['same'],c['worse'])
if __name__=='__main__':main()

