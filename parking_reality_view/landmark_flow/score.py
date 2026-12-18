from lfio import *
from collections import Counter,defaultdict
def main():
 f=D/'frozen.json';assert sha(f)==(D/'seal.txt').read_text();z=json.loads(f.read_bytes());old=priors();cc=[];sites={}
 for site,ss in z.items():
  arms={k:Counter() for k in 'FGZP'};ref=Counter();hit=Counter();no=Counter();sub=defaultdict(Counter);pairs=0
  for gt in pg.sp.imgs(site,True):
   y=np.array(pg.Image.open(gt));tips=pg.tips(y==2);pos=[pg.category(y,*p) for p in tips];ref.update(pos);q=ss[gt.name];src=old[site][gt.name];obs=[src['pts'][i] for i in src['arms']['G']];assignment=pg.pair(obs,tips);arms['G'].update(pos[assignment[i]] if i in assignment else 'unmatched' for i in range(len(obs)));left=[j for j in range(len(tips)) if j not in set(assignment.values())];pairs+=q['prior'] is not None
   for k in 'FZP':
    pts=q['new'][k];mp=pg.pair(pts,[tips[j] for j in left]);s=Counter(pos[left[mp[i]]] if i in mp else 'unmatched' for i in range(len(pts)));arms[k].update(s);hit[k]+=s['pos']>0;no[k]+=len(pts)==0;sub[gt.name.split('_')[0]][k]+=s['pos']
  g,f,z0,p=[arms[k] for k in 'GFZP'];bad=lambda a:a['neg']+a['unmatched'];miss=ref['pos']-g['pos'];v=[f['pos']>=20,miss>0 and f['pos']>=.05*miss,sum(f.values())>f['unknown'] and f['pos']>=.60*(sum(f.values())-f['unknown']),z0['pos']>0 and f['pos']>=1.2*z0['pos'],bad(p)>0 and bad(f)<=.70*bad(p),hit['F']>=10];cc.append(v);sites[site]=dict(methods=arms,reference=ref,missed_by_G=miss,linked_frames=pairs,hit_frames=hit,no_new_frames=no,positive_by_sequence=sub,criteria=v);print(site,arms,ref,miss,hit,v)
 dump(O/'results.json',dict(seal=sha(D/'frozen.json'),sites=sites,criteria=list(map(all,zip(*cc)))))
if __name__=='__main__':main()
