from common import *
from vop import *
from anchor_data import data_for
from geometry_check import pair
from collections import defaultdict,Counter
def main():
 f=D/'frozen.json';assert sha(f)==(D/'seal.txt').read_text();vf=json.loads(f.read_bytes());old,_,ep=inputs();result={};crit=[]
 for site,sv in old.items():
  rows=sv['rows'];raw=np.array(sv['anchors']);cn=(raw[:,:2]+raw[:,2:])*[640,360];pts=grid(raw);ref=[(None,0,str(z['uid']),1) for z in rows];cars,ca=data_for(site,ref,'cars');spots,sp=data_for(site,ref,'spots');cube=defaultdict(Counter);days=defaultdict(Counter);kept=0
  for r,b in zip(rows,vf[site],strict=True):
   key=str(r['uid']);ids=b['J'];assert r['index']==b['index'] and len(b['H'])==len(b['X'])==len(b['M']);h,x,m=map(set,(b['H'],b['X'],b['M']));assert key in spots
   area,match,_=pair(cn,*spots[key]);zone,labels=cars.get(key,(None,[]));pt=pts[ids];known=verified(pt,zone) if key in cars else np.zeros(len(ids),bool);pos=warn(projected(pt,labels));d=days[str(r['day'])];kept+=1
   for j,i in enumerate(ids):
    tag='outside' if i not in area else 'unmatched' if i not in match else 'occupied' if match[i] else 'vacant';c=cube[tag]
    v='unknown' if not known[j] else 'projected' if pos[j] else 'clear';c[v]+=1
    for arm,ss in [('H',h),('X',x),('M',m)]:
     if i in ss:c[arm+'_'+v]+=1
    if v=='projected':d['ref']+=1;d['hit']+=i in h
  c=sum(cube.values(),Counter());mi=cube['outside']+cube['unmatched'];valid=sum(v['ref']>0 for v in days.values());hit=sum(v['hit']>0 for v in days.values());nc=c['H_projected']+c['H_clear'];ci=[mi['projected']>=10,mi['projected']>0 and mi['H_projected']>=.6*mi['projected'],nc>0 and c['H_projected']>=.8*nc,c['H_projected']>c['X_projected'],c['H_projected']>c['M_projected'],valid>0 and hit>=.6*valid];crit.append(ci);result[site]=dict(frames=kept,rows=dict(cube),totals=c,days_positive=valid,days_hit=hit,criteria=ci,cars_sha=ca,spots_sha=sp);print(site,dict(c),dict(mi),ci)
 dump(O/'results.json',dict(seal=sha(f),sites=result,criteria=list(map(all,zip(*crit)))))
if __name__=='__main__':main()

