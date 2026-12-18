from ic_io import *
from collections import Counter,defaultdict
sys.path[:0]=[str(R/'external_vacancy_check'),str(R/'bay_anchor')];from geometry_check import pair
from anchor_data import data_for
def main():
 f=D/'frozen.json';assert sha(f)==(D/'seal.txt').read_text();allz=json.loads(f.read_bytes());old,ix,jj=backing();report={};cc=[]
 for site,z in allz.items():
  a=np.array(old[site]['anchors']);centers=(a[:,:2]+a[:,2:])*[640,360];rs=[(None,0,str(r['uid']),1) for kind in z.values() for r in kind];labs,ls=data_for(site,rs,'spots');res={};pos=0
  for kind,frames in z.items():
   ctr=defaultdict(Counter);sums=Counter();miss=0;improved=tied=lower=0;per=[]
   for frame in frames:
    ids=frame['ids'];key=str(frame['uid']);arms={k:set(frame[k]) for k in 'RSM'};assert len({len(v) for v in arms.values()})==1 and all(v<=set(ids) for v in arms.values());sub=defaultdict(Counter)
    if key not in labs:match={};inside=set();miss+=1
    else:inside,match,_=pair(centers,*labs[key])
    for i in ids:
     t='missing' if key not in labs else 'outside' if i not in inside else 'unmatched' if i not in match else 'occupied' if match[i] else 'vacant';sums[t]+=1
     for k,v in arms.items():
      if i in v:ctr[k][t]+=1;sub[k][t]+=1
    d=sub['R']['occupied']-sub['S']['occupied'];improved+=d>0;tied+=d==0;lower+=d<0;per.append(dict(R=sub['R']['occupied'],S=sub['S']['occupied'],M=sub['M']['occupied']))
   res[kind]=dict(frames=len(frames),absent_frames=miss,available=sums,warn={k:ctr[k] for k in 'RSM'},r_vs_s_frames=[improved,tied,lower],per_frame=per)
  n=res['new'];o=res['old'];a=n['available'];b=o['available'];r=n['warn']['R'];rr=o['warn']['R'];ci=[a['occupied']>0 and r['occupied']>=.70*a['occupied'],a['vacant']>0 and r['vacant']<=.15*a['vacant'],r['occupied']>n['warn']['S']['occupied'],r['occupied']>n['warn']['M']['occupied'],b['occupied']>0 and rr['occupied']>=.5*b['occupied'],b['vacant']>0 and rr['vacant']<=.1*b['vacant']];cc.append(ci);report[site]=dict(sets=res,criteria=ci,spots_sha=ls);print(site,ci,[(k,dict(z['available']),z['warn']) for k,z in res.items()])
 dump(O/'results.json',dict(seal=sha(f),training=json.loads((D/'train_info.json').read_bytes()),sites=report,criteria=list(map(all,zip(*cc)))))
if __name__=='__main__':main()

