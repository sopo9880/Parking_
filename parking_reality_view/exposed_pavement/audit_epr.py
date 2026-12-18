from ep_io import *
from collections import Counter,defaultdict
from statistics import median
sys.path[:0]=[str(R/'external_vacancy_check'),str(R/'bay_anchor')];from geometry_check import pair
from anchor_data import data_for
from scipy.optimize import linear_sum_assignment
def present(anchors,bb):
 if not len(bb):return set()
 a=np.asarray(anchors);b=np.asarray(bb).reshape(-1,4)/[1280,720,1280,720];wh=np.maximum(0,np.minimum(a[:,None,2:],b[:,2:])-np.maximum(a[:,None,:2],b[:,:2]));inter=np.prod(wh,axis=-1);uni=np.prod(a[:,2:]-a[:,:2],axis=-1)[:,None]+np.prod(b[:,2:]-b[:,:2],axis=-1)-inter;iou=inter/uni;mat=np.where(iou>=.5,-(min(iou.shape)+1+iou),0);aa,zz=linear_sum_assignment(mat);return {int(i) for i,j in zip(aa,zz) if mat[i,j]<0}
def boxes(a,h,w):
 q=np.asarray(a,float);scale=np.array([w,h]);center=(q[:,2:]+q[:,:2])*scale/2;delta=(q[:,2:]-q[:,:2])*scale*.2;l=np.maximum(np.floor(center-delta),[0,0]);r=np.minimum(np.ceil(center+delta),[w,h]);return np.column_stack([l,r]).astype(int)
def fractions(s,bb):
 z=(np.isin(s,[3,6]).astype(np.int8)-np.isin(s,[20,80,83,102]).astype(np.int8));h,w=s.shape;v=[];n=[]
 for l,t,r,b in bb:v.append(np.mean(z[t:b,l:r]));n.append(np.mean(z[t:b,w-r:w-l]))
 return v,n
def main():
 res=json.loads((O/'results.json').read_bytes());f=D/'frozen.json';assert sha(f)==res['seal'];sealed=json.loads(f.read_bytes());old,ix=source();start=0;nc=0;nd=0;im=0;baseline=0;scheduled=[]
 for name,z in old.items():
  dates=[tuple(x['date']) for x in ix[start:start+256]];dev=set(sorted(set(dates))[:15]);a=np.array(z['anchors']);bb=boxes(a,720,1280);v=[];neg=[];day=defaultdict(lambda:defaultdict(list))
  for j in range(256):
   d=dates[j];g=j+start;mask=D/f'{g:03d}.png';assert sha(mask)==sealed['masks'][str(g)];s=np.asarray(Image.open(mask));u,w=fractions(s,bb);v.append(u);neg.append(w);nc+=2*len(a)
   if d in dev:
    rec=json.loads((vb.OUT/'records'/f'{g:04d}.json').read_bytes());h=present(a,rec['result']['boxes']);baseline+=len(h)
    for i in h:day[i][d].append(u[i])
  bg=[median([median(q) for q in day[j].values()]) if len(day[j])>=3 else 0 for j in range(len(a))];rows=z['rows'];lab,_=data_for(name,[(None,0,str(b['uid']),1) for b in rows],'spots');ctr=defaultdict(Counter);cn=(a[:,:2]+a[:,2:])*[640,360];sq=sealed['sites'][name];assert sq['eligible']==sum(len(day[i])>=3 for i in range(len(a)))
  for g,u in zip(rows,sq['rows']):
   j=g['index']-start;nn=len(g['V']);arms={k:g[k] for k in 'BVQ'}
   for k,sc in [('F',v[j]),('M',neg[j]),('J',np.array(v[j])-bg)]:
    arms[k]=sorted(sorted(g['B'],key=lambda i:(-sc[i],i))[:nn]);assert arms[k]==u[k],(name,g['index'],k,[(i,sc[i]) for i in sorted(set(arms[k])^set(u[k]))][:8])
   key=str(g['uid'])
   if key not in lab:continue
   ins,hit,_=pair(cn,*lab[key]);im+=1
   for k,rr in arms.items():
    ctr[k]['selected']+=len(rr)
    for i in rr:ctr[k]['outside' if i not in ins else 'unmatched' if i not in hit else 'occupied' if hit[i] else 'vacant']+=1;nd+=1
  for k in 'BVQFJM':assert ctr[k]==Counter(res['sites'][name]['methods'][k])
  scheduled.extend([(start+i,b) for i,b in enumerate(image_list(name)) if i in (17,193)]);start+=256
 out=dict(mismatches=0,mask_anchor_fractions=nc,archived_dev_hits=baseline,registered_frames=im,decision_checks=nd);dump(D/'audit_cpu.json',out);print(out)
if __name__=='__main__':main()

