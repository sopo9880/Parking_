from ic_io import *
from collections import Counter,defaultdict
sys.path[:0]=[str(R/'bay_heatmap'),str(R/'bay_anchor')];from math_bay import grid,zone_mask,label,matches
from anchor_data import data_for
def ls(x,y):
 x=x.astype(float);v=np.maximum(.01,np.std(x,axis=0));u=x.mean(0);f=(x-u)/v;f=np.column_stack([f,np.ones(len(f))]);w=np.sqrt([.5/np.count_nonzero(y==q) for q in y]);ridge=(.1**.5)*np.eye(f.shape[1]);ridge[-1,-1]=0;coef=np.linalg.lstsq(np.vstack([f*w[:,None],ridge]),np.r_[w*y,np.zeros(f.shape[1])],rcond=None)[0];return lambda x:((x.astype(float)-u)/v)@coef[:-1]+coef[-1]
def main():
 rep=json.loads((O/'results.json').read_bytes());f=D/'frozen.json';assert sha(f)==rep['seal'];saved=json.loads(f.read_bytes());old,_,_=backing();tt=np.load(D/'train.npz');rf=ls(tt['X'],tt['y']);sf=ls(tt['C'],tt['y']);checks=scores=frames=0
 for name,ss in saved.items():
  a=np.array(old[name]['anchors']);ct=grid((a[:,:2]+a[:,2:])*[640,360],(720,1280));allkeys=[(None,0,str(z['uid']),1) for subset in ss.values() for z in subset];labs,_=data_for(name,allkeys,'spots')
  for kind,rows in ss.items():
   counts=defaultdict(Counter);avail=Counter()
   for j,z in enumerate(rows):
    ids=z['ids'];frames+=1
    if not ids:continue
    ar=np.load(D/f'{name}_{kind}_{j:03d}.npz');r,st,m=rf(ar['x']),sf(ar['c']),rf(ar['m']);h={i for i,sc in zip(ids,r) if sc>=0};top=lambda v:set(np.array(ids)[np.lexsort((ids,-v))[:len(h)]]);arms=dict(R=h,S=top(st),M=top(m));scores+=3*len(ids)
    for k,items in arms.items():assert items==set(z[k]),(name,kind,j,k)
    key=str(z['uid']);inside=set();m={}
    if key in labs:
     geo=np.flatnonzero(zone_mask(ct,labs[key][0],(720,1280)));inside=set(geo);t=label(labs[key],(720,1280));m={int(geo[i]):int(t[jj,3]) for i,jj in matches(ct[geo],t)}
    for i in ids:
     k='missing' if key not in labs else 'outside' if i not in inside else 'unmatched' if i not in m else 'occupied' if m[i] else 'vacant';avail[k]+=1
     for arm,hits in arms.items():
      if i in hits:counts[arm][k]+=1
     checks+=1
   c=rep['sites'][name]['sets'][kind];assert avail==Counter(c['available'])
   for k in 'RSM':assert counts[k]==Counter(c['warn'][k])
 d=dict(frames=frames,regions=checks,ridge_decisions=scores,mismatches=0);dump(D/'cpu.json',d);print(d)
if __name__=='__main__':main()
