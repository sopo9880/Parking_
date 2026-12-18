from bc_io import *
from collections import Counter
def bc(v,H,W):
 x,y,X,Y=v[:4];return min(max(int(np.floor(x)),0),W),min(max(int(np.floor(y)),0),H),min(max(int(np.ceil(X)),0),W),min(max(int(np.ceil(Y)),0),H)
def match(a,b):
 adj=[]
 for x,y,X,Y in a:
  ids=[]
  for j,(u,v,U,V) in enumerate(b):
   I=max(0,min(X,U)-max(x,u))*max(0,min(Y,V)-max(y,v));area=(X-x)*(Y-y)+(U-u)*(V-v)
   if 3*I>=area:ids.append(j)
  adj.append(ids)
 return adj
def tp(aa):
 mt={}
 def visit(i,seen):
  for j in aa[i]:
   if j in seen:continue
   seen.add(j)
   if j not in mt or visit(mt[j],seen):mt[j]=i;return True
  return False
 return sum(visit(i,set()) for i in range(len(aa)))
def main():
 r=json.loads((O/'results.json').read_bytes());f=C/'choices.json';assert sha(f)==r['sealed'];pr=json.loads(f.read_bytes());old=json.loads(DET.read_bytes());total=Counter();agg={k:Counter() for k in 'OMKD'};rng=np.random.default_rng(135)
 with zipfile.ZipFile(IMG) as zi,zipfile.ZipFile(LAB) as zl:
  for c in range(6):
   im=np.stack([image(zi,c,i) for i in range(1,122)]);sh=im.shape;pred=json.loads((C/f'dev-{c}.json').read_bytes());m=np.load(C/f'matrix-{c}.npz');mask=np.ones(sh[:3],bool)
   for j,bb in enumerate(pred):
    for b in bb:
     x,y,X,Y=bc(b,288,360);mask[j,y:Y,x:X]=False
   val=np.count_nonzero(mask,axis=0);assert np.array_equal(val,m['valid']);mm=np.sort(im,axis=0)[60];assert np.array_equal(m['A'],mm)
   assert np.argmin([np.abs(z.astype(float)-mm).sum() for z in im])==int(m['med'])
   for i in rng.choice(288*360,1024,replace=False):
    y,x=divmod(int(i),360);v=im[mask[:,y,x],y,x];w=mm[y,x] if len(v)<15 else np.round(np.median(v,axis=0));assert np.array_equal(w,m['K'][y,x]);total['masked_pixel_checks']+=1
   total['all_median_and_visibility_pixels']+=val.size;probes=json.loads((C/f'probes-{c}.json').read_bytes());pc=pr['camera'][str(c)];assert sha(C/f'probes-{c}.json')==pc['probes'] and sha(C/f'dev-{c}.json')==pc['development']
   sums={s:Counter() for s in 'OMKD'}
   for j,flags in enumerate(pc['flags']):
    b=asbox(old[f'{c}:{j}:-1']);gt=targets(zl,c,j+122);ok=[]
    for v in b:
     x,y,X,Y=bc(v,288,360);h=val[y:Y,x:X];ok.append(h.size>0 and np.mean(h>=15)>=.8)
    assert ok==flags['supported'];proposals={s:[bool(v) for v in match(b,asbox(z))] for s,z in probes.items()};assert proposals['K']==flags['K_geom'];proposals['K']=[k and o for k,o in zip(proposals['K'],ok)]
    for s in 'OMKD':
     keep=[True]*len(b) if s=='O' else [not z for z in proposals[s]]
     if s!='O':assert proposals[s]==flags[s]
     kept=[v for v,z in zip(b,keep) if z];hit=tp(match(gt,kept));a=Counter(hit=hit,kept=len(kept),missed=len(gt)-hit,unmatched=len(kept)-hit,suppressed=len(b)-len(kept));sums[s].update(a);agg[s].update(a);total['arm_frame_checks']+=1
   for s,z in sums.items():assert z==Counter(r['by_camera'][str(c)]['arms'][s])
 for s,z in agg.items():assert z==Counter(r['totals'][s])
 out=dict(mismatches=0,**total);dump(O/'audit.json',out);print(out)
if __name__=='__main__':main()
