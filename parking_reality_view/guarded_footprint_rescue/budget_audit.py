"""Post-score sensitivity to differing annotated-area budgets. Same sealed candidates, no new inference."""
from experiment import *
def main():
 sys.path.insert(0,str(LAB/'deps'));from geometry import blob,polygon,boxes_xyxy,allowed,overlaps
 ix=rd(S/'index.json');q=rd(O/'seal.json');assert hs(''.join(hs((S/f'{g}-{i}.json').read_bytes())for g,i,_ in ix).encode())==q['records']
 allrows=[]
 for g in sorted(PINS):
  doc=meta_doc(arch(g));ims={a['id']:a for a in doc['images']};by=defaultdict(list)
  for a in doc['annotations']:by[a['image_id']].append(a)
  for gg,i,key in ix:
   if g!=gg:continue
   z=ims[key].get('annotationsRectangle');rr=by[key];gs=np.flatnonzero(allowed(boxes_xyxy(rr),z,False));gt=[polygon(rr[j]['segmentation'],(720,1280))for j in gs];it=rd(S/f'{g}-{i}.json');sel=it['select'];f=it['result'];mats={};inds={}
   for arm in 'YH':
    inds[arm]=np.flatnonzero(allowed(np.array(f[arm]['boxes']).reshape(-1,4),z,False));mats[arm]=overlaps([blob(f[arm]['masks'][u],(720,1280))for u in inds[arm]],gt)
   D,X=[[j for j,n in enumerate(inds['H'])if n in sel[a]]for a in 'DX'];n=min(len(D),len(X));assert len(sel['D'])==len(sel['X']);v=dict(site=g,unit=i,full_D=len(sel['D']),full_X=len(sel['X']),in_D=len(D),in_X=len(X),quota=n)
   for name,ids in [('D',D),('X',X)]:
    seq=sorted(ids,key=lambda j:hs(('GFR01 sensitivity '+str(int(inds['H'][j]))).encode()));v[name+'_hits']=len(extra(mats['Y'],mats['H'],seq[:n],.5)[1])
   allrows.append(v)
 wr(O/'budget_audit.json',allrows);print(dict(sum((Counter({k:n for k,n in v.items()if k not in ('unit','site')})for v in allrows),Counter())))
if __name__=='__main__':main()
