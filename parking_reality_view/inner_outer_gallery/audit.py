from pathlib import Path
from collections import Counter
import json,os
P=Path(__file__).resolve().parent;O=P.parent/'reports/inner-outer-gallery';S=Path(os.environ.get('LOCALAPPDATA','.'))/'ParkingInnerOuterGallery01'
def group(rows):
 merged=Counter()
 for c,k,e,ans in rows:
  assert len({v[0]for v in ans.values()})==1
  bits=''.join(str(2 if ans[a][1]else 1 if ans[a][2]else 0)for a in 'AFIO');merged[f'{c}/{k}/{int(e)}/{int(ans["A"][0]>0)}/{bits}']+=1
 return dict(sorted(merged.items()))
def rebuild(tab):
 out={};pair={'both':0,'I_only':0,'O_only':0,'neither':0}
 for key,w in tab.items():
  c,k,e,b,s=key.split('/');e,b=int(e),int(b);assert c!=k and len(s)==4 and set(s)<=set('012')and w>0
  if e:
   i,o=int(s[2])>0,int(s[3])>0;pair['both'if i and o else 'I_only'if i else 'O_only'if o else 'neither']+=w
  for a,x in zip('AFIO',s,strict=True):
   x=int(x);assert x==0 or e*b
   for cam in [c,'all']:
    v=out.setdefault(cam,{}).setdefault(a,{k:0 for k in ['n','eligible','answered','absent_answers','top1','top5']})
    for f,flag in [('n',1),('eligible',e),('answered',b),('absent_answers',b and not e),('top1',x==2),('top5',x>0)]:v[f]+=int(flag)*w
 return out,pair
if __name__=='__main__':
 tab=group(json.loads((S/'decisions.json').read_bytes()));(O/'cross_table.json').write_bytes((json.dumps(tab,sort_keys=True,separators=(',',':'))+'\n').encode());v=json.loads((O/'summary.json').read_bytes());assert rebuild(tab)==(v['by_query_camera'],v['paired_eligible_top5'])

