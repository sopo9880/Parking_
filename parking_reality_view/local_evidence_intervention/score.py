from observe import S,P,O,sha,put,json,sys,ROOT,SETS
from collections import Counter,defaultdict
from bridge import arch
from registry import meta_doc
from geometry import boxes_xyxy,allowed,bb,match
from intervene import iou,np
from lei_stats import calc
def main():
 seal=json.loads((S/'seal.json').read_bytes());assert all(sha((P/k).read_bytes())==h for k,h in seal['code'].items())
 rows=[];groups={};checks=0
 for ds in SETS:
    doc=meta_doc(arch(ds));images={im['id']:im for im in doc['images']};ann=defaultdict(list)
    for a in doc['annotations']:ann[a['image_id']].append(a)
    keys='frames calls gt raw_roi raw_pairs picked skipped outside true false true_T true_P true_E false_T false_P false_E other lost_T lost_P area sham_other'.split();t=groups[ds]=Counter({k:0 for k in keys})
    for st,h in sorted(seal['packets'][ds].items(),key=lambda x:int(x[0])):
       j=int(st);raw=(S/ds/f'{j}.json').read_bytes();assert sha(raw)==h;v=json.loads(raw);key=v['key'];zone=images[key]['annotationsRectangle'];g=boxes_xyxy(ann[key]);g=g[allowed(g,zone,False)];b=np.array(v['O'],float).reshape(-1,4);inside=np.where(allowed(b,zone,False))[0];m=match(bb(b[inside],g),.5);true={int(inside[ix]) for ix in m};okay=set(inside.tolist());t.update(frames=1,calls=1,gt=len(g),raw_roi=len(inside),raw_pairs=len(true))
       for rec in v['t']:
          ix=rec['ix'];t['picked']+=1
          if rec['skip']:t['skipped']+=1;continue
          t['calls']+=2
          if ix not in okay:t['outside']+=1;continue
          a='true' if ix in true else 'false';t[a]+=1;t['area']+=rec['area'];t['sham_other']+=rec['sham_other'];lost={}
          for arm in 'TP':
             new=np.array(rec[arm]['b'],float).reshape(-1,4);mat=bb(b,new);cross=match(mat,.5);d1=not np.any(mat[ix]>=.5);d2=not any(iou(b[ix],a1)>=.5 for a1 in new);assert bool(d1)==d2;checks+=1;lost[arm]=d2;t[a+'_'+arm]+=int(d2);t['lost_'+arm]+=sum(k not in cross for k in okay-{ix})
          t['other']+=len(okay)-1;e=lost['T'] and not lost['P'];t[a+'_E']+=int(e);rows.append((v['conf'][ix],ds,j,ix,a,e))
 B=sum(x[5] for x in rows);rank=sorted(rows,key=lambda x:(-x[0],x[1],x[2],x[3]));data=dict(groups=groups,checks=checks,conf_true=sum(x[4]=='true' for x in rank[:B]),conf_kept=B,code=seal['code'],engine=seal['engine']);q=calc(data);put(O/'measurements.json',data);put(O/'summary.json',q);print(json.dumps(q))
if __name__=='__main__':main()
