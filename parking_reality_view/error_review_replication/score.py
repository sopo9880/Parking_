from err_common import *
from collections import Counter
sys.path.insert(0,str(ROOT/'crop_error_transfer'));from cet_stats import rank_evidence
from registry import get_refs
from geometry import boxes_xyxy,allowed,bb,match,np
from err_stats import calc
def main():
 s=json.loads((S/'seal.json').read_bytes());blind=json.loads((S/'blind.json').read_bytes());assert s['code']==code() and sha(canonical(blind))==s['sha'] and sha((S/'gpu.json').read_bytes())==s['gpu']
 rows,g=subset();refs=get_refs(rows);d={};burden={a:Counter()for a in 'FTE'};nn={}
 for k,ids in g.items():
    y=[];f=[];ss={a:[]for a in 'FTE'};validframes=[];gt=0
    for i in ids:
       r=rows[i];ref=refs.get((r['source'],r['key']))
       if ref is None:continue
       validframes.append(i);b=np.array(json.loads((S/'public'/f'{i}.json').read_bytes())['box']).reshape(-1,4);gg=boxes_xyxy(ref['items']);zone=ref['zone'];ok=np.where(allowed(b,zone,False))[0];gg=gg[allowed(gg,zone,False)];gt+=len(gg);m=match(bb(b[ok],gg),.5);y.extend(int(j not in m)for j in range(len(ok)));f.extend([i]*len(ok));raw=(S/'blind'/f'{i}.json').read_bytes();assert sha(raw)==blind[str(i)];z=json.loads(raw)
       for a in ss:ss[a].extend(z[a][int(j)]for j in ok)
    nn[k]=dict(frames=len(validframes),missing=len(ids)-len(validframes),gt=gt);d[k]={}
    for a,v in ss.items():
       q=rank_evidence(v,y);d[k][a]=q;rank=sorted(range(len(y)),key=lambda j:(-v[j],j))[:q['budget']];counts=Counter(f[j]for j in rank);burden[a].update(counts[i]for i in validframes)
 result=dict(groups=d,burden=burden,counts=nn);q=calc(result);put(O/'measurements.json',canonical(result));put(O/'summary.json',canonical(q));print(q,{k:(v['F']['errors'],v['F']['hits'],v['T']['hits'])for k,v in d.items()},flush=True)
if __name__=='__main__':main()
