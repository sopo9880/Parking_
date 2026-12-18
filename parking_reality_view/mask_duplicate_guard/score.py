from observe import *
from registry import get_refs
from geometry import boxes_xyxy,allowed,bb,match
sys.path.insert(0,str(ROOT/'batch_isolation'));from bis_match import matches
from collections import Counter
from mdg import calc
def main():
 rows,groups=subset();seal=json.loads((S/'seal.json').read_bytes());assert sha((S/'seal.json').read_bytes())==json.loads((O/'seal.json').read_bytes())['hash'] and all(sha((P/n).read_bytes())==h for n,h in seal['code'].items())
 ref=get_refs(rows);gd={};checks=0;ms=0;ns={};masks=0
 for k,ids in groups.items():
    table={a:Counter({n:0 for n in 'frames gt pred pairs50 pairs75 count_abs removed_in_frame distinct_pairs competing'.split()}) for a in 'OBMQ'};ns[k]=len(ids);gd[k]=table
    for i in ids:
       r=rows[i];raw=(S/'records'/f'{i}.json').read_bytes();assert sha(raw)==seal['records'][str(i)];z=json.loads(raw);ms+=z['checks'];masks+=len(z['b'])
       meta=ref.get((r['source'],r['key']))
       if meta is None:continue
       b=np.array(z['b'],float).reshape(-1,4);gt=boxes_xyxy(meta['items']);zone=meta['zone'];gt=gt[allowed(gt,zone,False)];ok=np.where(allowed(b,zone,False))[0];m=match(bb(b[ok],gt),.5);orig={int(ok[x]):y for x,y in m.items()}
       for a in table:
          keep=[u for u in z['keep'][a] if u in set(ok.tolist())];v=b[keep];mat=bb(v,gt);ma=match(mat,.5);mb=match(mat,.75);assert len(ma)==len(matches(v,gt,.5)) and len(mb)==len(matches(v,gt,.75));checks+=2
          used=set(ma.values());comp=sum(j not in ma and any(mat[j,u]>=.5 for u in used)for j in range(len(v)));dist=sum(u in orig and w in orig and orig[u]!=orig[w]for u,w in z['edges'].get(a,[]))
          table[a].update(frames=1,gt=len(gt),pred=len(v),pairs50=len(ma),pairs75=len(mb),count_abs=abs(len(v)-len(gt)),removed_in_frame=len(b)-len(z['keep'][a]),distinct_pairs=dist,competing=comp)
 data=dict(groups=gd,selected=ns,checks=checks,mask_checks=ms,mask_copies=masks,code=seal['code']);q=calc(gd);put(O/'measurements.json',canonical(data));put(O/'summary.json',canonical(q));print(q,ns,checks,ms,masks,flush=True)
if __name__=='__main__':main()
