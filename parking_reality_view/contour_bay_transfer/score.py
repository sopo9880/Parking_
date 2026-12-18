from freeze import *
from transfer import classify
sys.path.insert(0,str(ROOT/'bay_anchor'));from anchor_data import data_for,reference
from surface_inclusion import matrix
from geometry import polygon
from point import lower,ref_hist
sys.path.insert(0,str(parent.LAB/'deps'))
from collections import Counter
import numpy as np
from cbt_stats import A,K,calc
def main():
 seal=json.loads((ST/'seal.json').read_bytes());b=(ST/'pred.json').read_bytes();assert sha(b)==seal['records'] and all(sha((P/k).read_bytes())==h for k,h in seal['code'].items());rr=json.loads(b)
 photos={};checks=tie=0;refhash={}
 for ds in ('pucpr','ufpr04'):
    rows=[r for r in rr if r['source']==ds];photos[ds]=[];ids=[(r['pixel'],i,str(r['key']),1) for i,r in enumerate(rows)];(cars,h),(spots,h2)=[data_for(ds,ids,t) for t in ('cars','spots')];refhash[ds]=[h,h2]
    for r in rows:
        methods={a:{k:0 for k in K} for a in A};joint={a:0 for a in ('both','E_only','T_only','neither')};k=str(r['key'])
        if k not in cars or k not in spots:photos[ds].append(dict(counts={'missing_frame':1},methods=methods,joint=joint));continue
        car,sp=cars[k],spots[k];ca={v['car_id']:v for v in car[1] if 'car_id' in v};pairs,polys,c=reference(car,sp,np.asarray(r['boxes'],float).reshape(-1,4));pts={a:[] for a in A}
        for i,j,_,_ in pairs:
            body=ca[sp[1][j]['car_id']];ref=polygon(body['segmentation'],(720,1280));q=lower(ref.p,ref.x,ref.y);assert q==ref_hist(ref.p,ref.x,ref.y) and q is not None;pts['T'].append(q)
            for a in 'CBHEM':pts[a].append(r['points'][a][i])
        ok={}
        for a in A:
            ii=[n for n,v in enumerate(pts[a]) if v is not None];mm,n,t=matrix([pts[a][l] for l in ii],polys);checks+=n;tie+=t;res={l:v for l,v in zip(ii,mm,strict=True)};ok[a]=[]
            for l,(_,j,_,_) in enumerate(pairs):
                cat=classify(res.get(l),j);methods[a][cat]+=1;ok[a].append(cat=='own')
        for e,t in zip(ok['E'],ok['T'],strict=True):joint['both' if e and t else 'E_only' if e else 'T_only' if t else 'neither']+=1
        photos[ds].append(dict(counts=dict(c),methods=methods,joint=joint))
 d=dict(photos=photos,refs=refhash,checks=checks,boundary_ties=tie,code=seal['code']);q=calc(d);put(OUT/'measurements.json',d);put(OUT/'summary.json',q);print('ci/criteria,checks,ties',q['ci'],q['criteria'],checks,tie)
 for k,v in q['groups'].items():
    print(k,v['counts'],[(a,w['own'],round(w['conditional']*100,2),round(w['overall']*100,2),w['other'])for a,w in v['methods'].items()],v['joint'])
if __name__=='__main__':main()
