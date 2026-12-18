from cv_io import *
from cv_math import *
from cv_stats import calc
from collections import Counter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
sys.path.insert(0,str(ROOT/'bay_anchor'));from anchor_data import data_for
from geometry import boxes_xyxy,bb,match
FIELDS='n exact err moving sign static_wrong static_err truth pred tp edge edge_tp'.split()
def zrect(z,w,h):
 if z is None:return [0,0,w,h]
 a,b,c,d=z;return [a,b,a+c,b+d]
def main():
 rows,gp,skip,ban=split();s=json.loads((STORE/'seal.json').read_bytes());assert s['skips']==skip and s['previous_pixels']==ban and all(sha((P/n).read_bytes())==v for n,v in s['code'].items());by={};miss={};checks=0;ann={}
 for g,ps in gp.items():
    rr=[(rows[i]['pixel'],i,str(rows[i]['key']),0) for pp in ps for i in pp];lab,ann[g]=data_for(g,rr,'cars');t={a:Counter({f:0 for f in FIELDS}) for a in 'KCP'};no=0
    for j,(i,k) in enumerate(ps):
        p=STORE/g/(str(j)+'.json');assert sha(p.read_bytes())==s['packets'][g][j];z=json.loads(p.read_bytes());w,h=z['wh'];side=z['side'];a,b=z['frames'];assert (a['pixel'],b['pixel'])==(rows[i]['pixel'],rows[k]['pixel']);keys=[str(rows[v]['key']) for v in(i,k)];
        if not all(q in lab for q in keys):no+=1;continue
        za,x=lab[keys[0]];zb,y=lab[keys[1]];q,r=zrect(za,w,h),zrect(zb,w,h);roi=[max(q[0],r[0]),max(q[1],r[1]),min(q[2],r[2]),min(q[3],r[3])];assert roi[2]>roi[0] and roi[3]>roi[1];x,e=prep_boxes(boxes_xyxy(x),w,h,roi);y,f=prep_boxes(boxes_xyxy(y),w,h,roi);true=len(y)-len(x)
        for arm,v in t.items():
            ka,kb=(('K'+str(side),'K'+str(1-side)) if arm=='K' else (arm,arm));xa=prep_boxes(a['obs'][ka],w,h,roi)[0];yb=prep_boxes(b['obs'][kb],w,h,roi)[0];ya=prep_boxes(b['obs'][ka],w,h,roi)[0];h0=len(yb)-len(xa);sd=len(yb)-len(ya);v.update(n=1,exact=int(h0==true),err=abs(h0-true),moving=int(true!=0),sign=int(true!=0 and np.sign(h0)==np.sign(true)),static_wrong=int(sd!=0),static_err=abs(sd));
            for boxes,gt,edge in [(xa,x,e),(yb,y,f)]:
                mat=bb(boxes,gt);mm=match(mat,.5);opt=np.count_nonzero(maximum_bipartite_matching(csr_matrix(mat>=.5),perm_type='column')>=0) if mat.size else 0;assert len(mm)==opt;checks+=1;v.update(pred=len(boxes),truth=len(gt),tp=len(mm),edge=int(edge.sum()),edge_tp=int(sum(edge[h] for h in mm.values())))
    by[g]=t;miss[g]=no;print('scored',g,flush=True)
 d=dict(cameras=by,missing=miss,skip=skip,unique=s['unique'],previous_pixels=ban,checks=checks,engine=s['engine'],code=s['code'],annotations=ann);r=calc(d);put(OUT/'measurements.json',canonical(d));put(OUT/'summary.json',canonical(r));print(r,miss,skip,checks,s['unique'],ban)
if __name__=='__main__':main()

