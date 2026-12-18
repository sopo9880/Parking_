from te_io import *
from events import *
from turn_stats import calc
from collections import Counter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
sys.path.insert(0,str(ROOT/'bay_anchor'));from anchor_data import data_for
from geometry import boxes_xyxy
FIELDS='exact err new_pred gone_pred new_tp gone_tp new_truth gone_truth'.split();CTX='n missing bad_id both net_zero zero_with_turn truth_gross truth_abs_net veto links checks elapsed_min elapsed_max'.split()
def rect(z,w,h):
 if z is None:return [0,0,w,h]
 a,b,c,d=z;return [a,b,a+c,b+d]
def select(b,roi):
 q=np.array(b,float).reshape(-1,4);c=(q[:,:2]+q[:,2:])/2;x,y,u,v=roi;return q[(c[:,0]>=x)&(c[:,0]<u)&(c[:,1]>=y)&(c[:,1]<v)]
def labelled(items,roi,w,h):
 ids=[x.get('car_id') for x in items];count=Counter(s for s in ids if isinstance(s,int));box=boxes_xyxy(items);l=dims(w)[1];u=dims(w)[2];x,y,r,b=roi;cx=(box[:,0]+box[:,2])/2;cy=(box[:,1]+box[:,3])/2;ix=np.nonzero((cx>=max(x,l))&(cx<min(r,u))&(cy>=y)&(cy<b))[0].tolist()
 if any(not isinstance(ids[i],int) or ids[i]<=0 or count[ids[i]]!=1 for i in ix):return None
 selected=box[ix].copy();selected[:,[0,2]]=np.clip(selected[:,[0,2]],l,u);selected[:,[1,3]]=np.clip(selected[:,[1,3]],0,h);return {ids[i]:q for i,q in zip(ix,selected)}
def main():
 rows,gp,_,_=split();s=json.loads((STORE/'seal.json').read_bytes());assert all(sha((P/n).read_bytes())==h for n,h in s['code'].items());by={};annotations={}
 for g,rs in gp.items():
    rr=[(rows[i]['pixel'],i,str(rows[i]['key']),0) for a in rs for i in a];lab,annotations[g]=data_for(g,rr,'cars');ctx=Counter({v:0 for v in CTX});met={k:Counter({v:0 for v in FIELDS}) for k in 'GVRD'};gaps=[]
    for j,(i,k) in enumerate(rs):
        path=STORE/g/(str(j)+'.json');assert sha(path.read_bytes())==s['packets'][g][j];a=json.loads(path.read_bytes());assert a['pixel']==[rows[i]['pixel'],rows[k]['pixel']];w,h=a['wh'];keys=[str(rows[n]['key']) for n in(i,k)]
        if not all(q in lab for q in keys):ctx['missing']+=1;continue
        (za,aa),(zb,bb)=[lab[q] for q in keys];qa,qb=rect(za,w,h),rect(zb,w,h);roi=[max(qa[0],qb[0]),max(qa[1],qb[1]),min(qa[2],qb[2]),min(qa[3],qb[3])];one,two=[labelled(it,roi,w,h) for it in(aa,bb)]
        if one is None or two is None:ctx['bad_id']+=1;continue
        gg=[np.array([d[h] for h in d.keys()-o.keys()],float).reshape(-1,4) for d,o in [(one,two),(two,one)]];gone,new=map(len,gg);gaps.append(int(keys[1].split('/')[-1])-int(keys[0].split('/')[-1]));ctx.update(n=1,both=int(gone>0 and new>0),net_zero=int(gone==new),zero_with_turn=int(gone==new and gone>0),truth_gross=gone+new,truth_abs_net=abs(gone-new),veto=a['veto'],links=a['links']);dets=[select(b,roi) for b in a['all_boxes']];net=len(dets[1])-len(dets[0]);
        for m,z in met.items():
            if m=='D':ng,nn=max(-net,0),max(net,0);tp=[0,0]
            else:
                bs=[select(q,roi) for q in a['proposals'][m]];ng,nn=map(len,bs);tp=[]
                for a0,b0 in zip(bs,gg):
                    s0=iou(a0,b0);m0=len(match(a0,b0));opt=np.count_nonzero(maximum_bipartite_matching(csr_matrix(s0>=.5),perm_type='column')>=0) if s0.size else 0;assert m0==opt;tp.append(m0);ctx['checks']+=1
            z.update(exact=int(ng==gone and nn==new),err=abs(ng-gone)+abs(nn-new),gone_pred=ng,new_pred=nn,gone_tp=tp[0],new_tp=tp[1],new_truth=new,gone_truth=gone)
    ctx['elapsed_min']=min(gaps,default=0);ctx['elapsed_max']=max(gaps,default=0);by[g]=dict(ctx=ctx,methods=met);print('scored',g,ctx['n'],ctx['bad_id'],flush=True)
 d=dict(cameras=by,code=s['code'],annotations=annotations);r=calc(d);put(OUT/'measurements.json',canonical(d));put(OUT/'summary.json',canonical(r));print(r,flush=True)
if __name__=='__main__':main()

