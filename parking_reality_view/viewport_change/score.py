from source_io import *
from view import *
from vstats import calc
from collections import Counter
sys.path.insert(0,str(ROOT/'bay_anchor'));from anchor_data import data_for
from geometry import boxes_xyxy

def clipcentre(p,e,zone):
 q=p.copy();q[:,0]+=e;x,y,r,b=zone;return p[(q[:,0]>=x)&(q[:,0]<r)&(q[:,1]>=y)&(q[:,1]<b),0]
def zone(z,w,h):
 if z is None:return [0,0,w,h]
 x,y,c,d=z;return [x,y,x+c,y+d]
def main():
 rows,gp,skip=cohort();s=json.loads((STORE/'seal.json').read_bytes());assert s['skip']==skip and all(sha((P/n).read_bytes())==h for n,h in s['code'].items());cam={};missing={};checks=0;ann={}
 for g,rs in gp.items():
    ix=sorted({i for a in rs for i in a});recs=[(rows[i]['pixel'],i,str(rows[i]['key']),0) for i in ix];lab,ann[g]=data_for(g,recs,'cars');t={j:{k:Counter(n=0,yes=0,exact=0,err=0,moving=0,sign=0,shift_hit=0,wrong_nonzero=0) for k in 'FKAO'} for j in 'SN'};missing[g]=Counter(S=0,N=0)
    for j,(idx,i) in enumerate(rs):
        p=STORE/g/(str(j)+'.json');assert sha(p.read_bytes())==s['hash'][g][j];z=json.loads(p.read_bytes());w,h=z['wh'];a,b,cw=z['s'];d=b-a
        for tag,left in [('S',i),('N',idx)]:
            r=z['comp'][tag];assert r['left']==rows[left]['pixel'] and r['right']==rows[i]['pixel'];keys=[str(rows[k]['key']) for k in (left,i)]
            if not all(k in lab for k in keys):missing[g][tag]+=1;continue
            za,aa=lab[keys[0]];zb,bb=lab[keys[1]];u,v=zone(za,w,h),zone(zb,w,h);roi=[max(u[0],v[0]),max(u[1],v[1]),min(u[2],v[2]),min(u[3],v[3])];assert roi[2]>roi[0] and roi[3]>roi[1]
            def truth(annotations,start):
                c=points(boxes_xyxy(annotations));x=clipcentre(c,0,roi);return x[(x>=start)&(x<start+cw)]-start
            x,y=truth(aa,a),truth(bb,b);gt=common(x,y,cw,d);assert gt==ref_common(x,y,cw,d);ob=len(y)-len(x);xa=clipcentre(points(r['a']),a,roi);xb=clipcentre(points(r['b']),b,roi);dex=r['dx'];pr=dict(F=len(xb)-len(xa),K=common(xa,xb,cw,d),A=common(xa,xb,cw,dex) if dex is not None else None,O=ob);assert pr['K']==ref_common(xa,xb,cw,d) and (dex is None or pr['A']==ref_common(xa,xb,cw,dex));checks+=3+int(dex is not None)
            if tag=='S':assert gt==0
            for k,num in pr.items():
                m=t[tag][k];m.update(n=1,moving=int(gt!=0),shift_hit=int(k=='A' and dex is not None and abs(dex-d)<=3))
                if num is None:continue
                m.update(yes=1,exact=int(num==gt),err=int(abs(num-gt)),sign=int(gt!=0 and np.sign(num)==np.sign(gt)),wrong_nonzero=int(gt==0 and num!=0))
    cam[g]=t;print('scored',g,flush=True)
 d=dict(camera=cam,missing=missing,skip=skip,unique=s['unique'],code=s['code'],engine=s['engine'],checks=checks,annotation_hashes=ann);res=calc(d);put(OUT/'measurements.json',canonical(d));put(OUT/'summary.json',canonical(res));print(res,missing,skip,checks,s['unique'],flush=True)
if __name__=='__main__':main()

