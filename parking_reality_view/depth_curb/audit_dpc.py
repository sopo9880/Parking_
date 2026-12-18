from dp_io import *
from collections import Counter,defaultdict
from math import log
def solve(z,u,m,positions):
 h,w=u.shape;yy,xx=np.mgrid[0:h:4,0:w:4];idx=(yy/h>=.35)&(u[yy,xx]==6)&(m[yy,xx]>=log(9));y=yy[idx];x=xx[idx];pts=np.stack([x/w,y/h,np.ones(len(y))],axis=1);a,b=np.percentile(z,[5,95])
 if len(y)<60 or b<=a or np.linalg.matrix_rank(pts)<3:return np.full(len(positions),-1)
 d=(z[y,x].astype(float)-a)/(b-a);scale=np.ones(len(y))
 for _ in range(4):
  c=np.linalg.solve(pts.T@(scale[:,None]*pts),pts.T@(scale*d));res=np.abs(d-np.sum(pts*c,axis=1));scale=np.divide(.065,np.maximum(res,.065))
 yy,xx=np.unravel_index(positions,(h,w));p=c[0]*xx/w+c[1]*yy/h+c[2];return (np.abs(p-(z[yy,xx].astype(float)-a)/(b-a))<=.065).astype(int)
def main():
 r=json.loads((O/'results.json').read_bytes());allrows=defaultdict(lambda:defaultdict(Counter));candidates=0
 for j,p in enumerate(inputs('valannot')):
  d=np.load(MASK/(p.stem+'.npz'));u,v,m,z=[d[k] for k in ('first','second','margin','depth')];h,w=u.shape;y,x=np.where((np.minimum(u,v)==6)&(np.maximum(u,v)==11)&(m<=log(3)));keep=y/h>=.3;idx=y[keep]*w+x[keep];s=(u.ravel()[idx]==6).astype(int);l=np.asarray(Image.open(p)).ravel()[idx];dp=solve(z,u,m,idx);df=solve(np.fliplr(z),u,m,idx);k=np.where(dp==s,s,-1);ef=np.full(len(idx),-1);ii=sorted(range(len(idx)),key=lambda i:(-m.ravel()[idx[i]],idx[i]))[:int(np.sum(k!=-1))];ef[ii]=s[ii];candidates+=len(idx)
  for tag,a in dict(S=s,E=ef,K=k,P=dp,F=np.where(df==s,s,-1)).items():
   mat=np.zeros((12,3),dtype=np.int64);np.add.at(mat,(l,a+1),1);rr=dict(raw_issued=mat[:,1:].sum(),issued=mat[:11,1:].sum(),correct=mat[3,2]+mat[4,1],road_correct=mat[3,2],pavement_as_road=mat[4,2],true_pavement_answered=mat[4,1:].sum(),true_road_answered=mat[3,1:].sum())
   for group in ('all',str(j*4//101)):allrows[group][tag].update(rr)
 for g,rows in allrows.items():
  for tag,c in rows.items():assert c==Counter(r['blocks'][g][tag]),(g,tag,c-Counter(r['blocks'][g][tag]))
 from freeze_dpc import load
 f=load();img=inputs('val');re=0
 for a in [img[0],img[len(img)//2],img[-1]]:
  result=f(Image.open(a));old=np.load(MASK/(a.stem+'.npz'))
  for k in result:assert np.array_equal(result[k],old[k]),(a.stem,k)
  re+=1
 out=dict(mismatches=0,pixel_candidate_checks=candidates,pixel_method_checks=candidates*5,independently_refit_planes=2*len(img),replayed_model_pairs=re);dump(O/'audit.json',out);print(out)
if __name__=='__main__':main()

