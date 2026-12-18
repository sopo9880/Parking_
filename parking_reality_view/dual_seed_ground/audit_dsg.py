from ds_io import *
from collections import Counter,defaultdict
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path
from audit_dpc import solve
def second_graph(u,v,margin,depth,rgb,idx,s,unit):
 h,w=u.shape;A=u[::2,::2];B=v[::2,::2];M=margin[::2,::2];hh,ww=A.shape;Y,X=np.indices((hh,ww));ok=(Y*2/h>=.3)&((A==6)|(A==11)|(((B==6)|(B==11))&(M<=np.log(3))));co=rgb[::2,::2].astype(float)/255;lo,hi=np.percentile(depth,[5,95]);d=np.clip((depth[::2,::2].astype(float)-lo)/max(1e-12,hi-lo),0,1);n=A.size;src=[];dst=[];val=[]
 for dy,dx in ((1,0),(0,1)):
  y,x=np.where(ok);a=(y+dy<hh)&(x+dx<ww);y,x=y[a],x[a];b=ok[y+dy,x+dx];y,x=y[b],x[b];yl,xl=y+dy,x+dx;q=y*ww+x;t=yl*ww+xl;z=np.ones(len(q)) if unit else 1+12*np.mean(np.abs(co[y,x]-co[yl,xl]),axis=1)+8*np.abs(d[y,x]-d[yl,xl]);src.extend([q,t]);dst.extend([t,q]);val.extend([z,z])
 for j,k in enumerate((6,11)):
  vtx=np.flatnonzero(ok&(A==k)&(M>=np.log(9)));src.append(np.full(len(vtx),n+j));dst.append(vtx);val.append(np.full(len(vtx),.03125))
 graph=coo_matrix((np.concatenate(val),(np.concatenate(src),np.concatenate(dst))),shape=(n+2,n+2)).tocsr();L=shortest_path(graph,method='D',indices=[n,n+1],directed=True);i=(idx//w//2)*ww+(idx%w//2);a,b=L[:,i];both=np.isfinite(a)&np.isfinite(b);o=np.full(len(s),-1,'int8');o[both&(s==1)&(a+2<=b)]=1;o[both&(s==0)&(b+2<=a)]=0;return o
def qmanual(v,s,m,classes):
 o=np.full(len(s),-1)
 for c in (classes or [None]):
  picks=[i for i,a in enumerate(s) if c is None or a==c];n=sum(v[i]>=0 for i in picks);chosen=sorted(picks,key=lambda i:(-m[i],i))[:n]
  if chosen:o[chosen]=s[chosen]
 return o
def main():
 res=json.loads((O/'results.json').read_bytes());graphs=0;nb=0;choices=0;gr={}
 for phase in ('new','repeat'):
  agg=defaultdict(Counter)
  for f in files(phase):
   x=np.load(obs(f,phase));u,v,m,z=[x[t] for t in ('first','second','margin','depth')];y,xx=np.where((np.minimum(u,v)==6)&(np.maximum(u,v)==11)&(m<=np.log(3)));good=y/u.shape[0]>=.3;idx=y[good]*u.shape[1]+xx[good];s=(u.ravel()[idx]==6).astype(int);rgb=np.array(Image.open(f).convert('RGB'));g=second_graph(u,v,m,z,rgb,idx,s,False);uniform=second_graph(u,v,m,z,rgb,idx,s,True);graphs+=2;dp=solve(z,u,m,idx);k=np.where(dp==s,s,-1);marg=m.ravel()[idx];pack=np.load(D/phase/(f.stem+'.npz'));assert np.array_equal(idx,pack['pos']);rules={'G':g,'U':uniform,'K':k,'EG0':qmanual(g,s,marg,[])}
   for t in 'GUK':rules['E'+t]=qmanual(rules[t],s,marg,[0,1])
   folder='trainannot' if phase=='new' else 'valannot';gt=np.asarray(Image.open(DATA/'CamVid'/folder/f.name)).ravel()[idx];nb+=len(idx)
   for t,a in rules.items():
    assert np.array_equal(a,pack[t]),(phase,f.name,t,np.sum(a!=pack[t]));mat=np.zeros((12,3),dtype=np.int64);np.add.at(mat,(gt,a+1),1);agg[t].update(dict(raw_road=mat[:,2].sum(),raw_side=mat[:,1].sum(),road_issued=mat[:11,2].sum(),side_issued=mat[:11,1].sum(),road_correct=mat[3,2],side_correct=mat[4,1],pavement_as_road=mat[4,2],road_as_side=mat[3,1]));choices+=len(idx)
  for t,values in agg.items():assert values==Counter(res['sets'][phase]['counts'][t])
 from freeze_dpc import load
 infer=load();ff=files('new');nre=0
 for f in [ff[0],ff[len(ff)//2],ff[-1]]:
  old=np.load(obs(f,'new'));new=infer(Image.open(f))
  for k,v in new.items():assert np.array_equal(v,old[k])
  nre+=1
 val=dict(mismatches=0,geodesic_graphs=graphs,candidate_rows=nb,decision_checks=choices,model_pairs_replayed=nre);dump(O/'audit.json',val);print(val)
if __name__=='__main__':main()

