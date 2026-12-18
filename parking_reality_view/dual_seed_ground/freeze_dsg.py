from ds_io import *
from geopath import *
from curb import freeze as previous
def main():
 for sub in ('inputs','new','repeat'):(D/sub).mkdir(exist_ok=True,parents=True)
 from freeze_dpc import load
 infer=load();sealed={};ns=0;oldmanifest=OLD/'sealed.json';assert sha(oldmanifest)=='671d1620fadf1bf2fadbc1076dcef9b049258c9bd9669ea8a70c66ea2cd8e3dc';old=json.loads(oldmanifest.read_bytes())
 for phase in ('new','repeat'):
  for j,p in enumerate(files(phase)):
   f=obs(p,phase);im=Image.open(p).convert('RGB')
   if phase=='new' and not f.exists():np.savez_compressed(f,**infer(im));ns+=1
   if phase=='repeat':assert sha(f)==old[f.name]
   box=D/phase/(p.stem+'.npz');v=np.load(f);idx,prior,ok=previous(**v);s=prior['S'];k=prior['K'];sh,l,r,w,seeds=grid(**v,rgb=np.asarray(im));h,n=v['first'].shape;g=answer(sh,l,r,w,seeds,idx,h,n,s);u=answer(sh,l,r,np.ones(len(w)),seeds,idx,h,n,s);m=v['margin'].ravel()[idx];op=dict(G=g,U=u,K=k,EG=quota(g,s,m),EU=quota(u,s,m),EK=quota(k,s,m),EG0=quota(g,s,m,False));np.savez_compressed(box,pos=idx,**op);sealed[phase+'/'+box.name]=[sha(box),sha(f)]
   if j%25==0:print('sealed',phase,j+1,flush=True)
 dump(D/'seal.json',sealed);(D/'seal.txt').write_text(sha(D/'seal.json'),encoding='ascii');print('pairs',ns,'seal',sha(D/'seal.json'))
if __name__=='__main__':main()

