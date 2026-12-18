from lfio import *
def main():
 cv2.setNumThreads(1);D.mkdir(exist_ok=True);src=priors();fr={}
 for site,ss in src.items():
  f=D/site;f.mkdir(exist_ok=True);maps=pg.sp.source_man(site);prior=None;oldim=None;zz={}
  for q in pg.sp.imgs(site):
   nm=q.name;im=cv2.cvtColor(np.asarray(pg.Image.open(q).convert('RGB')),cv2.COLOR_RGB2GRAY);raw=ss[nm]['pts'];ground=np.isin(pg.sp.ade(site,nm,maps),[3,6,11]);ok=close(prior,q)
   if ok:
    pi,mv=tracked(oldim,im);s=ss[prior.name];start=[s['pts'][i] for i in s['arms']['G']];new=propose(start,raw,ground,pi,mv);np.savez_compressed(f/(q.stem+'.npz'),p=pi,m=mv)
   else:new={k:[] for k in 'FZP'}
   zz[nm]=dict(new=new,prior=prior.name if ok else None);prior=q;oldim=im
  fr[site]=zz
 dump(D/'frozen.json',fr);(D/'seal.txt').write_text(sha(D/'frozen.json'));print('seal',sha(D/'frozen.json'))
if __name__=='__main__':main()
