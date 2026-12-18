from pcio import *
def main():
 D.mkdir(exist_ok=True);rows,old=setup();gpu=ic.net();tr=ic.D/'train.npz';assert sha(tr)=='5b780769cddc10eb8d93aa823b6f7d48cc07c187162a308474c4869f86d8244b';t=np.load(tr);rf=ic.train(t['X'],t['y']);sf=ic.train(t['C'],t['y']);sites={};seen=set()
 for name,pairs in rows.items():
  a=np.array(old[name]['anchors'])*[1280,720,1280,720];im={str(i['id']):i for i in ic.doc(name,'cars',True)};out=[]
  for j,row in enumerate(pairs):
   r=[];s=[];m=[]
   for key,sig in zip(row['id'],row['sha']):
    digest,rgb=ic.imread(im[str(key)]);assert digest==sig and digest not in seen;seen.add(sig);v=ic.tiles(rgb,a);v2=ic.tiles(rgb,a,True);r.append(ic.score(rf,gpu(v)));s.append(ic.score(sf,ic.hist(v)));m.append(ic.score(rf,gpu(v2)))
   arms=andir(r,s,m);out.append({k:v.tolist() for k,v in arms.items()});np.savez_compressed(D/f'{name}_{j:03d}.npz',r=r,s=s,m=m)
   if j%24==0:print(name,j,flush=True)
  sites[name]=out
 dump(D/'frozen.json',sites);(D/'seal.txt').write_text(sha(D/'frozen.json'));print(sha(D/'frozen.json'))
if __name__=='__main__':main()
