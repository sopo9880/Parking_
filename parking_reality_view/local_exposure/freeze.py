from lxio import *
def main():
 D.mkdir(exist_ok=True);old=ic.backing()[0];pl={s:select(s) for s in old};dump(D/'plan.json',pl);print('plan',[(s,len(v)) for s,v in pl.items()],sha(D/'plan.json'),flush=True);gpu=ic.net();tr=ic.D/'train.npz';assert sha(tr)=='5b780769cddc10eb8d93aa823b6f7d48cc07c187162a308474c4869f86d8244b';t=np.load(tr);head=ic.train(t['X'],t['y']);res={};seen=set()
 for s,rows in pl.items():
  a=np.array(old[s]['anchors'])*[1280,720,1280,720];ref=expand(a);ims={str(v['id']):v for v in ic.doc(s,'cars',True)};out=[];glog={'L':[],'M':[]}
  for j,r in enumerate(rows):
   hashes=[];pics=[]
   for k in r['id']:
    sig,pic=ic.imread(ims[str(k)]);assert sig not in seen;seen.add(sig);hashes.append(sig);pics.append(pic)
   tt=[ic.tiles(p,a) for p in pics];scores={};score=lambda ts:np.array([ic.score(head,gpu(t)) for t in ts]);scores['B']=score(tt);aux={};
   for key,mir in [('L',False),('M',True)]:
    q=[ring(ic.tiles(p,ref,mir)) for p in pics];g=gains(*q);aux[key]=g;glog[key].extend(np.abs(np.log(g)).ravel().tolist());scores[key]=score(change(*tt,g))
   out.append(dict(sha=hashes,arms={k:pred(sc).tolist() for k,sc in scores.items()}));np.savez_compressed(D/f'{s}_{j:03d}.npz',**scores,gl=aux['L'],gm=aux['M'])
   if j%12==0:print(s,j,flush=True)
  res[s]=dict(rows=out,gains={k:float(np.median(v)) for k,v in glog.items()})
 dump(D/'frozen.json',res);(D/'seal.txt').write_text(sha(D/'frozen.json'));print('sealed',sha(D/'frozen.json'))
if __name__=='__main__':main()
