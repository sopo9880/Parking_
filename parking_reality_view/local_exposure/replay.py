from lxio import *
def main():
 pl=json.loads((D/'plan.json').read_bytes());old=ic.backing()[0];net=ic.net();tt=np.load(ic.D/'train.npz');head=ic.train(tt['X'],tt['y']);worst=0.;n=0
 for s,rows in pl.items():
  a=np.asarray(old[s]['anchors'])*[1280,720,1280,720];big=expand(a);idx=len(rows)//2;ims={str(x['id']):x for x in ic.doc(s,'cars',True)};pics=[ic.imread(ims[str(i)])[1] for i in rows[idx]['id']];orig=[ic.tiles(p,a) for p in pics];ar=np.load(D/f'{s}_{idx:03d}.npz')
  for k in 'BLM':
   if k=='B':v=orig
   else:
    a1,a2=[ic.tiles(p,big,k=='M') for p in pics];med=lambda t:np.median(np.concatenate([t[:,:32].reshape(len(t),-1,3),t[:,96:].reshape(len(t),-1,3),t[:,32:96,:32].reshape(len(t),-1,3),t[:,32:96,96:].reshape(len(t),-1,3)],1),axis=1);g=np.clip(((med(a2)+8)/(med(a1)+8))**.5,.67,1.5);assert np.array_equal(g,ar['gl' if k=='L' else 'gm']);q=g[:,None,None,:];v=[np.clip(np.round(orig[0]*q),0,255).astype('uint8'),np.clip(np.round(orig[1]/q),0,255).astype('uint8')]
   calc=np.asarray([ic.score(head,net(tt)) for tt in v]);err=float(abs(calc-ar[k]).max());assert err<1.e-5;worst=max(err,worst);n+=calc.size
 d=json.loads((D/'cpu.json').read_bytes());d.update(replayed_frames=4,replayed_scores=n,max_abs=worst);dump(O/'audit.json',d);print(d)
if __name__=='__main__':main()
