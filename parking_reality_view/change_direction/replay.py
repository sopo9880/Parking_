from pcio import *
def main():
 plans,old=setup();t=np.load(ic.D/'train.npz');rf=ic.train(t['X'],t['y']);sf=ic.train(t['C'],t['y']);model=ic.net();worst=0.;n=0
 for site,rows in plans.items():
  a=np.asarray(old[site]['anchors'])*[1280,720,1280,720];ims={str(x['id']):x for x in ic.doc(site,'cars',True)};row=rows[len(rows)//2];prev=np.load(D/f'{site}_{len(rows)//2:03d}.npz')
  for j,id in enumerate(row['id']):
   _,im=ic.imread(ims[str(id)]);x=ic.tiles(im,a);mx=ic.tiles(im,a,True);calc={'r':ic.score(rf,model(x)),'m':ic.score(rf,model(mx)),'s':ic.score(sf,ic.hist(x))}
   for k,y in calc.items():
    err=float(np.abs(prev[k][j]-y).max());assert err<1.e-5;worst=max(worst,err);n+=len(y)
 au=json.loads((D/'cpu.json').read_bytes());au.update(replayed_frames=4,replayed_scores=n,max_abs=worst);dump(O/'audit.json',au);print(au)
if __name__=='__main__':main()
