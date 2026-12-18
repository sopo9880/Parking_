from ic_io import *
def main():
 old,_,_=backing();ss=json.loads((D/'frozen.json').read_bytes());f=net();q=0;n=0;worst=0.
 for site in old:
  im={str(z['id']):z for z in doc(site,'cars',True)};boxes=np.array(old[site]['anchors'])*[1280,720,1280,720]
  for kind in ('new','old'):
   idx=next(j for j,r in enumerate(ss[site][kind]) if len(r['ids'])>0);r=ss[site][kind][idx];_,pic=imread(im[str(r['uid'])]);a=np.load(D/f'{site}_{kind}_{idx:03d}.npz');b=boxes[r['ids']];q+=1
   for z,m in [('x',False),('m',True)]:
    t=tiles(pic,b,m);diff=np.abs(f(t)-a[z]);worst=max(worst,float(diff.max()));n+=len(b);assert np.allclose(diff,0,atol=1.e-5); 
    if not m:assert np.array_equal(hist(t),a['c'])
 aa=json.loads((D/'cpu.json').read_bytes());aa.update(replayed_frames=q,replayed_features=n,max_abs=worst);dump(O/'audit.json',aa);print(aa)
if __name__=='__main__':main()
