from spio import *
def main():
 apply=net();n=0
 for site in ('test','val'):
  im=imgs(site)
  for i in (0,len(im)//2,len(im)-1):
   q=im[i];pic=Image.open(q);old=np.asarray(Image.open(D/site/q.name))
   for sz,k in ((512,1),(1024,2)):
    v,_=apply(pic,sz);assert np.array_equal(v,(old&k)>0);n+=1
 d=json.loads((D/'cpu.json').read_bytes());d['replayed_mask_images']=n;dump(O/'audit.json',d);print(d)
if __name__=='__main__':main()
