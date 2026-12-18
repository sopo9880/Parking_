from spio import *
def main():
 D.mkdir(exist_ok=True);apply=net();allm={};times={}
 for sect in ('test','val'):
  folder=D/sect;folder.mkdir(exist_ok=True);man={};rt=[]
  for i,q in enumerate(imgs(sect)):
   p=folder/q.name;pic=Image.open(q).convert('RGB');out={};ms={}
   for sz in ([512,1024] if i%2==0 else [1024,512]):out[sz],ms[sz]=apply(pic,sz)
   Image.fromarray(out[512].astype(np.uint8)+2*out[1024].astype(np.uint8)).save(p);man[q.name]=sha(p);rt.append([ms[512],ms[1024]])
   if i%50==0:print(sect,i,flush=True)
  allm[sect]=man;times[sect]=rt
 dump(D/'frozen.json',allm);dump(D/'times.json',times);(D/'seal.txt').write_text(sha(D/'frozen.json'));print(sha(D/'frozen.json'))
if __name__=='__main__':main()

